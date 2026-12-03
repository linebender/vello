// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Staging of uploads through the queue, for the browser's WebGPU backend.

// The wgpu renderer already needs wgpu's `std` feature (for `wgpu::util::StagingBelt`), so `std`'s
// `Mutex` brings no new requirement.
extern crate std;

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::num::NonZeroU64;
use std::sync::{Mutex, PoisonError};
use wgpu::{Buffer, BufferDescriptor, COPY_BUFFER_ALIGNMENT, CommandEncoder, Device, Queue};

/// Staging through the queue, for the browser's WebGPU backend.
///
/// There, mapping a buffer goes through JavaScript, and a mapped staging belt unmaps each of its
/// chunks before every submit and maps it again (`mapAsync`) after it. Here an upload's bytes are
/// written into a range of a plain `COPY_SRC | COPY_DST` chunk with `queue.write_buffer`, and the
/// copy out of that range is recorded on the render's encoder as with the belt, so it keeps its
/// place among the encoder's other commands. Nothing is mapped.
///
/// An upload of one slice is written straight from the caller's bytes; an upload of several is
/// gathered into a scratch buffer kept across uploads, and written with one call. (The browser
/// backend's `write_buffer_with` would allocate a zeroed buffer for every upload, which the caller
/// then copies into.)
///
/// The ordering that makes this correct: `writeBuffer` and `submit` run their steps on the queue
/// timeline in the order they are called, so a range written before a submit holds its bytes when
/// that submit's copy reads it. A byte range is handed out once until its chunk is reset, and a
/// chunk is reset only when no encoder that read it can still run: [`finish`](Self::finish)
/// registers one `on_submitted_work_done` callback per render that staged anything, on that
/// render's encoder, and the callback gives the render's chunks back once its work is done. If
/// the encoder, or the command buffer finished from it, is dropped without being submitted, the
/// callback is dropped unrun and gives the chunks back then. Later renders keep writing into the
/// unused tail of a chunk that earlier ones still read, so a burst of small renders shares chunks.
///
/// The renderer's `render` and `probe` start by taking back what was given back
/// ([`begin_render`](Self::begin_render)), before anything that can fail, so idle chunks are
/// trimmed to their cap even when a render fits in the tail chunk or fails. (A `render` with glyph
/// atlas renders does this once, at its start, for all of them; an upload that misses the tail
/// chunk takes back again.) The cap bounds the idle chunks only: the tail chunk and the chunks that
/// renders still read are kept besides. After the last `render` or `probe`, nothing is taken back,
/// so the staging keeps its chunks, with those the last renders give back, until the renderer is
/// dropped or reset, as the mapped belt keeps its free chunks.
#[derive(Debug)]
pub(crate) struct QueueStaging {
    device: Device,
    queue: Queue,
    ring: ChunkRing<Buffer>,
    /// Gathers the slices of an upload of several. Cleared, not freed, between uploads; freed with
    /// the renderer's resources in `reset_and_shrink`.
    scratch: Vec<u8>,
}

impl QueueStaging {
    pub(crate) fn new(device: &Device, queue: &Queue) -> Self {
        Self::with_chunk_size(device, queue, 1 << 16)
    }

    /// Staging whose new chunks are at least `chunk_size` bytes large.
    pub(crate) fn with_chunk_size(device: &Device, queue: &Queue, chunk_size: u64) -> Self {
        Self {
            device: device.clone(),
            queue: queue.clone(),
            ring: ChunkRing::new(chunk_size),
            scratch: Vec::new(),
        }
    }

    /// Makes new chunks at least `chunk_size` bytes large.
    pub(crate) fn grow_chunk_size(&mut self, chunk_size: u64) {
        self.ring.chunk_size = self.ring.chunk_size.max(chunk_size);
    }

    /// Starts a render: takes back the chunks that closed renders gave back, which resets the ones
    /// no render reads any more and drops idle ones beyond the cap. Returns how many given-back
    /// entries that was; with none, this is one lock of an empty list.
    pub(crate) fn begin_render(&mut self) -> usize {
        self.ring.reclaim()
    }

    /// Writes `slices`, back to back, into a range of `size` bytes at an offset aligned to
    /// `alignment`, and returns the range's chunk and offset, and the slices' total length.
    ///
    /// `size` is a multiple of [`COPY_BUFFER_ALIGNMENT`] at least that total, and `alignment` a
    /// multiple of it: the writes are padded to it.
    pub(crate) fn write<'a>(
        &mut self,
        size: NonZeroU64,
        alignment: u64,
        slices: impl IntoIterator<Item = &'a [u8]>,
    ) -> (Buffer, u64, usize) {
        let device = &self.device;
        let new_chunk = |chunk_size: u64| {
            device.create_buffer(&BufferDescriptor {
                label: Some("Upload Staging Chunk"),
                size: chunk_size.next_multiple_of(COPY_BUFFER_ALIGNMENT),
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let (chunk, offset) = self.ring.allocate(size.get(), alignment, new_chunk);
        let mut slices = slices.into_iter().filter(|slice| !slice.is_empty());
        let len = match (slices.next(), slices.next()) {
            (None, _) => 0,
            (Some(slice), None) => {
                self.write_slice(&chunk, offset, slice);
                slice.len()
            }
            (Some(first), Some(second)) => {
                self.scratch.clear();
                self.scratch.extend_from_slice(first);
                self.scratch.extend_from_slice(second);
                for slice in slices {
                    self.scratch.extend_from_slice(slice);
                }
                let len = self.scratch.len();
                self.scratch
                    .resize(len.next_multiple_of(COPY_BUFFER_ALIGNMENT as usize), 0);
                self.queue.write_buffer(&chunk, offset, &self.scratch);
                len
            }
        };
        debug_assert!(len as u64 <= size.get(), "{len} bytes staged in {size}");
        (chunk, offset, len)
    }

    /// Writes `slice` at `offset` of `chunk`: the part of a length that is a multiple of
    /// [`COPY_BUFFER_ALIGNMENT`] straight from it, and the rest padded with zeros.
    fn write_slice(&self, chunk: &Buffer, offset: u64, slice: &[u8]) {
        let aligned = slice.len() - slice.len() % COPY_BUFFER_ALIGNMENT as usize;
        if aligned > 0 {
            self.queue.write_buffer(chunk, offset, &slice[..aligned]);
        }
        let tail = &slice[aligned..];
        if !tail.is_empty() {
            let mut padded = [0; COPY_BUFFER_ALIGNMENT as usize];
            padded[..tail.len()].copy_from_slice(tail);
            self.queue
                .write_buffer(chunk, offset + aligned as u64, &padded);
        }
    }

    /// Ends the render recorded into `encoder`: its chunks are given back once the encoder's work
    /// is done, or once the encoder is dropped without being submitted.
    pub(crate) fn finish(&mut self, encoder: &CommandEncoder) {
        if let Some(read) = self.ring.close() {
            encoder.on_submitted_work_done(move || drop(read));
        }
    }
}

/// Ranges of reusable chunks, for [`QueueStaging`]. Generic over the chunk, so that the
/// bookkeeping can be checked without a device.
///
/// Each chunk counts the closed renders that read it, until a taking-back
/// ([`reclaim`](Self::reclaim)) takes back what they gave back. A render gives its chunks back,
/// onto a list, once its work is done or its encoder is dropped unsubmitted; until a taking-back
/// processes that list, a chunk given back stays counted, keeps its used range and counts among the
/// bytes in use. A taking-back that leaves a chunk with no readers, while the current render does
/// not write into it, resets the chunk ([`release`](Self::release)). A chunk other than the tail
/// then joins the idle chunks; the tail stays outside them until another chunk becomes the tail.
/// Idle chunks are kept for reuse while they stay within the cap, else destroyed. Every render and
/// probe takes back what earlier renders gave back, whatever it stages through and even if it then
/// fails.
///
/// The cap is twice the chunk size, or a high-water mark of the bytes in use when more. Only a
/// taking-back that takes something back moves the mark: it lowers it by a 32nd, but not below the
/// bytes in use before it releases anything, which include every chunk of the renders it takes
/// back. So the mark moves once per taking-back that finds something given back, however many
/// renders gave chunks back since the previous one. When the renders of a frame are all given back
/// before the next frame's first render, that is about once a frame, so a renderer that renders
/// many times between completions keeps the chunks its frames use. Each later taking-back that
/// finds something lowers the mark by a 32nd at most, so the chunks of a past burst go gradually,
/// as later renders through the queue are given back. A taking-back that finds nothing given back
/// leaves the mark unchanged: when nothing more is given back, as when only renders through the
/// mapped belt follow a burst, the mark stays, and so do the idle chunks within it.
///
/// Dropping the ring destroys the chunks that no render reads or writes into. A chunk that a render
/// still reads is left to be freed with the last handle to it, which on the browser's backend is
/// when it is garbage-collected.
#[derive(Debug)]
struct ChunkRing<C: Chunk> {
    /// Every chunk, by slot. `None` marks the slot of a dropped chunk.
    slots: Vec<Option<Slot<C>>>,
    /// Slots of dropped chunks, for new chunks.
    vacant: Vec<usize>,
    /// The chunk that new ranges come from while it has room.
    tail: Option<usize>,
    /// Idle chunks other than the tail.
    idle: Vec<usize>,
    /// The bytes of the chunks in `idle`.
    idle_bytes: u64,
    /// The chunks that the current render writes into.
    open: Vec<usize>,
    /// The slots that closed renders gave back, one entry per render and chunk.
    returned: Arc<Mutex<Vec<usize>>>,
    /// The entries of `returned` being processed; kept to reuse its allocation.
    reclaiming: Vec<usize>,
    /// The size of a new chunk; an upload larger than this gets a chunk of its own size.
    chunk_size: u64,
    /// The bytes of every chunk.
    total_bytes: u64,
    /// The decaying high-water mark of the bytes in use; see the type's docs.
    high_water: u64,
}

#[derive(Debug)]
struct Slot<C> {
    chunk: C,
    size: u64,
    /// The end of the part handed out since the chunk was last reset.
    used: u64,
    /// The closed renders that read this chunk, until [`ChunkRing::reclaim`] takes back what they
    /// gave back.
    readers: u32,
    /// Whether the current render writes into this chunk.
    open: bool,
}

/// The chunks that one closed render read: dropping it gives them back to their ring.
#[derive(Debug)]
struct ReadChunks {
    slots: Vec<usize>,
    returned: Arc<Mutex<Vec<usize>>>,
}

impl Drop for ReadChunks {
    fn drop(&mut self) {
        self.returned
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .append(&mut self.slots);
    }
}

/// A chunk of a [`ChunkRing`].
trait Chunk: Clone {
    /// Frees the chunk's memory now. Called only on a chunk that no render reads.
    fn destroy(&self);
}

impl Chunk for Buffer {
    fn destroy(&self) {
        // The inherent `Buffer::destroy`. On the browser's backend, dropping the last handle does not
        // free a buffer; it waits for garbage collection.
        self.destroy();
    }
}

impl<C: Chunk> ChunkRing<C> {
    fn new(chunk_size: u64) -> Self {
        Self {
            slots: Vec::new(),
            vacant: Vec::new(),
            tail: None,
            idle: Vec::new(),
            idle_bytes: 0,
            open: Vec::new(),
            returned: Arc::new(Mutex::new(Vec::new())),
            reclaiming: Vec::new(),
            chunk_size,
            total_bytes: 0,
            high_water: 0,
        }
    }

    fn slot(&self, index: usize) -> &Slot<C> {
        self.slots[index].as_ref().expect("a live chunk")
    }

    fn slot_mut(&mut self, index: usize) -> &mut Slot<C> {
        self.slots[index].as_mut().expect("a live chunk")
    }

    /// A range of `size` bytes at an offset aligned to `alignment`: in the tail chunk's unused
    /// part; else, after taking back what closed renders gave back, in the reset tail, an idle
    /// chunk large enough, or a new chunk of `chunk_size` or `size` bytes (the larger), made by
    /// `new_chunk`.
    fn allocate(
        &mut self,
        size: u64,
        alignment: u64,
        new_chunk: impl FnOnce(u64) -> C,
    ) -> (C, u64) {
        let fits = |ring: &Self, index: usize| {
            let slot = ring.slot(index);
            slot.used.next_multiple_of(alignment) + size <= slot.size
        };
        let mut tail = self.tail.filter(|&index| fits(self, index));
        if tail.is_none() {
            self.reclaim();
            tail = self.tail.filter(|&index| fits(self, index));
        }
        let index = match tail {
            Some(index) => index,
            None => {
                let index = match self.idle.iter().position(|&i| self.slot(i).size >= size) {
                    Some(at) => {
                        let index = self.idle.swap_remove(at);
                        self.idle_bytes -= self.slot(index).size;
                        index
                    }
                    None => {
                        let chunk_size = self.chunk_size.max(size);
                        self.insert(new_chunk(chunk_size), chunk_size)
                    }
                };
                if let Some(previous) = self.tail.replace(index) {
                    let slot = self.slot(previous);
                    if slot.readers == 0 && !slot.open {
                        self.release(previous);
                        self.trim_idle();
                    }
                }
                index
            }
        };
        let slot = self.slot_mut(index);
        let offset = slot.used.next_multiple_of(alignment);
        slot.used = offset + size;
        let chunk = slot.chunk.clone();
        if !slot.open {
            slot.open = true;
            self.open.push(index);
        }
        (chunk, offset)
    }

    fn insert(&mut self, chunk: C, size: u64) -> usize {
        self.total_bytes += size;
        let slot = Some(Slot {
            chunk,
            size,
            used: 0,
            readers: 0,
            open: false,
        });
        match self.vacant.pop() {
            Some(index) => {
                self.slots[index] = slot;
                index
            }
            None => {
                self.slots.push(slot);
                self.slots.len() - 1
            }
        }
    }

    /// Closes the current render's chunks: they stay read until the returned value is dropped.
    /// `None` if the render staged nothing.
    fn close(&mut self) -> Option<ReadChunks> {
        if self.open.is_empty() {
            return None;
        }
        for &index in &self.open {
            let slot = self.slots[index].as_mut().expect("a live chunk");
            slot.open = false;
            slot.readers += 1;
        }
        Some(ReadChunks {
            slots: core::mem::take(&mut self.open),
            returned: self.returned.clone(),
        })
    }

    /// Takes back the chunks that closed renders gave back, and returns how many entries that
    /// was. Only the given-back entries are visited.
    fn reclaim(&mut self) -> usize {
        core::mem::swap(
            &mut *self.returned.lock().unwrap_or_else(PoisonError::into_inner),
            &mut self.reclaiming,
        );
        let mut reclaiming = core::mem::take(&mut self.reclaiming);
        let count = reclaiming.len();
        if count > 0 {
            // The bytes in use: every chunk but the idle ones, before anything given back is
            // released.
            let in_use = self.total_bytes - self.idle_bytes;
            self.high_water = in_use.max(self.high_water - self.high_water / 32);
        }
        for index in reclaiming.drain(..) {
            let slot = self.slot_mut(index);
            slot.readers -= 1;
            if slot.readers == 0 && !slot.open {
                self.release(index);
            }
        }
        self.reclaiming = reclaiming;
        self.trim_idle();
        count
    }

    /// Resets a chunk that no render reads or writes into. The tail stays the tail; another chunk
    /// joins the idle chunks, kept for reuse until [`trim_idle`](Self::trim_idle).
    fn release(&mut self, index: usize) {
        self.slot_mut(index).used = 0;
        if self.tail == Some(index) {
            return;
        }
        self.idle.push(index);
        self.idle_bytes += self.slot(index).size;
    }

    /// The most bytes of idle chunks kept for reuse; see the type's docs.
    fn idle_cap(&self) -> u64 {
        (2 * self.chunk_size).max(self.high_water)
    }

    /// Destroys idle chunks until they fit in the cap, the last released first.
    fn trim_idle(&mut self) {
        while self.idle_bytes > self.idle_cap() {
            let index = self
                .idle
                .pop()
                .expect("idle bytes are those of idle chunks");
            let slot = self.slots[index].take().expect("a live chunk");
            slot.chunk.destroy();
            self.idle_bytes -= slot.size;
            self.total_bytes -= slot.size;
            self.vacant.push(index);
        }
    }
}

impl<C: Chunk> Drop for ChunkRing<C> {
    /// Destroys the chunks that no render reads or writes into; see the type's docs.
    fn drop(&mut self) {
        self.reclaim();
        for slot in self.slots.iter().flatten() {
            if slot.readers == 0 && !slot.open {
                slot.chunk.destroy();
            }
        }
    }
}

/// The ring's bookkeeping, which needs no device.
#[cfg(test)]
mod ring_tests {
    use super::{Chunk, ChunkRing};
    use alloc::rc::Rc;
    use alloc::vec::Vec;
    use core::cell::RefCell;

    /// A chunk id; destroying the chunk records its id.
    #[derive(Clone, Debug)]
    struct Id {
        id: u32,
        destroyed: Rc<RefCell<Vec<u32>>>,
    }

    impl Chunk for Id {
        fn destroy(&self) {
            self.destroyed.borrow_mut().push(self.id);
        }
    }

    /// A ring over chunk ids, recording the size each new chunk was made with, and the chunks
    /// destroyed.
    struct Ring {
        ring: ChunkRing<Id>,
        made: Vec<u64>,
        destroyed: Rc<RefCell<Vec<u32>>>,
    }

    impl Ring {
        fn new(chunk_size: u64) -> Self {
            Self {
                ring: ChunkRing::new(chunk_size),
                made: Vec::new(),
                destroyed: Rc::default(),
            }
        }

        fn allocate(&mut self, size: u64, alignment: u64) -> (u32, u64) {
            let made = &mut self.made;
            let destroyed = &self.destroyed;
            let (chunk, offset) = self.ring.allocate(size, alignment, |chunk_size| {
                made.push(chunk_size);
                Id {
                    id: (made.len() - 1) as u32,
                    destroyed: destroyed.clone(),
                }
            });
            (chunk.id, offset)
        }

        /// The bytes of the chunks the ring still holds.
        fn held_bytes(&self) -> u64 {
            self.ring.slots.iter().flatten().map(|slot| slot.size).sum()
        }

        /// Asserts that every chunk made is either held or was destroyed, once.
        fn assert_let_go_of_chunks_destroyed_once(&self) {
            let mut chunks = self.destroyed.borrow().clone();
            chunks.extend(self.ring.slots.iter().flatten().map(|slot| slot.chunk.id));
            chunks.sort_unstable();
            assert!(
                chunks.iter().copied().eq(0..self.made.len() as u32),
                "destroyed {:?}, made {}",
                self.destroyed.borrow(),
                self.made.len()
            );
        }
    }

    #[test]
    fn ranges_of_one_render_are_aligned_in_bounds_and_disjoint() {
        let mut ring = Ring::new(64);
        let mut ranges = Vec::new();
        for (i, size) in [3_u64, 5, 8, 40, 1, 64, 17, 100, 4].into_iter().enumerate() {
            let alignment = if i % 2 == 0 { 4 } else { 16 };
            let (chunk, offset) = ring.allocate(size, alignment);
            assert_eq!(offset % alignment, 0);
            assert!(offset + size <= ring.made[chunk as usize]);
            ranges.push((chunk, offset, offset + size));
        }
        for (i, a) in ranges.iter().enumerate() {
            for b in &ranges[i + 1..] {
                assert!(
                    a.0 != b.0 || a.2 <= b.1 || b.2 <= a.1,
                    "{a:?} overlaps {b:?}"
                );
            }
        }
    }

    #[test]
    fn a_chunk_is_reset_only_once_every_render_that_read_it_gave_it_back() {
        let mut ring = Ring::new(64);
        let (a, a_offset) = ring.allocate(16, 4);
        let read_a = ring.ring.close().unwrap();
        let (b, b_offset) = ring.allocate(16, 4);
        let read_b = ring.ring.close().unwrap();
        // Later renders write after the earlier ones' ranges, in the same chunk.
        assert_eq!((a, b), (0, 0));
        assert_eq!((a_offset, b_offset), (0, 16));
        // The second render is done first: the chunk is still read by the first.
        drop(read_b);
        let (c, c_offset) = ring.allocate(32, 4);
        assert_eq!((c, c_offset), (0, 32));
        let read_c = ring.ring.close().unwrap();
        drop(read_c);
        // Full, and still read: a new chunk.
        let (d, _) = ring.allocate(16, 4);
        assert_eq!(d, 1);
        drop(ring.ring.close());
        // Once the first render is done too, the chunk is reset and kept for reuse.
        drop(read_a);
        assert_eq!(ring.ring.reclaim(), 2);
        assert_eq!(ring.ring.idle, [0]);
        assert_eq!(ring.ring.slot(0).used, 0);
        assert_eq!(ring.made.len(), 2);
    }

    #[test]
    fn a_chunk_of_a_render_dropped_unsubmitted_is_used_again() {
        let mut ring = Ring::new(64);
        let (first, _) = ring.allocate(64, 4);
        // An encoder dropped without being submitted drops its callback, and the chunks with it.
        drop(ring.ring.close().unwrap());
        let (second, offset) = ring.allocate(48, 4);
        assert_eq!((second, offset), (first, 0));
        assert_eq!(ring.made.len(), 1);
    }

    #[test]
    fn a_burst_of_renders_shares_chunks_and_decays_to_the_steady_cap() {
        const CHUNK: u64 = 64;
        let mut ring = Ring::new(CHUNK);
        // 1 000 small renders before any completes: they share chunks.
        let mut pending: Vec<_> = (0..1000)
            .map(|_| {
                ring.allocate(8, 4);
                ring.ring.close().unwrap()
            })
            .collect();
        let burst = 1000 * 8 / CHUNK as usize;
        assert_eq!(ring.made.len(), burst);
        // While nothing is given back, taking back visits nothing.
        assert_eq!(ring.ring.reclaim(), 0);
        // Taking back visits the given-back entries only.
        let done: Vec<_> = pending.drain(..500).collect();
        drop(done);
        assert_eq!(ring.ring.reclaim(), 500);
        drop(pending);
        assert_eq!(ring.ring.reclaim(), 500);
        // Right after the burst, most of its chunks are kept for reuse.
        assert!(
            ring.ring.idle.len() > burst / 2,
            "{} idle",
            ring.ring.idle.len()
        );
        // Frames of one small render each, started as the renderer starts one, and done before the
        // next: the mark decays once a frame, and the chunks of the burst go, down to the tail and
        // two chunk sizes of idle chunks.
        for _ in 0..400 {
            ring.ring.reclaim();
            ring.allocate(8, 4);
            drop(ring.ring.close());
        }
        assert_eq!(ring.ring.idle_bytes, 2 * CHUNK);
        assert_eq!(ring.held_bytes(), 3 * CHUNK);
        assert_eq!(ring.made.len(), burst, "no new chunks");
        assert_eq!(ring.destroyed.borrow().len(), burst - 3);
        ring.assert_let_go_of_chunks_destroyed_once();
    }

    /// Frames of `renders` renders of half a chunk each, each started as the renderer starts one,
    /// and every frame's work done before the next frame. Returns how many chunks were made by the
    /// end of the second frame, and by the end.
    fn chunks_made(renders: usize, frames: usize) -> (usize, usize) {
        let mut ring = Ring::new(64);
        let mut warm = 0;
        for frame in 0..frames {
            let pending: Vec<_> = (0..renders)
                .map(|_| {
                    ring.ring.reclaim();
                    ring.allocate(32, 4);
                    ring.ring.close().unwrap()
                })
                .collect();
            drop(pending);
            if frame == 1 {
                warm = ring.made.len();
            }
        }
        (warm, ring.made.len())
    }

    #[test]
    fn frames_of_many_renders_make_no_chunks_after_warm_up() {
        for renders in [7, 20, 25, 64, 100] {
            let (warm, end) = chunks_made(renders, 100);
            assert_eq!(end, warm, "{renders} renders a frame");
        }
    }

    /// A render still writing into a chunk when the last earlier render that read it gives it back.
    #[test]
    fn a_chunk_given_back_while_the_current_render_writes_into_it_is_not_reset() {
        let mut ring = Ring::new(64);
        assert_eq!(ring.allocate(16, 4), (0, 0));
        let read_a = ring.ring.close().unwrap();
        // B shares A's chunk, and is still open.
        assert_eq!(ring.allocate(16, 4), (0, 16));
        drop(read_a);
        // B's next range does not fit the tail: taking back must not reset the chunk B wrote into.
        let (chunk, offset) = ring.allocate(48, 4);
        assert!(
            chunk != 0 || offset >= 32,
            "B's second range {chunk}@{offset} overlaps its first, 0@16..32"
        );
    }

    #[test]
    fn an_upload_larger_than_a_chunk_gets_a_chunk_of_its_size() {
        let mut ring = Ring::new(64);
        let (small, _) = ring.allocate(16, 4);
        drop(ring.ring.close().unwrap());
        let (large, offset) = ring.allocate(200, 4);
        assert_ne!(large, small);
        assert_eq!((offset, ring.made[large as usize]), (0, 200));
        // With the large chunk full, the next upload takes the idle small one.
        let (next, next_offset) = ring.allocate(16, 4);
        assert_eq!((next, next_offset), (small, 0));
        assert_eq!(ring.made.len(), 2);
    }

    #[test]
    fn a_range_that_fits_only_unaligned_goes_to_another_chunk() {
        let mut ring = Ring::new(64);
        assert_eq!(ring.allocate(53, 1), (0, 0));
        // 8 bytes would fit at 53, but not at 64, the next multiple of 16.
        assert_eq!(ring.allocate(8, 16), (1, 0));
    }

    #[test]
    fn closing_with_nothing_open_gives_nothing() {
        let mut ring = Ring::new(64);
        assert!(ring.ring.close().is_none());
    }

    #[test]
    fn dropping_the_ring_destroys_the_chunks_no_render_reads() {
        let mut ring = Ring::new(64);
        // Four renders of a chunk each. The first and third are done, the second still reads its
        // chunk, and the fourth still writes into its own.
        let [first, second, third] = [0, 1, 2].map(|chunk| {
            assert_eq!(ring.allocate(64, 4), (chunk, 0));
            ring.ring.close().unwrap()
        });
        assert_eq!(ring.allocate(64, 4), (3, 0));
        // The third's chunk is idle; the first's is given back, not yet taken back.
        drop(third);
        ring.ring.reclaim();
        assert_eq!(ring.ring.idle, [2]);
        drop(first);
        let destroyed = ring.destroyed.clone();
        drop(ring);
        assert_eq!(*destroyed.borrow(), [0, 2]);
        drop(second);
        assert_eq!(
            *destroyed.borrow(),
            [0, 2],
            "nothing after the ring is gone"
        );
    }
}

/// The tests that need a device; see `test_device` for why they need `wgpu_default`.
#[cfg(all(test, feature = "wgpu_default"))]
mod tests {
    use super::QueueStaging;
    use crate::render::wgpu::resources::{SIZE_OF_CONFIG, UploadStagingBelt};
    use crate::render::wgpu::test_device::device;
    use crate::{
        RenderError, RenderOptions, RenderTarget, RenderTargetConfig, Renderer, Resources, Scene,
        TextureBindings,
    };
    use alloc::sync::Arc;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::num::NonZeroU64;
    use vello_common::TextureId;
    use vello_common::color::palette::css::{BLUE, RED};
    use vello_common::color::{AlphaColor, Srgb};
    use vello_common::draw::{FillDraw, Layer};
    use vello_common::filter_effects::{EdgeMode, Filter, FilterPrimitive};
    use vello_common::kurbo::{Affine, Circle, Rect, Shape};
    use vello_common::paint::{Image, ImageSource, TextureRegion};
    use vello_common::peniko::Gradient;
    use vello_common::peniko::ImageSampler;
    use vello_common::pixmap::Pixmap;
    use wgpu::{Buffer, COPY_BUFFER_ALIGNMENT, CommandEncoder, Device, Queue};

    const SIZE: u64 = 16;

    fn target(device: &Device) -> Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: SIZE,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// Records a render's upload of `len` bytes of `byte` into `target`, as the renderer does, and
    /// ends the render.
    fn render(
        staging: &mut QueueStaging,
        encoder: &mut CommandEncoder,
        target: &Buffer,
        byte: u8,
        len: u64,
    ) -> (Buffer, u64) {
        let bytes = vec![byte; len as usize];
        let (chunk, offset, _) = staging.write(
            NonZeroU64::new(len).unwrap(),
            COPY_BUFFER_ALIGNMENT,
            [&bytes[..]],
        );
        encoder.copy_buffer_to_buffer(&chunk, offset, target, 0, SIZE.min(len));
        staging.finish(encoder);
        (chunk, offset)
    }

    fn encoder(device: &Device) -> CommandEncoder {
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
    }

    /// The first byte of each target.
    fn read(device: &Device, queue: &Queue, targets: &[&Buffer]) -> Vec<u8> {
        read_buffers(device, queue, targets)
            .iter()
            .map(|bytes| bytes[0])
            .collect()
    }

    /// The bytes of each target.
    fn read_buffers(device: &Device, queue: &Queue, targets: &[&Buffer]) -> Vec<Vec<u8>> {
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: SIZE * targets.len() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = encoder(device);
        for (i, target) in targets.iter().enumerate() {
            encoder.copy_buffer_to_buffer(target, 0, &readback, SIZE * i as u64, SIZE);
        }
        queue.submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap();
        bytes.chunks(SIZE as usize).map(<[u8]>::to_vec).collect()
    }

    #[test]
    fn a_pending_renders_range_outlives_a_later_renders_completion() {
        let (device, queue, _gpu) = device();
        let mut staging = QueueStaging::new(&device, &queue);
        staging.ring.chunk_size = SIZE;
        let targets = [target(&device), target(&device), target(&device)];
        // A fills its own chunk and is not submitted yet.
        let mut a = encoder(&device);
        render(&mut staging, &mut a, &targets[0], 0xa1, 2 * SIZE);
        let a = a.finish();
        // B gets another chunk, and its work is done.
        let mut b = encoder(&device);
        render(&mut staging, &mut b, &targets[1], 0xb2, SIZE);
        queue.submit([b.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        // C needs as much as A's chunk holds: B's chunk is too small, and A's is still read.
        let mut c = encoder(&device);
        render(&mut staging, &mut c, &targets[2], 0xc3, 2 * SIZE);
        queue.submit([a]);
        queue.submit([c.finish()]);
        assert_eq!(
            read(&device, &queue, &[&targets[0], &targets[1], &targets[2]]),
            [0xa1, 0xb2, 0xc3]
        );
    }

    /// Staging whose chunks hold exactly two renders of [`SIZE`] bytes, with renders A and B
    /// recorded into one chunk, each on its own encoder.
    fn two_renders_sharing_a_chunk(
        device: &Device,
        queue: &Queue,
        targets: &[Buffer; 3],
    ) -> (QueueStaging, CommandEncoder, CommandEncoder) {
        let mut staging = QueueStaging::with_chunk_size(device, queue, 2 * SIZE);
        let mut a = encoder(device);
        let (a_chunk, a_offset) = render(&mut staging, &mut a, &targets[0], 0xa1, SIZE);
        let mut b = encoder(device);
        let (b_chunk, b_offset) = render(&mut staging, &mut b, &targets[1], 0xb2, SIZE);
        assert_eq!(a_chunk, b_chunk, "A and B share a chunk");
        assert_eq!(
            (a_offset, b_offset),
            (0, SIZE),
            "A at the chunk's start, B right after it"
        );
        (staging, a, b)
    }

    /// Render C fills a chunk of its own: the shared chunk, if it was reset too early.
    fn render_c(device: &Device, staging: &mut QueueStaging, target: &Buffer) -> CommandEncoder {
        let mut c = encoder(device);
        render(staging, &mut c, target, 0xc3, 2 * SIZE);
        c
    }

    #[test]
    fn a_shared_chunk_outlives_the_first_of_its_renders_to_complete() {
        let (device, queue, _gpu) = device();
        for a_first in [true, false] {
            let targets = [target(&device), target(&device), target(&device)];
            let (mut staging, a, b) = two_renders_sharing_a_chunk(&device, &queue, &targets);
            let (first, second) = if a_first { (a, b) } else { (b, a) };
            queue.submit([first.finish()]);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let c = render_c(&device, &mut staging, &targets[2]);
            queue.submit([second.finish()]);
            queue.submit([c.finish()]);
            assert_eq!(
                read(&device, &queue, &[&targets[0], &targets[1], &targets[2]]),
                [0xa1, 0xb2, 0xc3],
                "A submitted first: {a_first}"
            );
        }
    }

    #[test]
    fn a_shared_chunk_outlives_a_dropped_render_while_the_other_is_pending() {
        let (device, queue, _gpu) = device();
        let targets = [target(&device), target(&device), target(&device)];
        let (mut staging, a, b) = two_renders_sharing_a_chunk(&device, &queue, &targets);
        drop(a);
        let c = render_c(&device, &mut staging, &targets[2]);
        queue.submit([b.finish()]);
        queue.submit([c.finish()]);
        assert_eq!(
            read(&device, &queue, &[&targets[1], &targets[2]]),
            [0xb2, 0xc3]
        );
    }

    #[test]
    fn a_shared_chunk_outlives_a_dropped_render_while_the_other_runs() {
        let (device, queue, _gpu) = device();
        let targets = [target(&device), target(&device), target(&device)];
        let (mut staging, a, b) = two_renders_sharing_a_chunk(&device, &queue, &targets);
        queue.submit([a.finish()]);
        drop(b);
        // A was submitted, so a write after this point could not reach A's copy anyway; check the
        // bookkeeping: the chunk is still read by A, and not reset.
        assert_eq!(staging.ring.reclaim(), 1);
        let shared = staging.ring.tail.unwrap();
        assert_eq!(staging.ring.slot(shared).readers, 1);
        assert_eq!(staging.ring.slot(shared).used, 2 * SIZE);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert_eq!(read(&device, &queue, &[&targets[0]]), [0xa1]);
    }

    /// Stages `slices` in a range of `size` bytes as one render, copies the range out, and
    /// returns its bytes.
    fn stage_and_read(
        device: &Device,
        queue: &Queue,
        staging: &mut QueueStaging,
        size: u64,
        slices: &[&[u8]],
    ) -> Vec<u8> {
        let target = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = encoder(device);
        let (chunk, offset, len) = staging.write(
            NonZeroU64::new(size).unwrap(),
            COPY_BUFFER_ALIGNMENT,
            slices.iter().copied(),
        );
        assert_eq!(
            len,
            slices.iter().map(|slice| slice.len()).sum::<usize>(),
            "the slices' total length"
        );
        encoder.copy_buffer_to_buffer(&chunk, offset, &target, 0, size);
        staging.finish(&encoder);
        queue.submit([encoder.finish()]);
        target
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        target.slice(..).get_mapped_range().unwrap().to_vec()
    }

    /// `len` bytes counting up from `first`.
    fn bytes(first: u8, len: usize) -> Vec<u8> {
        (0..len).map(|i| first.wrapping_add(i as u8)).collect()
    }

    #[test]
    fn an_unaligned_slice_is_written_whole_and_padded() {
        let (device, queue, _gpu) = device();
        let mut staging = QueueStaging::new(&device, &queue);
        let data = bytes(1, 53);
        let read = stage_and_read(&device, &queue, &mut staging, 56, &[&data]);
        assert_eq!(read[..53], data);
        assert_eq!(read[53..], [0; 3]);
    }

    #[test]
    fn several_slices_are_gathered_in_order() {
        let (device, queue, _gpu) = device();
        let mut staging = QueueStaging::new(&device, &queue);
        let small = [bytes(1, 5), bytes(50, 12), bytes(100, 3)];
        let read = stage_and_read(
            &device,
            &queue,
            &mut staging,
            20,
            &[&small[0], &small[1], &small[2]],
        );
        assert_eq!(read, small.concat());
        // A gather larger than the scratch has room for.
        let capacity = staging.scratch.capacity();
        let large = [bytes(7, 3000), bytes(70, 2000), bytes(170, 1500)];
        assert!(capacity < 6500);
        let read = stage_and_read(
            &device,
            &queue,
            &mut staging,
            6500,
            &[&large[0], &large[1], &large[2]],
        );
        assert_eq!(read, large.concat());
    }

    #[test]
    fn the_scratch_is_reused_and_cleared_between_renders() {
        let (device, queue, _gpu) = device();
        let mut staging = QueueStaging::new(&device, &queue);
        let first = [bytes(1, 8), bytes(20, 8)];
        let read = stage_and_read(&device, &queue, &mut staging, 16, &[&first[0], &first[1]]);
        assert_eq!(read, first.concat());
        let capacity = staging.scratch.capacity();
        let second = [bytes(90, 4), bytes(120, 4)];
        let read = stage_and_read(&device, &queue, &mut staging, 8, &[&second[0], &second[1]]);
        assert_eq!(read, second.concat());
        assert_eq!(staging.scratch.capacity(), capacity, "kept, not freed");
    }

    #[test]
    fn a_payload_under_four_bytes_is_written_padded() {
        let (device, queue, _gpu) = device();
        let mut staging = QueueStaging::new(&device, &queue);
        for len in 1..4 {
            let data = bytes(0xa0, len);
            let read = stage_and_read(&device, &queue, &mut staging, 4, &[&data]);
            assert_eq!(read[..len], data, "{len} bytes");
            assert!(read[len..].iter().all(|&b| b == 0), "{len} bytes: {read:?}");
        }
    }

    #[test]
    fn a_gather_of_an_unaligned_total_is_padded() {
        let (device, queue, _gpu) = device();
        let mut staging = QueueStaging::with_chunk_size(&device, &queue, 8);
        // Dirty the one chunk, and let it be given back.
        let read = stage_and_read(&device, &queue, &mut staging, 8, &[&[0xff_u8; 8][..]]);
        assert_eq!(read, [0xff; 8]);
        let parts = [bytes(1, 5), bytes(40, 2)];
        let read = stage_and_read(&device, &queue, &mut staging, 8, &[&parts[0], &parts[1]]);
        assert_eq!(staging.ring.slots.iter().flatten().count(), 1, "one chunk");
        assert_eq!(read[..7], parts.concat());
        assert_eq!(read[7], 0, "the padding byte");
    }

    /// The bytes of the row of a [`row_texture`].
    const ROW: u64 = 256;

    /// A texture of one row of 64 texels of 4 bytes.
    fn row_texture(device: &Device) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 64,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// A buffer to read `size` bytes back into.
    fn readback_buffer(device: &Device, size: u64) -> Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    }

    /// Records copies of the row of each [`row_texture`] into `readback`, one after the other
    /// from `offset`.
    fn copy_rows(
        encoder: &mut CommandEncoder,
        textures: &[&wgpu::Texture],
        readback: &Buffer,
        offset: u64,
    ) {
        for (i, texture) in textures.iter().enumerate() {
            encoder.copy_texture_to_buffer(
                texture.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: offset + ROW * i as u64,
                        bytes_per_row: None,
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d {
                    width: 64,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    /// The bytes of `readback`, once the queue's work is done.
    fn read_back(device: &Device, readback: &Buffer) -> Vec<u8> {
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        readback.slice(..).get_mapped_range().unwrap().to_vec()
    }

    #[test]
    fn a_texture_upload_counts_its_whole_rows_for_the_chunk_size() {
        let (device, queue, _gpu) = device();
        let mut belt = UploadStagingBelt::queued(&device, &queue, 4);
        let texture = row_texture(&device);
        let mut encoder = encoder(&device);
        // 8 bytes of payload in a row of 256.
        belt.prepare(&device, 8);
        belt.upload_texture(&mut encoder, &texture, &[1; 8], 4);
        belt.finish_and_recall_on_submit(&encoder);
        queue.submit([encoder.finish()]);
        // The next render sizes new chunks for twice the last render's bytes: the whole row.
        belt.prepare(&device, 0);
        assert_eq!(belt.queue_staging().unwrap().ring.chunk_size, 2 * ROW);
    }

    #[test]
    fn a_texture_upload_reserves_its_whole_last_row() {
        let (device, queue, _gpu) = device();
        let mut belt = UploadStagingBelt::queued(&device, &queue, 1 << 16);
        // A row of 256 bytes, of which the payload fills 100.
        let texture = row_texture(&device);
        let other = target(&device);
        let payload = bytes(1, 100);
        let mut encoder = encoder(&device);
        belt.prepare(&device, 100 + SIZE);
        belt.upload_texture(&mut encoder, &texture, &payload, 4);
        // The next range, in the same chunk, comes after the whole row that the texture copy reads.
        let size = NonZeroU64::new(SIZE).unwrap();
        belt.write_buffer(&mut encoder, &other, 0, size, [&[0xee; SIZE as usize][..]]);
        belt.finish_and_recall_on_submit(&encoder);
        let readback = readback_buffer(&device, ROW + SIZE);
        copy_rows(&mut encoder, &[&texture], &readback, 0);
        encoder.copy_buffer_to_buffer(&other, 0, &readback, ROW, SIZE);
        queue.submit([encoder.finish()]);
        let read = read_back(&device, &readback);
        assert_eq!(read[..100], payload);
        assert_eq!(
            read[100..256],
            [0; 156],
            "the row's rest is not another range"
        );
        assert_eq!(read[256..], [0xee; SIZE as usize]);
    }

    /// The bytes that the queue staging's chunks have handed out since they were last reset.
    fn queued_bytes(belt: &mut UploadStagingBelt) -> u64 {
        let ring = &belt.queue_staging().unwrap().ring;
        ring.slots.iter().flatten().map(|slot| slot.used).sum()
    }

    /// Records a render through `belt` that writes `byte` into the row of `texture` and into each
    /// of `buffers`, declaring those bytes to `prepare`, and ends it on `encoder`. Returns whether
    /// it staged through the queue, and the bytes the queue staging handed out for it. The caller
    /// sizes the chunks so that none is reset during the render.
    fn stage_render(
        device: &Device,
        belt: &mut UploadStagingBelt,
        encoder: &mut CommandEncoder,
        texture: Option<&wgpu::Texture>,
        buffers: &[&Buffer],
        byte: u8,
    ) -> (bool, u64) {
        let size = NonZeroU64::new(SIZE).unwrap();
        let row = [byte; ROW as usize];
        let declared = texture.map_or(0, |_| ROW) + SIZE * buffers.len() as u64;
        belt.prepare(device, declared);
        let before = queued_bytes(belt);
        if let Some(texture) = texture {
            belt.upload_texture(encoder, texture, &row, 4);
        }
        for buffer in buffers {
            belt.write_buffer(encoder, buffer, 0, size, [&row[..SIZE as usize]]);
        }
        let queued = queued_bytes(belt)
            .checked_sub(before)
            .expect("no chunk is reset during the render");
        belt.finish_and_recall_on_submit(encoder);
        (belt.render_queued(), queued)
    }

    /// The row of `texture`, a [`row_texture`].
    fn read_row(device: &Device, queue: &Queue, texture: &wgpu::Texture) -> Vec<u8> {
        let readback = readback_buffer(device, ROW);
        let mut encoder = encoder(device);
        copy_rows(&mut encoder, &[texture], &readback, 0);
        queue.submit([encoder.finish()]);
        read_back(device, &readback)
    }

    #[test]
    fn each_render_stages_all_its_uploads_through_the_staging_its_bytes_pick() {
        let (device, queue, _gpu) = device();
        let mut belt = UploadStagingBelt::queued_within(&device, &queue, 1 << 16, ROW + SIZE);
        let texture = row_texture(&device);
        let buffers = [target(&device), target(&device)];
        // A texture row and a buffer: the budget exactly. A texture row and two buffers: over it.
        // Then within it again: each render decides for itself.
        for (byte, buffers, through_queue) in [
            (0x11, &[&buffers[0]][..], true),
            (0x22, &[&buffers[0], &buffers[1]][..], false),
            (0x33, &[&buffers[1]][..], true),
        ] {
            let mut encoder = encoder(&device);
            let (queued, queued_bytes) = stage_render(
                &device,
                &mut belt,
                &mut encoder,
                Some(&texture),
                buffers,
                byte,
            );
            assert_eq!(queued, through_queue, "render {byte:#x}");
            let expected = if through_queue { ROW + SIZE } else { 0 };
            assert_eq!(
                queued_bytes, expected,
                "render {byte:#x}: every upload or none"
            );
            queue.submit([encoder.finish()]);
            assert_eq!(read_row(&device, &queue, &texture), [byte; ROW as usize]);
            assert_eq!(
                read_buffers(&device, &queue, buffers),
                vec![vec![byte; SIZE as usize]; buffers.len()]
            );
        }
    }

    #[test]
    fn renders_through_either_staging_in_one_encoder_keep_their_order() {
        let (device, queue, _gpu) = device();
        let mut belt = UploadStagingBelt::queued_within(&device, &queue, 1 << 16, SIZE);
        let targets = [target(&device), target(&device)];
        let mut encoder = encoder(&device);
        // Through the queue, the belt, the queue again, over each other's bytes: each target keeps
        // the bytes of the last render in the encoder that wrote it.
        let routes = [
            stage_render(&device, &mut belt, &mut encoder, None, &[&targets[0]], 0xa1).0,
            stage_render(
                &device,
                &mut belt,
                &mut encoder,
                None,
                &[&targets[0], &targets[1]],
                0xb2,
            )
            .0,
            stage_render(&device, &mut belt, &mut encoder, None, &[&targets[1]], 0xc3).0,
        ];
        assert_eq!(routes, [true, false, true]);
        queue.submit([encoder.finish()]);
        assert_eq!(
            read_buffers(&device, &queue, &[&targets[0], &targets[1]]),
            [vec![0xb2; SIZE as usize], vec![0xc3; SIZE as usize]]
        );
    }

    #[test]
    fn each_staging_grows_from_the_renders_that_used_it() {
        let (device, queue, _gpu) = device();
        let mut belt = UploadStagingBelt::queued_within(&device, &queue, 4, 2 * SIZE);
        let targets = [(); 4].map(|()| target(&device));
        let [a, b, c, d] = &targets;
        let chunk_sizes = |belt: &mut UploadStagingBelt| {
            let belt_chunk_size = belt.belt_chunk_size();
            (
                belt.queue_staging().unwrap().ring.chunk_size,
                belt_chunk_size,
            )
        };
        let initial = chunk_sizes(&mut belt);
        // 32 bytes through the queue, in two chunks of 16: the next render sizes the queue's chunks
        // for 64.
        let mut first = encoder(&device);
        let staged = stage_render(&device, &mut belt, &mut first, None, &[a, b], 1);
        assert_eq!(staged, (true, 2 * SIZE));
        queue.submit([first.finish()]);
        let mut second = encoder(&device);
        stage_render(&device, &mut belt, &mut second, None, &[a, b, c, d], 2);
        assert_eq!(
            chunk_sizes(&mut belt),
            (4 * SIZE, initial.1),
            "the belt is not resized"
        );
        queue.submit([second.finish()]);
        // 64 bytes through the belt: the next render sizes the belt's chunks for 128.
        belt.prepare(&device, 0);
        assert_eq!(
            chunk_sizes(&mut belt),
            (4 * SIZE, 8 * SIZE),
            "the queue is not resized"
        );
        // The belt itself is made anew with that size: its first chunk for 32 bytes has 128. (The
        // old belt holds only chunks of 16 and would make one of 32.)
        let slice = belt.belt.allocate(
            NonZeroU64::new(2 * SIZE).unwrap(),
            NonZeroU64::new(4).unwrap(),
        );
        assert_eq!(slice.buffer().size(), 8 * SIZE);
    }

    /// Records a render through `belt` that declares one buffer's bytes and writes two buffers'.
    #[cfg(debug_assertions)]
    fn write_more_than_declared(device: &Device, belt: &mut UploadStagingBelt) {
        let target = target(device);
        let size = NonZeroU64::new(SIZE).unwrap();
        let mut encoder = encoder(device);
        belt.prepare(device, SIZE);
        for _ in 0..2 {
            belt.write_buffer(&mut encoder, &target, 0, size, [&[1; SIZE as usize][..]]);
        }
        belt.finish_and_recall_on_submit(&encoder);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "the render's uploads wrote other than the bytes `prepare` was told")]
    fn a_render_that_writes_other_than_it_declared_fails_in_debug_builds() {
        let (device, queue, _gpu) = device();
        write_more_than_declared(
            &device,
            &mut UploadStagingBelt::queued(&device, &queue, 1 << 16),
        );
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "the render's uploads wrote other than the bytes `prepare` was told")]
    fn a_render_through_the_belt_alone_that_writes_other_than_it_declared_fails_too() {
        let (device, queue, _gpu) = device();
        // Natively, this stages through the belt alone.
        write_more_than_declared(&device, &mut UploadStagingBelt::new(&device, &queue));
    }

    #[test]
    fn chunks_of_renders_dropped_unsubmitted_are_given_back() {
        let (device, queue, _gpu) = device();
        let mut staging = QueueStaging::new(&device, &queue);
        staging.ring.chunk_size = SIZE;
        let target = target(&device);
        // An encoder dropped unsubmitted.
        let mut dropped = encoder(&device);
        render(&mut staging, &mut dropped, &target, 1, SIZE);
        drop(dropped);
        // A command buffer finished and dropped unsubmitted: it takes the first one's chunk.
        let mut finished = encoder(&device);
        render(&mut staging, &mut finished, &target, 2, SIZE);
        drop(finished.finish());
        assert_eq!(staging.ring.reclaim(), 1);
        assert_eq!(staging.ring.slots.iter().flatten().count(), 1);
    }

    #[test]
    fn two_renders_in_one_encoder_read_their_own_ranges() {
        let (device, queue, _gpu) = device();
        let mut staging = QueueStaging::new(&device, &queue);
        let targets = [target(&device), target(&device)];
        let mut encoder = encoder(&device);
        render(&mut staging, &mut encoder, &targets[0], 0x11, SIZE);
        render(&mut staging, &mut encoder, &targets[1], 0x22, SIZE);
        queue.submit([encoder.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert_eq!(
            read(&device, &queue, &[&targets[0], &targets[1]]),
            [0x11, 0x22]
        );
        // One callback per render, both on the one encoder.
        assert_eq!(staging.ring.reclaim(), 2);
    }

    /// A renderer with a 1x1 target that stages through the queue, on any backend, in chunks of at
    /// least `chunk_size` bytes. With one byte, each upload of its first render takes a chunk of its
    /// own.
    fn queued_renderer(device: &Device, queue: &Queue, chunk_size: u64) -> (Renderer, Resources) {
        let config = RenderTargetConfig {
            format: wgpu::TextureFormat::Rgba8Unorm,
            width: 1,
            height: 1,
        };
        let (mut renderer, resources) = Renderer::new(device, queue, &config);
        renderer.resources.staging_belt = UploadStagingBelt::queued(device, queue, chunk_size);
        (renderer, resources)
    }

    /// The renderer's queue staging.
    fn staging(renderer: &mut Renderer) -> &mut QueueStaging {
        renderer.resources.staging_belt.queue_staging().unwrap()
    }

    fn render_target(device: &Device) -> wgpu::Texture {
        sized_target(device, 1, 1)
    }

    fn sized_target(device: &Device, width: u32, height: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// Records a render that fills `target` with `color` into a new encoder.
    fn render_color(
        device: &Device,
        renderer: &mut Renderer,
        resources: &mut Resources,
        target: &wgpu::Texture,
        color: AlphaColor<Srgb>,
    ) -> CommandEncoder {
        let mut scene = Scene::new(1, 1);
        scene.fill(FillDraw::new(Rect::new(0.0, 0.0, 1.0, 1.0), color));
        render_into(device, renderer, resources, target, &scene)
    }

    /// Records a render of `scene` into `target` into a new encoder.
    fn render_into(
        device: &Device,
        renderer: &mut Renderer,
        resources: &mut Resources,
        target: &wgpu::Texture,
        scene: &Scene,
    ) -> CommandEncoder {
        render_into_at(device, renderer, resources, target, scene, (0, 0))
    }

    /// Records a render of `scene` into `target`, its origin at `offset`, into a new encoder.
    fn render_into_at(
        device: &Device,
        renderer: &mut Renderer,
        resources: &mut Resources,
        target: &wgpu::Texture,
        scene: &Scene,
        offset: (i32, i32),
    ) -> CommandEncoder {
        let mut encoder = encoder(device);
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        renderer
            .render(
                scene,
                resources,
                &mut encoder,
                RenderTarget {
                    view: &view,
                    depth_view: None,
                },
                &TextureBindings::new(),
                RenderOptions {
                    offset,
                    ..RenderOptions::default()
                },
            )
            .unwrap();
        encoder
    }

    #[test]
    fn a_render_at_a_new_size_counts_the_view_config_it_uploads() {
        let (device, queue, _gpu) = device();
        // Made for a 1x1 target: its first render at 2x2 uploads the view config, the next doesn't.
        let (mut renderer, mut resources) = queued_renderer(&device, &queue, 1 << 16);
        let mut scene = Scene::new(2, 2);
        scene.fill(FillDraw::new(Rect::new(0.0, 0.0, 2.0, 2.0), RED));
        let target = sized_target(&device, 2, 2);
        let mut declared = Vec::new();
        for _ in 0..2 {
            let encoder = render_into(&device, &mut renderer, &mut resources, &target, &scene);
            let (bytes, written) = renderer.resources.staging_belt.render_bytes();
            assert_eq!(bytes, written, "declared and written");
            declared.push(bytes);
            queue.submit([encoder.finish()]);
        }
        assert_eq!(declared[0] - declared[1], SIZE_OF_CONFIG.get());
    }

    #[test]
    fn a_render_counts_its_paints_filter_data_and_gradient_ramps_and_a_new_offset() {
        let (device, queue, _gpu) = device();
        let (mut renderer, mut resources) = queued_renderer(&device, &queue, 1 << 16);
        // A gradient (an encoded paint and its ramps), a filter layer (filter data) and an
        // antialiased shape (alphas), well inside the target at either offset.
        let mut scene = Scene::new(16, 16);
        let gradient = Gradient::new_linear((0.0, 0.0), (16.0, 0.0)).with_stops([RED, BLUE]);
        scene.fill(FillDraw::new(Rect::new(0.0, 0.0, 16.0, 8.0), &gradient));
        let blur = Filter::from_primitive(FilterPrimitive::gaussian_blur(1.0, EdgeMode::None));
        scene.push_layer(Layer::default().with_filter(blur), Affine::IDENTITY);
        let circle = Circle::new((8.0, 12.0), 3.0).to_path(0.1);
        scene.fill(FillDraw::new(&circle, RED));
        scene.pop_layer();
        let target = sized_target(&device, 32, 32);
        // The first render uploads the ramps and the view config (a new size), the second neither,
        // the third the view config again (a new offset).
        let mut declared = Vec::new();
        for offset in [(0, 0), (0, 0), (3, 5)] {
            let encoder = render_into_at(
                &device,
                &mut renderer,
                &mut resources,
                &target,
                &scene,
                offset,
            );
            let (bytes, written) = renderer.resources.staging_belt.render_bytes();
            assert_eq!(bytes, written, "offset {offset:?}: declared and written");
            declared.push(bytes);
            queue.submit([encoder.finish()]);
        }
        let config = SIZE_OF_CONFIG.get();
        assert!(
            declared[0] > declared[1] + config,
            "the ramps: {declared:?}"
        );
        assert_eq!(
            declared[2],
            declared[1] + config,
            "the view config: {declared:?}"
        );
    }

    #[test]
    fn a_render_picks_its_staging_by_the_bytes_it_writes_not_the_rows_it_reserves() {
        const BUDGET: u64 = 4096;
        let (device, queue, _gpu) = device();
        // An antialiased circle: its alpha mask is a few bytes in a data texture whose rows are far
        // wider than the budget.
        let mut scene = Scene::new(1, 1);
        let circle = Circle::new((0.5, 0.5), 0.4).to_path(0.01);
        scene.fill(FillDraw::new(&circle, RED));
        let mut pixels = Vec::new();
        for (budget, through_queue) in [(BUDGET, true), (0, false)] {
            let (mut renderer, mut resources) = queued_renderer(&device, &queue, 1);
            // One chunk takes the whole render.
            renderer.resources.staging_belt =
                UploadStagingBelt::queued_within(&device, &queue, 1 << 20, budget);
            let target = render_target(&device);
            let encoder = render_into(&device, &mut renderer, &mut resources, &target, &scene);
            let staging_belt = &mut renderer.resources.staging_belt;
            assert_eq!(
                staging_belt.render_queued(),
                through_queue,
                "budget {budget}"
            );
            let reserved = queued_bytes(staging_belt);
            if through_queue {
                assert!(reserved > BUDGET, "{reserved} bytes reserved: whole rows");
            } else {
                assert_eq!(reserved, 0, "nothing through the queue");
            }
            queue.submit([encoder.finish()]);
            pixels.extend(read_pixels(&device, &queue, &[&target]));
        }
        assert_eq!(
            pixels[0], pixels[1],
            "the same pixel through either staging"
        );
        assert!(
            pixels[0][0] > 0 && pixels[0][0] < 255,
            "partly covered: {pixels:?}"
        );
    }

    /// The pixel of each 1x1 target.
    fn read_pixels(device: &Device, queue: &Queue, targets: &[&wgpu::Texture]) -> Vec<[u8; 4]> {
        let row = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: row * targets.len() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = encoder(device);
        for (i, target) in targets.iter().enumerate() {
            encoder.copy_texture_to_buffer(
                target.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: row * i as u64,
                        bytes_per_row: None,
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
        }
        queue.submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let bytes = readback.slice(..).get_mapped_range().unwrap();
        bytes
            .chunks(row as usize)
            .map(|pixel| pixel[..4].try_into().unwrap())
            .collect()
    }

    #[test]
    fn renders_on_two_encoders_submitted_in_either_order_read_their_own_uploads() {
        let (device, queue, _gpu) = device();
        let (mut renderer, mut resources) = queued_renderer(&device, &queue, 1);
        let targets = [render_target(&device), render_target(&device)];
        for order in [[0, 1], [1, 0]] {
            let red = render_color(&device, &mut renderer, &mut resources, &targets[0], RED);
            let blue = render_color(&device, &mut renderer, &mut resources, &targets[1], BLUE);
            let mut command_buffers = [Some(red.finish()), Some(blue.finish())];
            for index in order {
                queue.submit(command_buffers[index].take());
            }
            assert_eq!(
                read_pixels(&device, &queue, &[&targets[0], &targets[1]]),
                [[255, 0, 0, 255], [0, 0, 255, 255]],
                "submit order {order:?}"
            );
        }
    }

    /// How many entries closed renders gave back since the renderer last took them back.
    fn given_back(renderer: &mut Renderer) -> usize {
        staging(renderer).begin_render()
    }

    /// How many chunks the renderer's queue staging holds.
    fn chunks(renderer: &mut Renderer) -> usize {
        staging(renderer).ring.slots.iter().flatten().count()
    }

    #[test]
    fn renders_dropped_unsubmitted_give_their_chunks_back() {
        let (device, queue, _gpu) = device();
        let (mut renderer, mut resources) = queued_renderer(&device, &queue, 1);
        let target = render_target(&device);
        assert_eq!(given_back(&mut renderer), 0);
        // An encoder dropped unsubmitted.
        drop(render_color(
            &device,
            &mut renderer,
            &mut resources,
            &target,
            RED,
        ));
        assert!(given_back(&mut renderer) > 0);
        // A command buffer finished and dropped unsubmitted.
        drop(render_color(&device, &mut renderer, &mut resources, &target, RED).finish());
        assert!(given_back(&mut renderer) > 0);
        // What is given back is used again correctly.
        let blue = render_color(&device, &mut renderer, &mut resources, &target, BLUE);
        queue.submit([blue.finish()]);
        assert_eq!(read_pixels(&device, &queue, &[&target]), [[0, 0, 255, 255]]);
    }

    #[test]
    fn a_render_that_fits_the_tail_still_takes_back_what_was_given_back() {
        let (device, queue, _gpu) = device();
        // Every render here fits in one chunk.
        let (mut renderer, mut resources) = queued_renderer(&device, &queue, 1 << 20);
        let target = render_target(&device);
        let burst: Vec<_> = (0..8)
            .map(|_| render_color(&device, &mut renderer, &mut resources, &target, RED).finish())
            .collect();
        let tail_used = |renderer: &mut Renderer| {
            let ring = &staging(renderer).ring;
            ring.slot(ring.tail.unwrap()).used
        };
        let burst_used = tail_used(&mut renderer);
        queue.submit(burst);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        // One more render, through the renderer's entry; its uploads fit in the tail chunk.
        let blue = render_color(&device, &mut renderer, &mut resources, &target, BLUE);
        // It took the burst's chunk back when it started, and wrote from the chunk's start.
        assert_eq!(given_back(&mut renderer), 0, "taken back by the render");
        assert!(
            tail_used(&mut renderer) < burst_used,
            "the tail chunk was reset before the render"
        );
        assert_eq!(chunks(&mut renderer), 1, "no new chunk");
        queue.submit([blue.finish()]);
        assert_eq!(read_pixels(&device, &queue, &[&target]), [[0, 0, 255, 255]]);
    }

    /// Calls `entry`, which must stage nothing, on a renderer after a burst of renders that are
    /// done, about two renders a chunk, and asserts that it took the burst's chunks back when it
    /// started: all of them but the tail are idle, for reuse, within the cap.
    fn assert_takes_back_what_was_given_back(
        entry: impl FnOnce(&Device, &mut Renderer, &mut Resources, &wgpu::Texture),
    ) {
        let (device, queue, _gpu) = device();
        let (mut renderer, mut resources) = queued_renderer(&device, &queue, 1);
        let target = render_target(&device);
        let burst: Vec<_> = (0..20)
            .map(|_| render_color(&device, &mut renderer, &mut resources, &target, RED).finish())
            .collect();
        queue.submit(burst);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let held = chunks(&mut renderer);
        entry(&device, &mut renderer, &mut resources, &target);
        assert_eq!(given_back(&mut renderer), 0, "taken back by the render");
        let ring = &staging(&mut renderer).ring;
        assert_eq!(ring.idle.len(), held - 1, "every chunk but the tail idle");
        assert!(
            ring.idle_bytes <= ring.idle_cap(),
            "idle chunks within the cap"
        );
    }

    /// Renders `scene` into `target` with no texture bindings.
    fn try_render(
        device: &Device,
        renderer: &mut Renderer,
        resources: &mut Resources,
        target: &wgpu::Texture,
        scene: &Scene,
    ) -> Result<(), RenderError> {
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        renderer.render(
            scene,
            resources,
            &mut encoder(device),
            RenderTarget {
                view: &view,
                depth_view: None,
            },
            &TextureBindings::new(),
            RenderOptions::default(),
        )
    }

    #[test]
    fn a_failed_render_still_takes_back_what_was_given_back() {
        // A render of a scene that samples a texture without a binding fails before it uploads.
        let mut scene = Scene::new(1, 1);
        let image = Image {
            image: ImageSource::external_texture(TextureId(1), TextureRegion::Full, false),
            sampler: ImageSampler::default(),
        };
        scene.fill(FillDraw::new(Rect::new(0.0, 0.0, 1.0, 1.0), &image));
        assert_takes_back_what_was_given_back(|device, renderer, resources, target| {
            let result = try_render(device, renderer, resources, target, &scene);
            assert!(
                matches!(
                    result,
                    Err(RenderError::MissingTextureBinding(TextureId(1)))
                ),
                "{result:?}"
            );
        });
    }

    #[test]
    fn a_render_that_fails_before_it_renders_the_scene_still_takes_back_what_was_given_back() {
        // A pixmap that no atlas page can hold (with its padding, it is wider than a page can be)
        // fails the render while it uploads the scene's pixmaps, before it renders the scene.
        let mut scene = Scene::new(1, 1);
        let image = Image {
            image: ImageSource::Pixmap(Arc::new(Pixmap::new(u16::MAX, 1))),
            sampler: ImageSampler::default(),
        };
        scene.fill(FillDraw::new(Rect::new(0.0, 0.0, 1.0, 1.0), &image));
        assert_takes_back_what_was_given_back(|device, renderer, resources, target| {
            let result = try_render(device, renderer, resources, target, &scene);
            assert!(
                matches!(result, Err(RenderError::PixmapAtlasAllocation(_))),
                "{result:?}"
            );
        });
    }

    #[test]
    #[cfg(feature = "probe")]
    fn a_failed_probe_still_takes_back_what_was_given_back() {
        assert_takes_back_what_was_given_back(|_, renderer, _, _| {
            let result = renderer.probe(&[], false);
            assert!(
                matches!(result, Err(crate::WgpuProbeError::NoElements)),
                "{result:?}"
            );
        });
    }
}
