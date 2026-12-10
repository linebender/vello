// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Glyph atlas cache with LRU eviction.

use super::commands::AtlasCommandRecorder;
use super::key::GlyphCacheKey;
#[cfg(all(debug_assertions, feature = "std"))]
use super::key::SUBPIXEL_BUCKETS;
use super::region::{AtlasSlot, RasterMetrics};
use crate::{BitmapGlyphKey, Pixmap};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt::{Debug, Formatter};
use foldhash::fast::FixedState;
use hashbrown::HashMap;
use hashbrown::hash_map::RawEntryMut;
use smallvec::SmallVec;
pub use vello_common::image_cache::ImageCache;
pub use vello_common::multi_atlas::AtlasConfig;
use vello_common::paint::ImageId;

/// Deterministic hash map type alias.
///
/// Uses `foldhash::fast::FixedState` instead of the default random-seeded hasher
/// so that iteration order is identical across processes. This ensures that LRU
/// eviction deallocates atlas regions in a deterministic order, producing
/// reproducible atlas packing regardless of which binary (CPU / GPU) runs.
type FixedHashMap<K, V> = HashMap<K, V, FixedState>;

/// Fixed seed for deterministic hashing across all glyph cache maps.
const HASH_SEED: u64 = 0;
/// Compile-time empty map for static (non-variable) glyph entries.
const EMPTY_GLYPH_MAP: FixedHashMap<GlyphCacheKey, GlyphCacheEntry> =
    FixedHashMap::with_hasher(FixedState::with_seed(HASH_SEED));
/// Compile-time empty map for variable-font glyph entries, keyed by variation coordinates.
const EMPTY_VAR_MAP: FixedHashMap<VarKey, FixedHashMap<GlyphCacheKey, GlyphCacheEntry>> =
    FixedHashMap::with_hasher(FixedState::with_seed(HASH_SEED));

/// Padding in pixels added to each side of a glyph to prevent texture bleeding.
///
/// The GPU renderer samples atlas sub-images via `Extend::Pad`, which
/// clamps out-of-bounds coordinates to the edge texel. Without at least 1px of
/// transparent padding, strip-rasteriser overshoot at glyph boundaries would
/// either duplicate the edge row/column or bleed in content from a neighbouring
/// glyph allocation. 1px is sufficient: the overshoot is sub-pixel, and the
/// transparent padding absorbs it. This padding also enables a future switch to
/// native bilinear sampling in the GPU renderer.
pub const GLYPH_PADDING: u16 = 1;

/// The serial in `GlyphAtlas::entry_serials` for an image id that isn't the slot of a cached
/// glyph.
const EVICTED: u64 = u64::MAX;

/// The budget of a [`GlyphAtlas`] for the decoded images of bitmap glyphs drawn as pixmaps: 8 MiB,
/// about 120 glyphs of Noto Color Emoji's 136×128 strike. Each image is charged the capacity of its
/// pixel buffer, which an image from a `BitmapGlyphProvider` can have beyond its size, but at
/// least [`MIN_DECODED_BITMAP_CHARGE`]. Images that don't fit are decoded again on every draw,
/// until aged-out images make room.
const MAX_DECODED_BITMAP_BYTES: usize = 8 << 20;

/// The least that a kept decoded image is charged against [`MAX_DECODED_BITMAP_BYTES`]: 4 KiB, the
/// pixels of a 32×32 image. It bounds the number of kept images to 2048, whatever their size.
const MIN_DECODED_BITMAP_CHARGE: usize = 4 << 10;

/// Configuration for glyph cache behavior.
#[derive(Clone, Debug)]
pub struct GlyphCacheConfig {
    /// Maximum age (in frames) before an unused entry is evicted.
    pub max_entry_age: u64,
    /// How often (in frames) to run the eviction pass.
    pub eviction_frequency: u64,
    /// Maximum font size (in ppem) that will be cached. Glyphs rendered at
    /// sizes above this threshold are drawn directly each frame, since very
    /// large glyphs consume disproportionate atlas space.
    ///
    /// Bitmap glyphs above it are drawn as pixmaps, from decoded images that the
    /// atlas keeps while runs draw them.
    pub max_cached_font_size: f32,
}

impl Default for GlyphCacheConfig {
    fn default() -> Self {
        Self {
            max_entry_age: 64,
            eviction_frequency: 64,
            max_cached_font_size: 128.0,
        }
    }
}

/// A bitmap glyph pixmap awaiting GPU upload.
///
/// Accumulated during glyph encoding when a bitmap glyph is inserted into the
/// atlas cache. The application must drain these via
/// [`GlyphAtlas::drain_pending_uploads`] and upload each pixmap to the
/// GPU atlas at the position indicated by `image_id` (look up via
/// `ImageCache::get` to obtain atlas layer and offset).
#[derive(Debug)]
pub struct PendingBitmapUpload {
    /// The image ID allocated in the shared `ImageCache`.
    /// Use `image_cache.get(image_id)` to obtain `atlas_id` and `offset`.
    pub image_id: ImageId,
    /// The bitmap pixel data to upload.
    pub pixmap: Arc<Pixmap>,
    /// The atlas slot information for this glyph (includes dimensions).
    pub atlas_slot: AtlasSlot,
}

/// An atlas region that must be cleared to transparent.
///
/// Accumulated during eviction ([`GlyphAtlas::maintain`]) for every evicted
/// glyph. The application must drain these via
/// [`GlyphAtlas::drain_pending_clear_rects`] **after** calling `maintain` so
/// that freed atlas regions are zeroed before the slot is reused on a
/// subsequent frame. This prevents stale pixel data from bleeding through
/// when the renderer composites (`SrcOver`) onto the atlas.
#[derive(Clone, Copy, Debug)]
pub struct PendingClearRect {
    /// Which atlas page contains this region.
    pub page_index: u32,
    /// X position of the padded region in the atlas (pixels).
    pub x: u16,
    /// Y position of the padded region in the atlas (pixels).
    pub y: u16,
    /// Width of the padded region (pixels).
    pub width: u16,
    /// Height of the padded region (pixels).
    pub height: u16,
}

/// Core glyph atlas cache data shared by all renderer backends.
///
/// Contains the cache entries, LRU tracking, pending uploads, and statistics.
/// Does **not** own the atlas pixel storage — that responsibility belongs to the
/// concrete wrapper types provided by the integrating renderer crate.
///
/// It also keeps the decoded images of the bitmap glyphs that are drawn as pixmaps instead of
/// from the atlas, because of their transform or font size or because the atlas is full, within a
/// budget of 8 MiB. They take no atlas space and are never evicted to make room in it. They age by
/// the last run that drew them: unlike cached glyphs, they are not kept by rendering a scene that
/// draws them, which holds its own reference to the image.
pub struct GlyphAtlas {
    /// Eviction configuration.
    eviction_config: GlyphCacheConfig,
    /// Entries for non-variable fonts.
    static_entries: FixedHashMap<GlyphCacheKey, GlyphCacheEntry>,
    /// Entries for variable fonts, keyed by variation coordinates.
    variable_entries: FixedHashMap<VarKey, FixedHashMap<GlyphCacheKey, GlyphCacheEntry>>,
    /// Current frame serial for LRU tracking.
    serial: u64,
    /// Serial of last eviction pass.
    last_eviction_serial: u64,
    /// Total cached glyph count (across all maps).
    entry_count: usize,
    /// The serial in which each cached glyph was last used, indexed by the image id of its atlas
    /// slot. [`EVICTED`] for ids that aren't the slot of a cached glyph, which in an image cache
    /// shared with other images includes theirs.
    entry_serials: Vec<u64>,
    /// Bitmap glyphs awaiting GPU upload.
    pending_uploads: Vec<PendingBitmapUpload>,
    /// Atlas regions that must be cleared to transparent before compositing.
    pending_clear_rects: Vec<PendingClearRect>,
    /// Outline and COLR glyph commands awaiting replay, indexed by atlas page.
    /// Uses `SmallVec` with inline capacity of 1 because most applications use
    /// a single atlas page; the common case avoids heap allocation entirely.
    pending_atlas_commands: SmallVec<[Option<AtlasCommandRecorder>; 1]>,
    /// The decoded images of bitmap glyphs drawn as pixmaps.
    decoded_bitmaps: FixedHashMap<BitmapGlyphKey, DecodedBitmap>,
    /// The sum of the charges of `decoded_bitmaps`, at most [`MAX_DECODED_BITMAP_BYTES`].
    decoded_bitmap_bytes: usize,
    /// Number of cache hits since last `clear_stats()`.
    cache_hits: u64,
    /// Number of cache misses since last `clear_stats()`.
    cache_misses: u64,
}

impl GlyphAtlas {
    /// Creates a new empty core cache with default eviction settings.
    pub fn new() -> Self {
        Self::with_config(GlyphCacheConfig::default())
    }

    /// Creates a new empty core cache with custom eviction settings.
    pub fn with_config(eviction_config: GlyphCacheConfig) -> Self {
        Self {
            eviction_config,
            static_entries: EMPTY_GLYPH_MAP,
            variable_entries: EMPTY_VAR_MAP,
            serial: 0,
            last_eviction_serial: 0,
            entry_count: 0,
            entry_serials: Vec::new(),
            pending_uploads: Vec::new(),
            pending_clear_rects: Vec::new(),
            pending_atlas_commands: SmallVec::new(),
            decoded_bitmaps: FixedHashMap::with_hasher(FixedState::with_seed(HASH_SEED)),
            decoded_bitmap_bytes: 0,
            cache_hits: 0,
            cache_misses: 0,
        }
    }

    /// Returns a reference to the cache configuration.
    pub fn config(&self) -> &GlyphCacheConfig {
        &self.eviction_config
    }

    /// Look up a cached glyph.
    pub fn get(&mut self, key: &GlyphCacheKey) -> Option<AtlasSlot> {
        let serial = self.serial;
        let entries = if key.var_coords.is_empty() {
            &mut self.static_entries
        } else {
            match self
                .variable_entries
                .raw_entry_mut()
                .from_key(&VarLookupKey(&key.var_coords))
            {
                RawEntryMut::Occupied(e) => e.into_mut(),
                RawEntryMut::Vacant(_) => {
                    self.cache_misses += 1;
                    return None;
                }
            }
        };

        match entries.get(key) {
            Some(entry) => {
                self.entry_serials[entry.atlas_slot.image_id.as_u32() as usize] = serial;
                self.cache_hits += 1;
                Some(entry.atlas_slot)
            }
            None => {
                self.cache_misses += 1;
                None
            }
        }
    }

    /// Mark the cached glyph in the atlas slot `image_id` as used, as looking it up does, and
    /// return whether there is one.
    ///
    /// Renderers call this for every cached glyph a scene draws when they render it, so that a
    /// scene keeps its glyphs while it is rendered, however long ago it was encoded.
    pub fn mark_used(&mut self, image_id: ImageId) -> bool {
        match self.entry_serials.get_mut(image_id.as_u32() as usize) {
            Some(serial) if *serial != EVICTED => {
                *serial = self.serial;
                true
            }
            _ => false,
        }
    }

    /// Look up the decoded image of a bitmap glyph that was drawn as a pixmap, and mark it as
    /// used.
    pub(crate) fn decoded_bitmap(&mut self, key: &BitmapGlyphKey) -> Option<Arc<Pixmap>> {
        let decoded = self.decoded_bitmaps.get_mut(key)?;
        decoded.last_used = self.serial;
        Some(Arc::clone(&decoded.pixmap))
    }

    /// Keep the decoded image of a bitmap glyph that is drawn as a pixmap, unless it is empty or
    /// its charge (see [`MAX_DECODED_BITMAP_BYTES`]) would exceed the budget.
    ///
    /// Drawing the same `Arc` again also lets a renderer that uploads pixmaps, such as Vello GPU,
    /// find it already uploaded while it is still in its image atlas.
    pub(crate) fn keep_decoded_bitmap(&mut self, key: BitmapGlyphKey, pixmap: &Arc<Pixmap>) {
        if pixmap.width() == 0 || pixmap.height() == 0 {
            return;
        }
        let charge = pixmap
            .capacity()
            .saturating_mul(4)
            .max(MIN_DECODED_BITMAP_CHARGE);
        let Some(bytes) = self
            .decoded_bitmap_bytes
            .checked_add(charge)
            .filter(|&bytes| bytes <= MAX_DECODED_BITMAP_BYTES)
        else {
            return;
        };
        let previous = self.decoded_bitmaps.insert(
            key,
            DecodedBitmap {
                pixmap: Arc::clone(pixmap),
                charge,
                last_used: self.serial,
            },
        );
        debug_assert!(previous.is_none(), "the decoded image is already kept");
        self.decoded_bitmap_bytes = bytes;
    }

    /// Allocate atlas space and insert a cache entry.
    ///
    /// The glyph must not be cached already (look it up with [`get`](Self::get) first): its old
    /// entry's atlas slot would never be freed. Debug builds panic if it is.
    ///
    /// Returns the allocated [`AtlasSlot`] on success.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "atlas offsets fit in u16 at reasonable atlas sizes"
    )]
    pub fn insert_entry(
        &mut self,
        image_cache: &mut ImageCache,
        key: GlyphCacheKey,
        raster_metrics: RasterMetrics,
    ) -> Option<AtlasSlot> {
        let padding = GLYPH_PADDING.checked_mul(2)?;
        let padded_w = raster_metrics.width.checked_add(padding)?;
        let padded_h = raster_metrics.height.checked_add(padding)?;

        let image_id = image_cache.allocate(padded_w, padded_h, 0).ok()?;
        let resource = image_cache.get(image_id)?;
        let page_index = resource.atlas_id.as_u32() as usize;

        let x = resource.offset[0] + GLYPH_PADDING;
        let y = resource.offset[1] + GLYPH_PADDING;

        let atlas_slot = AtlasSlot {
            image_id,
            page_index: page_index as u32,
            x,
            y,
            width: raster_metrics.width,
            height: raster_metrics.height,
            bearing_x: raster_metrics.bearing_x,
            bearing_y: raster_metrics.bearing_y,
        };

        let index = image_id.as_u32() as usize;
        if self.entry_serials.len() <= index {
            self.entry_serials.resize(index + 1, EVICTED);
        }
        self.entry_serials[index] = self.serial;

        let entry = GlyphCacheEntry { atlas_slot };

        let entries = if key.var_coords.is_empty() {
            &mut self.static_entries
        } else {
            match self
                .variable_entries
                .raw_entry_mut()
                .from_key(&VarLookupKey(&key.var_coords))
            {
                RawEntryMut::Occupied(e) => e.into_mut(),
                RawEntryMut::Vacant(e) => e.insert(key.var_coords.clone(), EMPTY_GLYPH_MAP).1,
            }
        };

        let previous = entries.insert(key, entry);
        debug_assert!(previous.is_none(), "the glyph is already cached");
        self.entry_count += 1;

        Some(atlas_slot)
    }

    /// Allocate atlas space, insert a cache entry, and return the page recorder.
    ///
    /// As for [`insert_entry`](Self::insert_entry), the glyph must not be cached already.
    pub fn insert(
        &mut self,
        image_cache: &mut ImageCache,
        key: GlyphCacheKey,
        raster_metrics: RasterMetrics,
    ) -> Option<(AtlasSlot, &mut AtlasCommandRecorder)> {
        let atlas_slot = self.insert_entry(image_cache, key, raster_metrics)?;
        let (atlas_w, atlas_h) = image_cache.atlas_manager().config().atlas_size;
        let recorder = self.recorder_for_page(atlas_slot.page_index, atlas_w, atlas_h);
        Some((atlas_slot, recorder))
    }

    /// Drain all pending bitmap uploads, keeping the allocation for reuse.
    pub fn drain_pending_uploads(&mut self) -> impl Iterator<Item = PendingBitmapUpload> + '_ {
        self.pending_uploads.drain(..)
    }

    /// Drain all pending clear rects, keeping the allocation for reuse.
    pub fn drain_pending_clear_rects(&mut self) -> impl Iterator<Item = PendingClearRect> + '_ {
        self.pending_clear_rects.drain(..)
    }

    /// Queue a bitmap pixmap for later processing.
    pub fn push_pending_upload(
        &mut self,
        image_id: ImageId,
        pixmap: Arc<Pixmap>,
        atlas_slot: AtlasSlot,
    ) {
        self.pending_uploads.push(PendingBitmapUpload {
            image_id,
            pixmap,
            atlas_slot,
        });
    }

    /// Replay all pending atlas command recorders (one per dirty page).
    ///
    /// The closure receives each non-empty recorder by mutable reference.
    /// All pending commands are cleared after replay, including when the closure
    /// returns an error. The recorder allocations are kept for reuse next frame.
    pub fn replay_pending_atlas_commands<E>(
        &mut self,
        mut f: impl FnMut(&mut AtlasCommandRecorder) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut result = Ok(());

        for slot in &mut self.pending_atlas_commands {
            if let Some(recorder) = slot.as_mut()
                && !recorder.commands.is_empty()
            {
                if result.is_ok() {
                    result = f(recorder);
                }
                recorder.commands.clear();
            }
        }

        result
    }

    /// Get (or create) the command recorder for the given atlas page.
    pub fn recorder_for_page(
        &mut self,
        page_index: u32,
        atlas_width: u16,
        atlas_height: u16,
    ) -> &mut AtlasCommandRecorder {
        let idx = page_index as usize;
        if self.pending_atlas_commands.len() <= idx {
            self.pending_atlas_commands.resize_with(idx + 1, || None);
        }
        self.pending_atlas_commands[idx]
            .get_or_insert_with(|| AtlasCommandRecorder::new(page_index, atlas_width, atlas_height))
    }

    /// Advance the frame counter and potentially evict old entries.
    ///
    /// An entry is used in a frame when it is looked up while a scene is encoded, or marked with
    /// [`mark_used`](Self::mark_used) while one is rendered. The decoded images of bitmap glyphs
    /// drawn as pixmaps are evicted after the same number of frames, but are used only when a run
    /// draws them, not when a scene that draws them is rendered.
    pub fn maintain(&mut self, image_cache: &mut ImageCache) {
        self.tick();
        let frames_since_eviction = self.serial - self.last_eviction_serial;
        if frames_since_eviction < self.eviction_config.eviction_frequency {
            return;
        }

        self.last_eviction_serial = self.serial;
        let max_age = self.eviction_config.max_entry_age;
        self.evict_old_entries(image_cache, max_age);
        let serial = self.serial;
        let decoded_bitmap_bytes = &mut self.decoded_bitmap_bytes;
        self.decoded_bitmaps.retain(|_, decoded| {
            let keep = serial - decoded.last_used <= max_age;
            if !keep {
                *decoded_bitmap_bytes -= decoded.charge;
            }
            keep
        });
    }

    /// Evict the entries that weren't used in the current frame or in the `frames` frames before
    /// it, to make room for an image that doesn't fit into the atlas, and return their padded
    /// atlas regions, which must be cleared before anything else is written to them.
    ///
    /// Renderers call this while they render a scene, after they marked the glyphs that it draws
    /// with [`mark_used`](Self::mark_used) and wrote every pending glyph into the atlas: an evicted
    /// entry's pending writes would still be made, into a region that may hold something else.
    pub fn evict_unused(
        &mut self,
        image_cache: &mut ImageCache,
        frames: u64,
    ) -> impl Iterator<Item = PendingClearRect> + use<'_> {
        debug_assert!(
            self.pending_uploads.is_empty()
                && self
                    .pending_atlas_commands
                    .iter()
                    .flatten()
                    .all(|recorder| recorder.commands.is_empty()),
            "glyphs must not be evicted while atlas writes are pending"
        );
        let first_evicted = self.pending_clear_rects.len();
        self.evict_old_entries(image_cache, frames);
        self.pending_clear_rects.drain(first_evicted..)
    }

    /// Advance the frame counter.
    fn tick(&mut self) {
        self.serial += 1;
    }

    /// Evict entries that were last used more than `max_age` frames ago.
    ///
    /// For each evicted entry, queues a [`PendingClearRect`] covering the full
    /// padded atlas region. The application must drain these via
    /// [`drain_pending_clear_rects`](GlyphAtlas::drain_pending_clear_rects) and
    /// zero each region so that stale pixel data doesn't bleed through when
    /// the slot is later reused and composited with `SrcOver`.
    fn evict_old_entries(&mut self, image_cache: &mut ImageCache, max_age: u64) {
        let serial = self.serial;
        let entry_count = &mut self.entry_count;
        let entry_serials = &mut self.entry_serials;
        let pending_clear_rects = &mut self.pending_clear_rects;

        let mut should_retain = |entry: &GlyphCacheEntry| -> bool {
            let entry_serial = &mut entry_serials[entry.atlas_slot.image_id.as_u32() as usize];
            let age = serial - *entry_serial;
            if age > max_age {
                *entry_serial = EVICTED;
                image_cache.deallocate(entry.atlas_slot.image_id);
                *entry_count = entry_count.saturating_sub(1);
                push_clear_rect_for_slot(pending_clear_rects, &entry.atlas_slot);
                false
            } else {
                true
            }
        };

        self.static_entries.retain(|_, entry| should_retain(entry));

        self.variable_entries.retain(|_, entries| {
            entries.retain(|_, entry| should_retain(entry));
            !entries.is_empty()
        });
    }

    /// Clear all cache entries, pending work queues, and statistics.
    pub fn clear(&mut self) {
        self.static_entries.clear();
        self.variable_entries.clear();
        self.serial = 0;
        self.last_eviction_serial = 0;
        self.entry_count = 0;
        self.entry_serials.clear();
        self.pending_uploads.clear();
        self.pending_clear_rects.clear();
        self.pending_atlas_commands.clear();
        self.decoded_bitmaps.clear();
        self.decoded_bitmap_bytes = 0;
        self.cache_hits = 0;
        self.cache_misses = 0;
    }

    /// Get the number of cached glyphs.
    #[inline]
    pub fn len(&self) -> usize {
        self.entry_count
    }

    /// Returns `true` if the cache contains no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entry_count == 0
    }

    /// Get the number of cache hits since last `clear_stats()`.
    #[inline]
    pub fn cache_hits(&self) -> u64 {
        self.cache_hits
    }

    /// Get the number of cache misses since last `clear_stats()`.
    #[inline]
    pub fn cache_misses(&self) -> u64 {
        self.cache_misses
    }

    /// Reset cache hit/miss counters without clearing the cache itself.
    pub fn clear_stats(&mut self) {
        self.cache_hits = 0;
        self.cache_misses = 0;
    }
}

/// Queue a clear rect covering the full padded region of an evicted atlas slot.
///
/// The slot's `x`/`y` are already inset by [`GLYPH_PADDING`] from the
/// allocation origin, so we subtract it back to get the padded top-left
/// corner and add `2 * GLYPH_PADDING` to each dimension.
fn push_clear_rect_for_slot(pending: &mut Vec<PendingClearRect>, slot: &AtlasSlot) {
    pending.push(PendingClearRect {
        page_index: slot.page_index,
        x: slot.x - GLYPH_PADDING,
        y: slot.y - GLYPH_PADDING,
        width: slot.width + 2 * GLYPH_PADDING,
        height: slot.height + 2 * GLYPH_PADDING,
    });
}

/// Statistics about cached glyphs.
#[cfg(all(debug_assertions, feature = "std"))]
#[derive(Debug)]
pub struct GlyphCacheStats {
    /// Number of glyphs from static (non-variable) fonts.
    pub static_glyphs: usize,
    /// Number of glyphs from variable fonts.
    pub variable_glyphs: usize,
    /// Number of atlas pages currently allocated.
    pub page_count: usize,
    /// Number of unique glyph IDs (same glyph may have multiple entries due to subpixel).
    pub unique_glyph_ids: usize,
    /// Distribution of entries across subpixel buckets.
    pub subpixel_distribution: [usize; SUBPIXEL_BUCKETS as usize],
    /// List of unique font sizes used.
    pub sizes_used: Vec<f32>,
}

#[cfg(all(debug_assertions, feature = "std"))]
impl GlyphCacheStats {
    /// Total number of cached glyph entries (static + variable).
    pub fn total_glyphs(&self) -> usize {
        self.static_glyphs + self.variable_glyphs
    }
}

#[cfg(all(debug_assertions, feature = "std"))]
impl GlyphAtlas {
    /// Get detailed statistics about cached glyphs.
    pub fn stats(&self, page_count: usize) -> GlyphCacheStats {
        use std::collections::HashSet;

        let mut unique_ids = HashSet::new();
        let mut subpixel_dist = [0; SUBPIXEL_BUCKETS as usize];
        let mut sizes = HashSet::new();

        for key in self.static_entries.keys() {
            unique_ids.insert(key.glyph_id);
            subpixel_dist[key.subpixel_x as usize] += 1;
            sizes.insert(key.size_bits);
        }

        let variable_count: usize = self.variable_entries.values().map(|m| m.len()).sum();

        for entries in self.variable_entries.values() {
            for key in entries.keys() {
                unique_ids.insert(key.glyph_id);
                subpixel_dist[key.subpixel_x as usize] += 1;
                sizes.insert(key.size_bits);
            }
        }

        GlyphCacheStats {
            static_glyphs: self.static_entries.len(),
            variable_glyphs: variable_count,
            page_count,
            unique_glyph_ids: unique_ids.len(),
            subpixel_distribution: subpixel_dist,
            sizes_used: sizes.into_iter().map(f32::from_bits).collect(),
        }
    }

    /// Log cache hit/miss statistics at debug level.
    pub fn log_hit_miss_stats(&self) {
        let total = self.cache_hits + self.cache_misses;
        let hit_rate = if total > 0 {
            (self.cache_hits as f64 / total as f64) * 100.0
        } else {
            0.0
        };
        log::debug!("=== Cache Hit/Miss Statistics ===");
        log::debug!("Cache hits:   {}", self.cache_hits);
        log::debug!("Cache misses: {}", self.cache_misses);
        log::debug!("Total lookups: {}", total);
        log::debug!("Hit rate:     {:.2}%", hit_rate);
    }

    /// Log detailed atlas statistics at debug level.
    pub fn log_atlas_stats(&self, page_count: usize) {
        let stats = self.stats(page_count);
        log::debug!("=== Glyph Atlas Statistics ===");
        log::debug!("Total cached glyphs: {}", stats.total_glyphs());
        log::debug!("Unique glyph IDs: {}", stats.unique_glyph_ids);
        log::debug!("Atlas pages: {}", stats.page_count);
        log::debug!("Static font glyphs: {}", stats.static_glyphs);
        log::debug!("Variable font glyphs: {}", stats.variable_glyphs);
        log::debug!("Subpixel distribution: {:?}", stats.subpixel_distribution);
        log::debug!("Font sizes: {:?}", stats.sizes_used);

        if stats.unique_glyph_ids > 0 {
            let ratio = stats.total_glyphs() as f32 / stats.unique_glyph_ids as f32;
            log::debug!("Avg entries per unique glyph: {:.2}", ratio);
        }
    }

    /// Returns all cached glyph keys (for debugging).
    pub fn all_keys(&self) -> impl Iterator<Item = &GlyphCacheKey> {
        self.static_entries
            .keys()
            .chain(self.variable_entries.values().flat_map(|e| e.keys()))
    }

    /// Log all cached keys grouped by glyph ID at debug level.
    ///
    /// This is useful for understanding why the same glyph appears multiple
    /// times in the atlas (e.g., different subpixel positions or sizes).
    pub fn log_keys_grouped(&self) {
        let mut by_glyph: HashMap<u32, Vec<(&GlyphCacheKey, &str)>> = HashMap::new();

        for key in self.static_entries.keys() {
            by_glyph
                .entry(key.glyph_id)
                .or_default()
                .push((key, "stat"));
        }
        for entries in self.variable_entries.values() {
            for key in entries.keys() {
                by_glyph
                    .entry(key.glyph_id)
                    .or_default()
                    .push((key, "var "));
            }
        }

        log::debug!(
            "=== Glyph Keys Grouped by ID ({} unique) ===",
            by_glyph.len()
        );

        let mut ids: Vec<_> = by_glyph.keys().copied().collect();
        ids.sort();

        for glyph_id in ids {
            let keys = &by_glyph[&glyph_id];
            let suffix = if keys.len() == 1 { "entry" } else { "entries" };
            log::debug!("glyph_id {:4} ({} {}):", glyph_id, keys.len(), suffix);
            for (k, source) in keys {
                log::debug!(
                    "    [{}] subpx: {}, size: {:.2}, hinted: {}, font_id: {:016x}, font_index: {}",
                    source,
                    k.subpixel_x,
                    f32::from_bits(k.size_bits),
                    k.hinted,
                    k.font_id,
                    k.font_index,
                );
            }
        }
    }
}

impl Default for GlyphAtlas {
    fn default() -> Self {
        Self::new()
    }
}

impl Debug for GlyphAtlas {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GlyphAtlas")
            .field("entry_count", &self.entry_count)
            .field("static_entries", &self.static_entries.len())
            .field("variable_fonts", &self.variable_entries.len())
            .field("serial", &self.serial)
            .finish_non_exhaustive()
    }
}

/// Internal cache entry storing the atlas slot. The time it was last used is in
/// `GlyphAtlas::entry_serials`.
struct GlyphCacheEntry {
    /// Atlas slot information for blitting.
    atlas_slot: AtlasSlot,
}

/// The decoded image of a bitmap glyph drawn as a pixmap.
struct DecodedBitmap {
    pixmap: Arc<Pixmap>,
    /// What it is charged against [`MAX_DECODED_BITMAP_BYTES`].
    charge: usize,
    /// The serial of the last run that drew it.
    last_used: u64,
}

/// Key for variable font caches (owned version).
type VarKey = SmallVec<[skrifa::instance::NormalizedCoord; 4]>;

/// Lookup key for variable font caches (borrowed version).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
struct VarLookupKey<'a>(&'a [skrifa::instance::NormalizedCoord]);

impl hashbrown::Equivalent<VarKey> for VarLookupKey<'_> {
    fn equivalent(&self, other: &VarKey) -> bool {
        self.0 == other.as_slice()
    }
}

impl From<VarLookupKey<'_>> for VarKey {
    fn from(key: VarLookupKey<'_>) -> Self {
        Self::from_slice(key.0)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AtlasConfig, GlyphAtlas, ImageCache, MAX_DECODED_BITMAP_BYTES, MIN_DECODED_BITMAP_CHARGE,
        PendingClearRect,
    };
    use crate::atlas::key::{GlyphCacheKey, pack_color};
    use crate::atlas::region::RasterMetrics;
    use crate::color::palette::css::BLACK;
    use crate::{BitmapGlyphKey, FontEmbolden, Pixmap};
    use alloc::sync::Arc;
    use alloc::vec::Vec;
    use vello_common::paint::ImageId;

    fn key(glyph_id: u32) -> GlyphCacheKey {
        GlyphCacheKey::new(
            1,
            0,
            glyph_id,
            16.0,
            false,
            0.0,
            BLACK,
            pack_color(BLACK),
            FontEmbolden::default(),
            &[],
        )
    }

    /// Insert an 8×8 glyph and return its image id.
    fn insert(atlas: &mut GlyphAtlas, image_cache: &mut ImageCache, glyph_id: u32) -> ImageId {
        let metrics = RasterMetrics {
            width: 8,
            height: 8,
            bearing_x: 0,
            bearing_y: 0,
        };
        atlas
            .insert_entry(image_cache, key(glyph_id), metrics)
            .unwrap()
            .image_id
    }

    #[test]
    fn glyphs_marked_as_used_stay_cached() {
        let mut image_cache = ImageCache::new_with_config(AtlasConfig::default());
        let mut atlas = GlyphAtlas::new();
        let marked = insert(&mut atlas, &mut image_cache, 1);
        let unmarked = insert(&mut atlas, &mut image_cache, 2);

        for _ in 0..4 * atlas.config().max_entry_age {
            assert!(atlas.mark_used(marked));
            atlas.maintain(&mut image_cache);
        }

        assert!(atlas.get(&key(1)).is_some());
        assert!(atlas.get(&key(2)).is_none());
        assert!(image_cache.get(unmarked).is_none());
        assert_eq!(atlas.drain_pending_clear_rects().count(), 1);
    }

    #[test]
    fn only_cached_glyphs_can_be_marked_as_used() {
        let mut image_cache = ImageCache::new_with_config(AtlasConfig::default());
        let mut atlas = GlyphAtlas::new();
        let evicted = insert(&mut atlas, &mut image_cache, 1);
        for _ in 0..4 * atlas.config().max_entry_age {
            atlas.maintain(&mut image_cache);
        }
        // Another image takes the evicted glyph's slot.
        assert_eq!(image_cache.allocate(8, 8, 0).unwrap(), evicted);

        assert!(!atlas.mark_used(evicted));
        assert!(!atlas.mark_used(ImageId::new(evicted.as_u32() + 1)));
    }

    #[test]
    fn evict_unused_returns_only_the_regions_it_evicts() {
        let mut image_cache = ImageCache::new_with_config(AtlasConfig::default());
        let mut atlas = GlyphAtlas::new();
        let aged = insert(&mut atlas, &mut image_cache, 1);
        let unused = insert(&mut atlas, &mut image_cache, 2);
        let region = |image_cache: &ImageCache, image_id| {
            let slot = image_cache.get(image_id).unwrap();
            (slot.atlas_id.as_u32(), slot.offset, slot.width, slot.height)
        };
        let pending =
            |rect: PendingClearRect| (rect.page_index, [rect.x, rect.y], rect.width, rect.height);
        let (aged_region, unused_region) =
            (region(&image_cache, aged), region(&image_cache, unused));
        // Age the first glyph out, leaving its region queued, and use the second in the previous
        // frame.
        for _ in 0..4 * atlas.config().max_entry_age {
            assert!(atlas.mark_used(unused));
            atlas.maintain(&mut image_cache);
        }
        assert!(!atlas.mark_used(aged));

        let evicted = atlas
            .evict_unused(&mut image_cache, 0)
            .map(pending)
            .collect::<Vec<_>>();

        assert_eq!(evicted, [unused_region]);
        assert!(!atlas.mark_used(unused));
        let queued = atlas
            .drain_pending_clear_rects()
            .map(pending)
            .collect::<Vec<_>>();
        assert_eq!(queued, [aged_region]);
    }

    fn bitmap_key(glyph_id: u32) -> BitmapGlyphKey {
        BitmapGlyphKey {
            font_id: 1,
            font_index: 0,
            glyph_id,
            ppem: 109,
        }
    }

    #[test]
    fn decoded_bitmaps_are_not_evicted_to_make_room() {
        let mut image_cache = ImageCache::new_with_config(AtlasConfig::default());
        let mut atlas = GlyphAtlas::new();
        let glyph = insert(&mut atlas, &mut image_cache, 1);
        let pixmap = Arc::new(Pixmap::new(8, 8));
        atlas.keep_decoded_bitmap(bitmap_key(1), &pixmap);
        let charged = atlas.decoded_bitmap_bytes;

        // A frame later, making room evicts the glyph, which this frame didn't use, but not the
        // image, which is as old.
        atlas.maintain(&mut image_cache);
        let evicted = atlas.evict_unused(&mut image_cache, 0).count();

        assert_eq!(evicted, 1);
        assert!(!atlas.mark_used(glyph));
        assert_eq!(atlas.decoded_bitmap_bytes, charged);
        let kept = atlas.decoded_bitmap(&bitmap_key(1)).unwrap();
        assert!(Arc::ptr_eq(&kept, &pixmap));
    }

    #[test]
    fn decoded_bitmaps_age_from_the_last_run_that_drew_them() {
        let mut image_cache = ImageCache::new_with_config(AtlasConfig::default());
        let mut atlas = GlyphAtlas::new();
        let pixmap = Arc::new(Pixmap::new(8, 8));
        atlas.keep_decoded_bitmap(bitmap_key(1), &pixmap);
        atlas.keep_decoded_bitmap(bitmap_key(2), &pixmap);

        for _ in 0..4 * atlas.config().max_entry_age {
            assert!(atlas.decoded_bitmap(&bitmap_key(1)).is_some());
            atlas.maintain(&mut image_cache);
        }

        assert!(atlas.decoded_bitmap(&bitmap_key(1)).is_some());
        assert!(atlas.decoded_bitmap(&bitmap_key(2)).is_none());
        assert_eq!(atlas.decoded_bitmap_bytes, MIN_DECODED_BITMAP_CHARGE);
        assert_eq!(atlas.drain_pending_clear_rects().count(), 0);
    }

    #[test]
    fn decoded_bitmaps_are_kept_within_their_budget_until_older_ones_age_out() {
        let mut image_cache = ImageCache::new_with_config(AtlasConfig::default());
        let mut atlas = GlyphAtlas::new();
        // An eighth of the budget each.
        let side: u16 = 512;
        assert_eq!(MAX_DECODED_BITMAP_BYTES, 8 * usize::from(side).pow(2) * 4);
        let pixmap = Arc::new(Pixmap::new(side, side));

        for glyph_id in 0..9 {
            atlas.keep_decoded_bitmap(bitmap_key(glyph_id), &pixmap);
        }
        assert!((0..8).all(|glyph_id| atlas.decoded_bitmap(&bitmap_key(glyph_id)).is_some()));
        assert!(atlas.decoded_bitmap(&bitmap_key(8)).is_none());

        for _ in 0..4 * atlas.config().max_entry_age {
            atlas.maintain(&mut image_cache);
        }
        assert_eq!(atlas.decoded_bitmap_bytes, 0);
        atlas.keep_decoded_bitmap(bitmap_key(8), &pixmap);
        assert!(atlas.decoded_bitmap(&bitmap_key(8)).is_some());
        atlas.clear();
        assert_eq!(atlas.decoded_bitmap_bytes, 0);
        assert!(atlas.decoded_bitmap(&bitmap_key(8)).is_none());
    }

    #[test]
    fn decoded_bitmaps_are_charged_the_capacity_of_their_buffer() {
        let mut atlas = GlyphAtlas::new();
        // A correctly sized image in a buffer with room for 1024×1024 pixels, half the budget.
        let mut pixmap = Pixmap::new(1024, 1024);
        pixmap.resize(136, 128);
        assert_eq!(pixmap.capacity(), 1024 * 1024);
        let pixmap = Arc::new(pixmap);

        for glyph_id in 0..3 {
            atlas.keep_decoded_bitmap(bitmap_key(glyph_id), &pixmap);
        }

        assert_eq!(atlas.decoded_bitmap_bytes, MAX_DECODED_BITMAP_BYTES);
        assert!(atlas.decoded_bitmap(&bitmap_key(1)).is_some());
        assert!(atlas.decoded_bitmap(&bitmap_key(2)).is_none());
    }

    #[test]
    fn decoded_bitmap_larger_than_the_budget_is_not_kept() {
        let mut atlas = GlyphAtlas::new();
        let pixmap = Arc::new(Pixmap::new(2048, 1025));

        atlas.keep_decoded_bitmap(bitmap_key(1), &pixmap);

        assert!(atlas.decoded_bitmap(&bitmap_key(1)).is_none());
        assert_eq!(atlas.decoded_bitmap_bytes, 0);
    }

    #[test]
    fn decoded_bitmaps_are_charged_at_least_a_minimum_and_empty_ones_are_not_kept() {
        let mut atlas = GlyphAtlas::new();
        let empty = Arc::new(Pixmap::new(0, 4));
        let tiny = Arc::new(Pixmap::new(1, 1));
        let most = MAX_DECODED_BITMAP_BYTES / MIN_DECODED_BITMAP_CHARGE;
        assert_eq!(most, 2048);

        atlas.keep_decoded_bitmap(bitmap_key(0), &empty);
        for glyph_id in 1..=most + 1 {
            atlas.keep_decoded_bitmap(bitmap_key(u32::try_from(glyph_id).unwrap()), &tiny);
        }

        assert!(atlas.decoded_bitmap(&bitmap_key(0)).is_none());
        assert_eq!(atlas.decoded_bitmaps.len(), most);
        assert_eq!(atlas.decoded_bitmap_bytes, MAX_DECODED_BITMAP_BYTES);
    }
}
