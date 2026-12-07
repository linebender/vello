// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Managing clipping state.

use crate::geometry::{PaddingU16, RectU16};
#[cfg(not(feature = "std"))]
use crate::kurbo::common::FloatFuncs as _;
use crate::kurbo::{Affine, BezPath, PathEl, Rect};
use crate::strip::Strip;
use crate::strip_generator::{GenerationMode, StripGenerator, StripStorage};
use crate::tile::Tile;
use crate::util::{Clear, Pool, narrow, normalized_mul_u8, strip_bbox};
use alloc::vec;
use alloc::vec::Vec;
use fearless_simd::{Level, dispatch, prelude::*, u8x16};
use peniko::Fill;

#[derive(Debug)]
struct ClipData {
    alpha_start: u32,
    strip_start: u32,
    /// The known geometric shape of this clip.
    shape: ClipShape,
    /// A coarse bounding box of the clip path in pixel coordinates.
    ///
    /// These bounds have already been intersected with the viewport.
    bbox: RectU16,
    /// Set when the clip is exactly this rectangle and no strips were generated for it.
    lazy_rect: Option<Rect>,
}

impl ClipData {
    fn to_clip_ref<'a>(&self, storage: &'a StripStorage) -> ClipRef<'a> {
        // A lazy rectangular clip has no strips of its own in the storage.
        let (strips, alphas) = if self.lazy_rect.is_some() {
            (&[][..], &[][..])
        } else {
            (
                storage
                    .strips
                    .get(self.strip_start as usize..)
                    .unwrap_or(&[]),
                storage
                    .alphas
                    .get(self.alpha_start as usize..)
                    .unwrap_or(&[]),
            )
        };
        ClipRef {
            path: PathDataRef {
                strips,
                alphas,
                bbox: self.bbox,
                lazy_rect: self.lazy_rect,
            },
            shape: self.shape,
        }
    }
}

/// A context for managing clip stacks.
#[derive(Debug)]
pub struct ClipContext {
    storage: StripStorage,
    temp_storage: StripStorage,
    clip_stack: Vec<ClipData>,
    /// Whether rectangular clips defer their strips until something is drawn.
    lazy_rects: bool,
}

impl Default for ClipContext {
    fn default() -> Self {
        Self::new()
    }
}

impl ClipContext {
    /// Create a new clip context.
    #[inline]
    pub fn new() -> Self {
        let mut main_storage = StripStorage::default();
        main_storage.set_generation_mode(GenerationMode::Append);
        Self {
            storage: main_storage,
            temp_storage: StripStorage::default(),
            clip_stack: vec![],
            lazy_rects: false,
        }
    }

    /// Create a clip context whose rectangular clips on the viewport or on another
    /// rectangular clip don't generate strips when they are pushed, only for the tile rows
    /// of each path drawn through them.
    ///
    /// The [`PathDataRef`] of such a clip has empty `strips` and `alphas` and the rectangle
    /// in `lazy_rect`. [`intersect`] and [`StripGenerator`] handle it; code that reads the
    /// strips itself has to use [`ClipContext::new`].
    #[inline]
    pub fn new_lazy() -> Self {
        Self {
            lazy_rects: true,
            ..Self::new()
        }
    }

    /// Reset the clip context.
    #[inline]
    pub fn reset(&mut self) {
        self.clip_stack.clear();
        self.storage.clear();
        self.temp_storage.clear();
    }

    /// Get the data of the current clip path.
    #[inline]
    pub fn get(&self) -> Option<ClipRef<'_>> {
        self.clip_stack.last().map(|c| c.to_clip_ref(&self.storage))
    }

    /// Push a new clip path to the stack.
    #[inline]
    pub fn push_clip_path(
        &mut self,
        clip_path: impl IntoIterator<Item = PathEl>,
        strip_generator: &mut StripGenerator,
        fill_rule: Fill,
        transform: Affine,
        aliasing_threshold: Option<u8>,
    ) {
        self.push_generated_clip(strip_generator, |generator, storage, existing_clip| {
            generator.generate_filled_path(
                clip_path,
                fill_rule,
                transform,
                aliasing_threshold,
                storage,
                existing_clip.map(|clip| clip.path),
            );
            ClipShape::Path
        });
    }

    /// Push a rectangular clip path.
    #[inline]
    pub fn push_clip_rect(&mut self, rect: &Rect, strip_generator: &mut StripGenerator) {
        if self.lazy_rects {
            // A rectangle inside the viewport or inside another rectangle is again a
            // rectangle, so its strips are only generated for the rows of the paths that
            // are drawn through it (see `render_with_clip`).
            let parent = match self.clip_stack.last() {
                None => Some(Rect::new(
                    0.0,
                    0.0,
                    f64::from(strip_generator.width()),
                    f64::from(strip_generator.height()),
                )),
                Some(ClipData {
                    shape: ClipShape::AxisAlignedRect(parent),
                    ..
                }) => Some(*parent),
                Some(_) => None,
            };
            if let Some(parent) = parent {
                let clamped = rect.abs().intersect(parent);
                self.clip_stack.push(ClipData {
                    alpha_start: self.storage.alphas.len() as u32,
                    strip_start: self.storage.strips.len() as u32,
                    shape: ClipShape::AxisAlignedRect(clamped),
                    bbox: tile_bbox(clamped),
                    lazy_rect: Some(clamped),
                });
                return;
            }
        }
        self.push_generated_clip(strip_generator, |generator, storage, existing_clip| {
            generator.generate_filled_rect_fast(rect, storage, existing_clip)
        });
    }

    fn push_generated_clip(
        &mut self,
        strip_generator: &mut StripGenerator,
        generate: impl FnOnce(&mut StripGenerator, &mut StripStorage, Option<ClipRef<'_>>) -> ClipShape,
    ) {
        self.temp_storage.clear();

        let alpha_start = self.storage.alphas.len() as u32;
        let strip_start = self.storage.strips.len() as u32;

        let existing_clip = self.clip_stack.last().map(|c| c.to_clip_ref(&self.storage));

        let shape = generate(strip_generator, &mut self.temp_storage, existing_clip);

        let bbox = strip_bbox(&self.temp_storage.strips).unwrap_or(RectU16::ZERO);
        self.storage.extend(&self.temp_storage);
        self.clip_stack.push(ClipData {
            alpha_start,
            strip_start,
            shape,
            bbox,
            lazy_rect: None,
        });
    }

    /// Pop the most recent clip path.
    #[inline]
    pub fn pop_clip(&mut self) {
        let data = self.clip_stack.pop().expect("clip stack underflowed");
        self.storage.strips.truncate(data.strip_start as usize);
        self.storage.alphas.truncate(data.alpha_start as usize);
    }
}

/// The tile-aligned bounding box of the strips of `rect`, as `strip_bbox` gives it for
/// strips generated for `rect`. `rect` lies within the viewport, so the box does too.
fn tile_bbox(rect: Rect) -> RectU16 {
    if rect.is_zero_area() {
        return RectU16::ZERO;
    }
    let down = |v: f64, tile: u16| (v.max(0.0) / f64::from(tile)).floor() * f64::from(tile);
    let up = |v: f64, tile: u16| (v.max(0.0) / f64::from(tile)).ceil() * f64::from(tile);
    let clamp = |v: f64| v.min(f64::from(u16::MAX)) as u16;
    RectU16::new(
        clamp(down(rect.x0, Tile::WIDTH)),
        clamp(down(rect.y0, Tile::HEIGHT)),
        clamp(up(rect.x1, Tile::WIDTH)),
        clamp(up(rect.y1, Tile::HEIGHT)),
    )
}

/// A frame containing clipping-relevant state for the root layer or a filter layer.
#[derive(Debug)]
struct ClipFrame {
    /// The clip context of the parent.
    parent_context: ClipContext,
    /// The accumulated source shift of the current layer.
    source_shift: Affine,
}

/// Checks that non-isolated clips and layers are pushed and popped in nested order.
///
/// A clip pushed outside a layer must not be popped inside it, and a layer must not be popped
/// while clips pushed inside it are still active. Violations panic.
#[derive(Debug, Default)]
pub struct ClipNesting {
    num_clips: usize,
    layer_clip_counts: Vec<usize>,
}

impl ClipNesting {
    /// Record a pushed clip.
    pub fn push_clip(&mut self) {
        self.num_clips += 1;
    }

    /// Record a popped clip.
    pub fn pop_clip(&mut self) {
        assert!(
            self.num_clips > self.layer_clip_counts.last().copied().unwrap_or(0),
            "a clip pushed outside the current layer must not be popped inside it"
        );

        self.num_clips -= 1;
    }

    /// Record a pushed layer.
    pub fn push_layer(&mut self) {
        self.layer_clip_counts.push(self.num_clips);
    }

    /// Record a popped layer.
    pub fn pop_layer(&mut self) {
        let num_clips = self.layer_clip_counts.pop().expect("layer stack underflow");

        assert_eq!(
            num_clips, self.num_clips,
            "clips pushed inside a layer must be popped before the layer"
        );
    }

    /// Whether any layers are active.
    pub fn has_layers(&self) -> bool {
        !self.layer_clip_counts.is_empty()
    }

    /// Reset to a state without any clips or layers.
    pub fn reset(&mut self) {
        self.num_clips = 0;
        self.layer_clip_counts.clear();
    }
}

// This struct implements an additional piece of logic to make non-isolated clips work properly
// with filter layers. As the user pushes new filter layers into the render context, we eagerly
// apply a shift to all subsequently rendered contents to ensure that everything necessary for
// correct filter rendering is guaranteed to be visible. Therefore, every time a new filter layer is
// pushed, the active clip is replaced by its padded bounding box in the filter's shifted
// coordinates (see `ClipState::push_root_viewport`), and clips pushed inside the filter layer are
// generated in those coordinates.
/// State for managing clip paths across multiple viewports.
#[derive(Debug)]
pub struct ClipState {
    /// The currently active clip context.
    context: ClipContext,
    /// A pool of reusable clip contexts.
    context_pool: Pool<ClipContext>,
    /// Stack of pushed clip frames.
    frames: Vec<ClipFrame>,
}

impl Clear for ClipContext {
    fn clear(&mut self) {
        self.reset();
    }
}

impl Default for ClipState {
    fn default() -> Self {
        Self::new()
    }
}

impl ClipState {
    /// Create a new clip state.
    pub fn new() -> Self {
        Self {
            context: ClipContext::new_lazy(),
            context_pool: Pool::default(),
            frames: Vec::new(),
        }
    }

    /// Return the current clip path and its known shape.
    pub fn get(&self) -> Option<ClipRef<'_>> {
        self.context.get()
    }

    /// Push a new root viewport for a filter layer.
    ///
    /// Clips pushed before this call are replaced by their bounding box, shifted into the filter's
    /// coordinates and expanded by `source_padding`, so the filter sees the content it needs near
    /// the clip edges. The exact clip is applied when the filter layer is composited back into its
    /// parent.
    pub fn push_root_viewport(
        &mut self,
        source_padding: PaddingU16,
        strip_generator: &mut StripGenerator,
    ) {
        let shift = (
            f64::from(source_padding.left),
            f64::from(source_padding.top),
        );
        let input_bounds = self.context.get().map(|clip| {
            let bounds = match clip.shape {
                ClipShape::AxisAlignedRect(rect) => {
                    // The filter layer applies the exact clip, so round outward to whole pixels to
                    // avoid anti-aliasing the edge twice.
                    let rect = rect.expand();
                    RectU16::new(
                        rect.x0 as u16,
                        rect.y0 as u16,
                        rect.x1 as u16,
                        rect.y1 as u16,
                    )
                }
                ClipShape::Path => clip.path.bbox,
            };

            if bounds.is_empty() {
                return RectU16::ZERO;
            }

            bounds
                .shift((
                    i32::from(source_padding.left),
                    i32::from(source_padding.top),
                ))
                .expand(source_padding)
        });
        // The pool makes new contexts with `Default`, which is eager.
        let mut context = self.context_pool.take();
        context.lazy_rects = true;
        let parent_context = core::mem::replace(&mut self.context, context);
        let source_shift = Affine::translate(shift) * self.active_shift();
        self.frames.push(ClipFrame {
            parent_context,
            source_shift,
        });
        if let Some(input_bounds) = input_bounds {
            self.context
                .push_clip_rect(&input_bounds.as_rect(), strip_generator);
        }
    }

    /// Pop the last root viewport.
    pub fn pop_root_viewport(&mut self) {
        let frame = self.frames.pop().expect("filter clip stack underflow");
        let filter_context = core::mem::replace(&mut self.context, frame.parent_context);
        self.context_pool.submit(filter_context);
    }

    /// Push a clip path.
    pub fn push_clip_path(
        &mut self,
        path: &BezPath,
        strip_generator: &mut StripGenerator,
        fill_rule: Fill,
        transform: Affine,
        aliasing_threshold: Option<u8>,
    ) {
        self.context.push_clip_path(
            path.iter(),
            strip_generator,
            fill_rule,
            self.active_shift() * transform,
            aliasing_threshold,
        );
    }

    /// Push a rectangular clip path.
    pub fn push_clip_rect(&mut self, rect: &Rect, strip_generator: &mut StripGenerator) {
        // Active shift is only ever a translation (as opposed to a skew), so we can
        // safely transform the bbox directly.
        let transformed_rect = self.active_shift().transform_rect_bbox(*rect);

        self.context
            .push_clip_rect(&transformed_rect, strip_generator);
    }

    /// Pop the active clip path.
    pub fn pop_clip(&mut self) {
        self.context.pop_clip();
    }

    /// Reset the clip state.
    pub fn reset(&mut self) {
        self.context.reset();
        for frame in self.frames.drain(..) {
            self.context_pool.submit(frame.parent_context);
        }
    }

    fn active_shift(&self) -> Affine {
        self.frames
            .last()
            .map_or(Affine::IDENTITY, |frame| frame.source_shift)
    }
}

/// Borrowed data of a stripped path.
#[derive(Clone, Copy, Debug)]
pub struct PathDataRef<'a> {
    /// The strips.
    pub strips: &'a [Strip],
    /// The alpha buffer.
    pub alphas: &'a [u8],
    /// A tile-aligned coarse bounding box of the clip path in pixel coordinates.
    ///
    /// These bounds have already been intersected with the viewport.
    pub bbox: RectU16,
    /// Set when this is a clip that is exactly this rectangle and whose strips have not
    /// been generated; `strips` and `alphas` are then empty.
    pub lazy_rect: Option<Rect>,
}

/// The known geometric shape of an active clip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClipShape {
    /// An arbitrary path.
    Path,
    /// An axis-aligned rectangle.
    AxisAlignedRect(Rect),
}

/// Borrowed data and shape metadata for an active clip path.
#[derive(Clone, Copy, Debug)]
pub struct ClipRef<'a> {
    /// Sparse-strip representation of the active clip.
    pub path: PathDataRef<'a>,
    /// The known geometric shape of this clip.
    pub shape: ClipShape,
}

/// Compute the sparse strips representation of a path that results
/// from intersecting the two input paths. This can be used to implement
/// clip paths.
///
/// Either path can be a lazy rectangular clip (see [`ClipContext::new_lazy`]); the strips it
/// needs are generated here.
pub fn intersect(
    level: Level,
    path_1: PathDataRef<'_>,
    path_2: PathDataRef<'_>,
    target: &mut StripStorage,
) {
    if let Some(rect) = path_1.lazy_rect {
        let mut rows = StripStorage::default();
        lazy_rect_strips(level, rect, &path_2, &mut rows);
        let path_1 = PathDataRef {
            strips: &rows.strips,
            alphas: &rows.alphas,
            bbox: path_1.bbox,
            lazy_rect: None,
        };
        return intersect(level, path_1, path_2, target);
    }
    if let Some(rect) = path_2.lazy_rect {
        let mut rows = StripStorage::default();
        lazy_rect_strips(level, rect, &path_1, &mut rows);
        let path_2 = PathDataRef {
            strips: &rows.strips,
            alphas: &rows.alphas,
            bbox: path_2.bbox,
            lazy_rect: None,
        };
        return intersect(level, path_1, path_2, target);
    }
    dispatch!(level, simd => intersect_impl(simd, path_1, path_2, target));
}

/// Generates into `storage` the strips of the lazy rectangular clip `rect` for the tile rows
/// that `path` covers. Every tile row of a rectangle's strips is independent of the others,
/// so these rows are the same as in the strips of the whole rectangle, and the rows left out
/// can't intersect `path`. If `path` is a lazy clip too, all of `rect`'s rows are generated.
pub(crate) fn lazy_rect_strips(
    level: Level,
    rect: Rect,
    path: &PathDataRef<'_>,
    storage: &mut StripStorage,
) {
    storage.clear();
    let rows = if path.lazy_rect.is_some() {
        rect
    } else {
        let (Some(first), Some(last)) = (path.strips.first(), path.strips.last()) else {
            return;
        };
        let top = f64::from(first.strip_y()) * f64::from(Tile::HEIGHT);
        let bottom = (f64::from(last.strip_y()) + 1.0) * f64::from(Tile::HEIGHT);
        Rect::new(rect.x0, rect.y0.max(top), rect.x1, rect.y1.min(bottom))
    };
    if rows.x1 > rows.x0 && rows.y1 > rows.y0 {
        crate::rect::render(level, rows, &mut storage.strips, &mut storage.alphas);
    }
}

/// The implementation of the clipping algorithm using sparse strips. Conceptually, it is relatively
/// simple: We iterate over each strip and fill region of the two paths in lock step and determine
/// all overlaps between the two. For each overlap, we proceed depending on what kind of region
/// we have in the first path and the second one.
/// - In case we have two fill regions, the overlap region will also be filled.
/// - In case we have one strip and one fill region, the overlap region will copy the alpha mask of the strip region.
/// - Finally, if we have two strip regions, we combine the alpha masks of both.
/// - All regions that are not filled in either path are simply ignored.
///
/// This is all that this method does. It just looks more complicated as the logic for iterating
/// in lock step is a bit tricky.
#[inline(always)]
fn intersect_impl<S: Simd>(
    simd: S,
    path_1: PathDataRef<'_>,
    path_2: PathDataRef<'_>,
    target: &mut StripStorage,
) {
    // In case either path is empty, the clip path should be empty.
    if path_1.strips.is_empty() || path_2.strips.is_empty() {
        return;
    }

    // Ignore any y values that are outside the bounding box of either of the two paths, as
    // those are guaranteed to have neither fill nor strip regions.
    let path_1_start_y = path_1.strips[0].strip_y();
    let path_2_start_y = path_2.strips[0].strip_y();
    let mut cur_y = path_1_start_y.max(path_2_start_y);
    let end_y = path_1.strips[path_1.strips.len() - 1]
        .strip_y()
        .min(path_2.strips[path_2.strips.len() - 1].strip_y());

    let mut path_1_idx = 0;
    let mut path_2_idx = 0;

    // Use binary search to determine the first index of whichever
    // path has a smaller y to avoid a large linear scan in the
    // first iteration of the loop below in case the discrepancy
    // is large.
    if path_1_start_y < cur_y {
        path_1_idx = first_strip_at_or_after(path_1.strips, cur_y);
    } else if path_2_start_y < cur_y {
        path_2_idx = first_strip_at_or_after(path_2.strips, cur_y);
    }

    let mut strip_state = None;

    // Iterate over each strip row and handle them.
    while cur_y <= end_y {
        // For each row, we create two iterators that alternatingly yield the strips and fill
        // regions in that row, until the last strip has been reached.
        let mut p1_iter = RowIterator::new(path_1, &mut path_1_idx, cur_y);
        let mut p2_iter = RowIterator::new(path_2, &mut path_2_idx, cur_y);

        let mut p1_region = p1_iter.next();
        let mut p2_region = p2_iter.next();

        // If at least one region is none, it means that we reached the end of the row
        // for that path, meaning that we exceeded the bounding box of that path and no
        // additional strips should be generated for that row, even if the other path might
        // still have more strips left. They will all be clipped away. So only consider it
        // if both paths have a region left.
        while let (Some(region_1), Some(region_2)) = (p1_region, p2_region) {
            match region_1.overlap_relationship(&region_2) {
                // This means there is no overlap between the regions, so we need to advance
                // the iterator of the region that is further behind.
                OverlapRelationship::Advance(advance) => {
                    match advance {
                        Advance::Left => p1_region = p1_iter.next(),
                        Advance::Right => p2_region = p2_iter.next(),
                    };

                    continue;
                }
                // We have an overlap!
                OverlapRelationship::Overlap(overlap) => {
                    match (region_1, region_2) {
                        // Both regions are a fill. Flush the current strip and start a new
                        // one at the end of the overlap region setting `fill_gap` to true,
                        // so that the whole area before that will be filled with a sparse
                        // fill.
                        (Region::Fill(_), Region::Fill(_)) => {
                            flush_strip(&mut strip_state, &mut target.strips, cur_y);
                            start_strip(&mut strip_state, &target.alphas, overlap.end, true);
                        }
                        // One fill one strip, so we simply use the alpha mask from the strip region.
                        (Region::Strip(s), Region::Fill(_))
                        | (Region::Fill(_), Region::Strip(s)) => {
                            // If possible, don't create a new strip but just extend the current one.
                            if should_create_new_strip(&strip_state, &target.alphas, overlap.start)
                            {
                                flush_strip(&mut strip_state, &mut target.strips, cur_y);
                                start_strip(&mut strip_state, &target.alphas, overlap.start, false);
                            }

                            let s_alphas = &s.alphas[(overlap.start - s.start) as usize * 4..]
                                [..overlap.width() as usize * 4];
                            target.alphas.extend_from_slice(s_alphas);
                        }
                        // Two strips, we need to multiply the opacity masks from both paths.
                        (Region::Strip(s_region_1), Region::Strip(s_region_2)) => {
                            // Once again, only create a new strip if we can't extend the current one.
                            if should_create_new_strip(&strip_state, &target.alphas, overlap.start)
                            {
                                flush_strip(&mut strip_state, &mut target.strips, cur_y);
                                start_strip(&mut strip_state, &target.alphas, overlap.start, false);
                            }

                            let num_blocks = overlap.width() / Tile::HEIGHT;

                            // Get the right alpha values for the specific position.
                            let s1_alphas = s_region_1.alphas
                                [(overlap.start - s_region_1.start) as usize * 4..]
                                .as_chunks::<16>()
                                .0
                                .iter()
                                .take(num_blocks as usize);
                            let s2_alphas = s_region_2.alphas
                                [(overlap.start - s_region_2.start) as usize * 4..]
                                .as_chunks::<16>()
                                .0
                                .iter()
                                .take(num_blocks as usize);

                            for (s1_alpha, s2_alpha) in s1_alphas.zip(s2_alphas) {
                                let s1 = u8x16::from_slice(simd, s1_alpha);
                                let s2 = u8x16::from_slice(simd, s2_alpha);

                                // Combine them.
                                let res = narrow(normalized_mul_u8(s1, s2));
                                target.alphas.extend(res.as_slice());
                            }
                        }
                    }

                    // Advance the iterator of the path whose region's end is further behind.
                    match overlap.advance {
                        Advance::Left => p1_region = p1_iter.next(),
                        Advance::Right => p2_region = p2_iter.next(),
                    };
                }
            }
        }

        // Flush the strip before advancing to the next strip row.
        flush_strip(&mut strip_state, &mut target.strips, cur_y);
        cur_y += 1;
    }

    // Push the sentinel strip if the intersection is not empty.
    if !target.strips.is_empty() {
        target.strips.push(Strip::sentinel(
            end_y * Tile::HEIGHT,
            target.alphas.len() as u32,
        ));
    }
}

#[inline(always)]
fn first_strip_at_or_after(strips: &[Strip], strip_y: u16) -> usize {
    // Strips are guaranteed to be sorted in ascending y (and ascending x),
    // hence why we can do this.
    strips.partition_point(|strip| strip.strip_y() < strip_y)
}

/// An overlap between two regions.
struct Overlap {
    /// The start x coordinate.
    start: u16,
    /// The end x coordinate.
    end: u16,
    /// Whether the left or right region iterator should be advanced next.
    advance: Advance,
}

impl Overlap {
    fn width(&self) -> u16 {
        self.end - self.start
    }
}

enum Advance {
    Left,
    Right,
}

/// The relationship between two regions.
enum OverlapRelationship {
    /// There is no overlap between the regions, advance the region iterator on the given side.
    Advance(Advance),
    /// There is an overlap between the regions.
    Overlap(Overlap),
}

#[derive(Debug, Clone, Copy)]
struct FillRegion {
    start: u16,
    width: u16,
}

#[derive(Debug, Clone, Copy)]
struct StripRegion<'a> {
    start: u16,
    width: u16,
    alphas: &'a [u8],
}

#[derive(Debug, Clone, Copy)]
enum Region<'a> {
    Fill(FillRegion),
    Strip(StripRegion<'a>),
}

impl Region<'_> {
    #[inline(always)]
    fn start(&self) -> u16 {
        match self {
            Region::Fill(fill) => fill.start,
            Region::Strip(strip) => strip.start,
        }
    }

    #[inline(always)]
    fn width(&self) -> u16 {
        match self {
            Region::Fill(fill) => fill.width,
            Region::Strip(strip) => strip.width,
        }
    }

    #[inline(always)]
    fn end(&self) -> u16 {
        self.start() + self.width()
    }

    fn overlap_relationship(&self, other: &Region<'_>) -> OverlapRelationship {
        if self.end() <= other.start() {
            OverlapRelationship::Advance(Advance::Left)
        } else if self.start() >= other.end() {
            OverlapRelationship::Advance(Advance::Right)
        } else {
            let start = self.start().max(other.start());
            let end = self.end().min(other.end());

            let shift = if self.end() <= other.end() {
                Advance::Left
            } else {
                Advance::Right
            };

            OverlapRelationship::Overlap(Overlap {
                advance: shift,
                start,
                end,
            })
        }
    }
}

/// An iterator of strip and fill regions of a single strip row.
struct RowIterator<'a> {
    /// The path in question.
    input: PathDataRef<'a>,
    /// The strip row we want to iterate over.
    strip_y: u16,
    /// The index of the current strip.
    cur_idx: &'a mut usize,
    /// Whether the iterator should yield a strip next or not.
    /// When iterating over a row, we alternate between emitting strips and filled regions (unless
    /// the region between two strips is not filled), so this flag acts as a toggle to store what
    /// should be yielded next.
    on_strip: bool,
}

impl<'a> RowIterator<'a> {
    fn new(input: PathDataRef<'a>, cur_idx: &'a mut usize, strip_y: u16) -> Self {
        // Forward the index until we have found the right strip.
        while input.strips[*cur_idx].strip_y() < strip_y {
            *cur_idx += 1;
        }

        Self {
            input,
            cur_idx,
            strip_y,
            on_strip: true,
        }
    }

    #[inline(always)]
    fn cur_strip(&self) -> &Strip {
        &self.input.strips[*self.cur_idx]
    }

    #[inline(always)]
    fn next_strip(&self) -> &Strip {
        &self.input.strips[*self.cur_idx + 1]
    }

    #[inline(always)]
    fn cur_strip_width(&self) -> u16 {
        let cur = self.cur_strip();
        let next = self.next_strip();
        ((next.alpha_idx() - cur.alpha_idx()) / Tile::HEIGHT as u32) as u16
    }

    #[inline(always)]
    fn cur_strip_alphas(&self) -> &'a [u8] {
        let cur = self.cur_strip();
        let next = self.next_strip();
        &self.input.alphas[cur.alpha_idx() as usize..next.alpha_idx() as usize]
    }

    fn cur_strip_fill_area(&self) -> Option<FillRegion> {
        let next = self.next_strip();

        // Note that if the next strip happens to be on the next line, it will always have
        // zero winding so we don't need to special case this.
        if next.fill_gap() {
            let cur = self.cur_strip();
            let x = cur.x + self.cur_strip_width();
            let width = next.x - x;

            (width > 0).then_some(FillRegion { start: x, width })
        } else {
            None
        }
    }
}

impl<'a> Iterator for RowIterator<'a> {
    type Item = Region<'a>;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            // If we are currently not on a strip, we want to yield a filled region in case there is one.
            if !self.on_strip {
                // Flip boolean flag so we will yield a strip in the next iteration.
                self.on_strip = true;

                // if we have a filled area, yield it and return. Otherwise, do nothing and we will
                // instead yield the next strip below. In any case, we need to advance the current index
                // so that we point to the next strip now.
                if let Some(fill_area) = self.cur_strip_fill_area() {
                    *self.cur_idx += 1;

                    return Some(Region::Fill(fill_area));
                } else {
                    *self.cur_idx += 1;
                }
            }

            // If we reached this point, we will yield a strip this iteration, so toggle the flag
            // so that in the next iteration, we yield a filled region instead.
            self.on_strip = false;

            // If the current strip is sentinel or not within our target row, terminate.
            if self.cur_strip().is_sentinel() || self.cur_strip().strip_y() != self.strip_y {
                return None;
            }

            // Calculate the dimensions of the strip and yield it.
            let x = self.cur_strip().x;
            let width = self.cur_strip_width();

            // Zero-width strips only act as markers for cheaply delimiting the width
            // of filled regions, but are not actually relevant for clipping. This is assuming that
            // zero-width strips can only appear at the end of a row, see the comment in
            // `Strip::emit_culled_background`.
            if width == 0 {
                debug_assert!(
                    self.next_strip().is_sentinel() || self.next_strip().strip_y() != self.strip_y,
                    "zero-width strips must only appear at the end of a row"
                );

                continue;
            }

            let alphas = self.cur_strip_alphas();

            return Some(Region::Strip(StripRegion {
                start: x,
                width,
                alphas,
            }));
        }
    }
}

/// The data of the current strip we are building.
struct StripState {
    x: u16,
    alpha_idx: u32,
    fill_gap: bool,
}

fn flush_strip(strip_state: &mut Option<StripState>, strips: &mut Vec<Strip>, cur_y: u16) {
    if let Some(state) = core::mem::take(strip_state) {
        strips.push(Strip::new(
            state.x,
            cur_y * Tile::HEIGHT,
            state.alpha_idx,
            state.fill_gap,
        ));
    }
}

#[inline(always)]
fn start_strip(strip_data: &mut Option<StripState>, alphas: &[u8], x: u16, fill_gap: bool) {
    *strip_data = Some(StripState {
        x,
        alpha_idx: alphas.len() as u32,
        fill_gap,
    });
}

fn should_create_new_strip(
    strip_state: &Option<StripState>,
    alphas: &[u8],
    overlap_start: u16,
) -> bool {
    // Returns false in case we can append to the currently built strip.
    strip_state.as_ref().is_none_or(|state| {
        let width = ((alphas.len() as u32 - state.alpha_idx) / Tile::HEIGHT as u32) as u16;
        let strip_end = state.x + width;

        strip_end < overlap_start - 1
    })
}

#[cfg(test)]
mod tests {
    use crate::clip::{
        ClipContext, ClipShape, ClipState, PathDataRef, Region, RowIterator,
        first_strip_at_or_after, intersect,
    };
    use crate::geometry::{PaddingU16, RectU16};
    use crate::kurbo::{Affine, BezPath, Rect, Stroke};
    use crate::peniko::Fill;
    use crate::strip::Strip;
    use crate::strip_generator::{GenerationMode, StripGenerator, StripStorage};
    use crate::tile::Tile;
    use fearless_simd::Level;
    use std::vec;

    #[test]
    fn rectangular_clip_metadata_tracks_intersections_and_pops() {
        let mut generator = StripGenerator::new(100, 100, Level::baseline());
        let mut clips = ClipContext::new_lazy();
        let first = Rect::new(10.25, 5.5, 80.75, 90.0);
        let second = Rect::new(20.5, 0.0, 70.25, 60.75);
        let intersection = first.intersect(second);

        clips.push_clip_rect(&first, &mut generator);
        assert_eq!(
            clips.get().unwrap().shape,
            ClipShape::AxisAlignedRect(first)
        );

        clips.push_clip_rect(&second, &mut generator);
        let clip = clips.get().unwrap();
        assert_eq!(clip.shape, ClipShape::AxisAlignedRect(intersection));

        // The strips of a rectangular clip are only generated once a path is drawn through it.
        assert_eq!(clip.path.lazy_rect, Some(intersection));
        assert!(clip.path.strips.is_empty());
        assert!(clip.path.alphas.is_empty());

        let mut triangle = BezPath::new();
        triangle.move_to((0.0, 0.0));
        triangle.line_to((100.0, 0.0));
        triangle.line_to((50.0, 100.0));
        triangle.close_path();
        clips.push_clip_path(
            triangle.iter(),
            &mut generator,
            Fill::NonZero,
            Affine::IDENTITY,
            None,
        );
        assert_eq!(clips.get().unwrap().shape, ClipShape::Path);

        clips.pop_clip();
        assert_eq!(
            clips.get().unwrap().shape,
            ClipShape::AxisAlignedRect(intersection)
        );
        clips.pop_clip();
        assert_eq!(
            clips.get().unwrap().shape,
            ClipShape::AxisAlignedRect(first)
        );
    }

    #[test]
    fn eager_rectangular_clip_stores_its_strips() {
        let mut generator = StripGenerator::new(100, 100, Level::baseline());
        let mut clips = ClipContext::new();
        let first = Rect::new(10.25, 5.5, 80.75, 90.0);
        let second = Rect::new(20.5, 0.0, 70.25, 60.75);
        let intersection = first.intersect(second);

        clips.push_clip_rect(&first, &mut generator);
        clips.push_clip_rect(&second, &mut generator);
        let clip = clips.get().unwrap();
        assert_eq!(clip.shape, ClipShape::AxisAlignedRect(intersection));
        assert_eq!(clip.path.lazy_rect, None);

        let mut expected = StripStorage::default();
        generator.generate_filled_rect_fast(&intersection, &mut expected, None);
        assert_eq!(clip.path.strips, expected.strips);
        assert_eq!(clip.path.alphas, expected.alphas);
    }

    /// Rectangular clips for comparing lazy and eager clip contexts on a 100x100 viewport.
    fn clip_rects() -> [Rect; 10] {
        [
            // Contains the whole viewport.
            Rect::new(-10.0, -10.0, 200.0, 200.0),
            // Fractional edges that cross the paths.
            Rect::new(10.25, 5.5, 80.75, 90.0),
            // Edges on tile boundaries.
            Rect::new(8.0, 12.0, 64.0, 48.0),
            // Thinner than a pixel, and thinner than a tile.
            Rect::new(30.2, 0.0, 30.7, 100.0),
            Rect::new(0.0, 41.0, 100.0, 43.5),
            // Above, below and beside the paths.
            Rect::new(0.0, 0.0, 100.0, 18.0),
            Rect::new(0.0, 85.0, 100.0, 100.0),
            Rect::new(90.0, 0.0, 100.0, 100.0),
            // Empty and inverted.
            Rect::new(40.0, 40.0, 40.0, 60.0),
            Rect::new(70.0, 70.0, 30.0, 30.0),
        ]
    }

    /// A triangle, a sliver and a path entirely outside the viewport (no strips at all).
    fn clip_test_paths() -> [BezPath; 3] {
        let mut triangle = BezPath::new();
        triangle.move_to((22.0, 21.0));
        triangle.line_to((77.5, 30.25));
        triangle.line_to((41.0, 79.0));
        triangle.close_path();
        let mut sliver = BezPath::new();
        sliver.move_to((5.0, 50.0));
        sliver.line_to((95.0, 51.0));
        sliver.line_to((95.0, 52.5));
        sliver.close_path();
        let mut outside = BezPath::new();
        outside.move_to((150.0, 150.0));
        outside.line_to((180.0, 150.0));
        outside.line_to((160.0, 190.0));
        outside.close_path();
        [triangle, sliver, outside]
    }

    fn fill_through(
        generator: &mut StripGenerator,
        path: &BezPath,
        clip: &ClipContext,
        storage: &mut StripStorage,
    ) {
        generator.generate_filled_path(
            path.iter(),
            Fill::NonZero,
            Affine::IDENTITY,
            None,
            storage,
            clip.get().map(|clip| clip.path),
        );
    }

    /// The strips from `from` on, or none of them if they are only sentinel strips: where a
    /// path's rows miss an eager clip, intersecting still appends a lone sentinel, while a lazy
    /// clip appends nothing. Neither draws anything.
    fn drawn(strips: &[Strip], from: usize) -> &[Strip] {
        let from = from.min(strips.len());
        if strips[from..].iter().all(Strip::is_sentinel) {
            &strips[..from]
        } else {
            strips
        }
    }

    /// A lazy and an eager clip context with the same rectangle pushed.
    fn lazy_and_eager(rect: Rect, generator: &mut StripGenerator) -> (ClipContext, ClipContext) {
        let mut lazy = ClipContext::new_lazy();
        let mut eager = ClipContext::new();
        lazy.push_clip_rect(&rect, generator);
        eager.push_clip_rect(&rect, generator);
        assert!(lazy.get().unwrap().path.lazy_rect.is_some());
        assert!(eager.get().unwrap().path.lazy_rect.is_none());
        (lazy, eager)
    }

    #[test]
    fn path_through_lazy_rectangular_clip_matches_eager_clip() {
        for rect in clip_rects() {
            for path in &clip_test_paths() {
                let mut generator = StripGenerator::new(100, 100, Level::baseline());
                let (lazy, eager) = lazy_and_eager(rect, &mut generator);
                // Within the viewport, and around the clamped rectangle.
                let bbox = lazy.get().unwrap().path.bbox;
                let clamped = rect.abs().intersect(Rect::new(0.0, 0.0, 100.0, 100.0));
                assert!(bbox.x1 <= 100 && bbox.y1 <= 100, "{rect:?}: {bbox:?}");
                if !clamped.is_zero_area() {
                    assert!(f64::from(bbox.x0) <= clamped.x0, "{rect:?}: {bbox:?}");
                    assert!(f64::from(bbox.y0) <= clamped.y0, "{rect:?}: {bbox:?}");
                    assert!(f64::from(bbox.x1) >= clamped.x1, "{rect:?}: {bbox:?}");
                    assert!(f64::from(bbox.y1) >= clamped.y1, "{rect:?}: {bbox:?}");
                }

                let mut through_lazy = StripStorage::default();
                fill_through(&mut generator, path, &lazy, &mut through_lazy);
                let mut through_eager = StripStorage::default();
                fill_through(&mut generator, path, &eager, &mut through_eager);
                assert_eq!(
                    drawn(&through_lazy.strips, 0),
                    drawn(&through_eager.strips, 0),
                    "{rect:?}"
                );
                assert_eq!(through_lazy.alphas, through_eager.alphas, "{rect:?}");
            }
        }
    }

    #[test]
    fn stroke_through_lazy_rectangular_clip_matches_eager_clip() {
        let stroke = Stroke::new(3.5);
        for rect in clip_rects() {
            for path in &clip_test_paths() {
                let mut generator = StripGenerator::new(100, 100, Level::baseline());
                let (lazy, eager) = lazy_and_eager(rect, &mut generator);
                let mut through = [StripStorage::default(), StripStorage::default()];
                for (clip, storage) in [&lazy, &eager].into_iter().zip(&mut through) {
                    generator.generate_stroked_path(
                        path.iter(),
                        &stroke,
                        Affine::IDENTITY,
                        None,
                        storage,
                        clip.get().map(|clip| clip.path),
                    );
                }
                assert_eq!(through[0].strips, through[1].strips, "{rect:?}");
                assert_eq!(through[0].alphas, through[1].alphas, "{rect:?}");
            }
        }
    }

    #[test]
    fn path_clip_on_lazy_rectangular_clip_matches_eager_clip() {
        let [triangle, sliver, _] = clip_test_paths();
        for rect in clip_rects() {
            let mut generator = StripGenerator::new(100, 100, Level::baseline());
            let (mut lazy, mut eager) = lazy_and_eager(rect, &mut generator);
            for clips in [&mut lazy, &mut eager] {
                clips.push_clip_path(
                    triangle.iter(),
                    &mut generator,
                    Fill::NonZero,
                    Affine::IDENTITY,
                    None,
                );
            }
            let (lazy_clip, eager_clip) = (lazy.get().unwrap(), eager.get().unwrap());
            assert_eq!(lazy_clip.path.strips, eager_clip.path.strips, "{rect:?}");
            assert_eq!(lazy_clip.path.alphas, eager_clip.path.alphas, "{rect:?}");

            let mut through_lazy = StripStorage::default();
            fill_through(&mut generator, &sliver, &lazy, &mut through_lazy);
            let mut through_eager = StripStorage::default();
            fill_through(&mut generator, &sliver, &eager, &mut through_eager);
            assert_eq!(through_lazy.strips, through_eager.strips, "{rect:?}");
            assert_eq!(through_lazy.alphas, through_eager.alphas, "{rect:?}");
        }
    }

    #[test]
    fn appending_through_lazy_rectangular_clip_matches_eager_clip() {
        let paths = clip_test_paths();
        for rect in clip_rects() {
            for mode in [GenerationMode::Append, GenerationMode::ReplaceAfter(2)] {
                for path in &paths {
                    let mut generator = StripGenerator::new(100, 100, Level::baseline());
                    let (lazy, eager) = lazy_and_eager(rect, &mut generator);
                    let mut through = [StripStorage::default(), StripStorage::default()];
                    let mut before = 0;
                    for (clip, storage) in [&lazy, &eager].into_iter().zip(&mut through) {
                        // Strips already in the storage, from a path drawn without a clip.
                        generator.generate_filled_path(
                            paths[0].iter(),
                            Fill::NonZero,
                            Affine::IDENTITY,
                            None,
                            storage,
                            None,
                        );
                        before = storage.strips.len();
                        storage.set_generation_mode(mode);
                        fill_through(&mut generator, path, clip, storage);
                    }
                    let from = match mode {
                        GenerationMode::ReplaceAfter(n) => n,
                        _ => before,
                    };
                    assert_eq!(
                        drawn(&through[0].strips, from),
                        drawn(&through[1].strips, from),
                        "{rect:?} {mode:?}"
                    );
                    assert_eq!(through[0].alphas, through[1].alphas, "{rect:?} {mode:?}");
                }
            }
        }
    }

    #[test]
    fn intersect_expands_lazy_rectangular_clips() {
        let [triangle, ..] = clip_test_paths();
        for rect in clip_rects() {
            let mut generator = StripGenerator::new(100, 100, Level::baseline());
            let (lazy, eager) = lazy_and_eager(rect, &mut generator);
            let mut path = StripStorage::default();
            fill_through(&mut generator, &triangle, &ClipContext::new(), &mut path);
            let path = PathDataRef {
                strips: &path.strips,
                alphas: &path.alphas,
                bbox: RectU16::new(0, 0, u16::MAX, u16::MAX),
                lazy_rect: None,
            };
            let (lazy, eager) = (lazy.get().unwrap().path, eager.get().unwrap().path);

            let run = |a: PathDataRef<'_>, b: PathDataRef<'_>| {
                let mut out = StripStorage::default();
                intersect(Level::baseline(), a, b, &mut out);
                (out.strips, out.alphas)
            };
            assert_eq!(run(lazy, path), run(eager, path), "{rect:?} lazy first");
            assert_eq!(run(path, lazy), run(path, eager), "{rect:?} lazy second");
            assert_eq!(run(lazy, lazy), run(eager, eager), "{rect:?} both lazy");
        }
    }

    #[test]
    fn clip_state_keeps_lazy_rects_in_a_root_viewport() {
        let [triangle, ..] = clip_test_paths();
        let mut parent_generator = StripGenerator::new(100, 100, Level::baseline());
        let mut filter_generator = StripGenerator::new(120, 120, Level::baseline());
        let rect = Rect::new(10.25, 5.5, 80.75, 90.0);
        let mut clips = ClipState::new();
        clips.push_clip_rect(&rect, &mut parent_generator);
        assert!(clips.get().unwrap().path.lazy_rect.is_some());

        // In the filter layer: the rectangle's whole-pixel box (10, 5, 81, 90), shifted by the
        // left and top padding into the filter's coordinates and padded on every side (see
        // `push_root_viewport`).
        clips.push_root_viewport(PaddingU16::new(3, 7, 2, 4), &mut filter_generator);
        assert!(clips.get().unwrap().path.lazy_rect.is_some());
        let mut eager = ClipContext::new();
        eager.push_clip_rect(&Rect::new(10.0, 5.0, 86.0, 101.0), &mut filter_generator);
        let mut through_state = StripStorage::default();
        filter_generator.generate_filled_path(
            triangle.iter(),
            Fill::NonZero,
            Affine::IDENTITY,
            None,
            &mut through_state,
            clips.get().map(|clip| clip.path),
        );
        let mut through_eager = StripStorage::default();
        fill_through(&mut filter_generator, &triangle, &eager, &mut through_eager);
        assert_eq!(through_state.strips, through_eager.strips);
        assert_eq!(through_state.alphas, through_eager.alphas);

        // Back in the parent viewport: the rectangle as pushed.
        clips.pop_root_viewport();
        let mut eager = ClipContext::new();
        eager.push_clip_rect(&rect, &mut parent_generator);
        let mut through_state = StripStorage::default();
        parent_generator.generate_filled_path(
            triangle.iter(),
            Fill::NonZero,
            Affine::IDENTITY,
            None,
            &mut through_state,
            clips.get().map(|clip| clip.path),
        );
        let mut through_eager = StripStorage::default();
        fill_through(&mut parent_generator, &triangle, &eager, &mut through_eager);
        assert_eq!(through_state.strips, through_eager.strips);
        assert_eq!(through_state.alphas, through_eager.alphas);
    }

    #[test]
    fn rectangular_clip_metadata_rebuilds_for_shifted_viewport() {
        let mut parent_generator = StripGenerator::new(100, 100, Level::baseline());
        let mut filter_generator = StripGenerator::new(120, 120, Level::baseline());
        let mut clips = ClipState::new();
        let rect = Rect::new(10.25, 5.5, 80.75, 90.0);

        clips.push_clip_rect(&rect, &mut parent_generator);
        clips.push_root_viewport(PaddingU16::new(3, 7, 0, 0), &mut filter_generator);
        assert_eq!(
            clips.get().unwrap().shape,
            ClipShape::AxisAlignedRect(Rect::new(10.0, 5.0, 84.0, 97.0))
        );

        clips.pop_root_viewport();
        assert_eq!(clips.get().unwrap().shape, ClipShape::AxisAlignedRect(rect));
    }

    #[test]
    fn clip_path_becomes_expanded_bounds_in_filter_viewport() {
        let mut parent_generator = StripGenerator::new(100, 100, Level::baseline());
        let mut filter_generator = StripGenerator::new(116, 116, Level::baseline());
        let mut clips = ClipState::new();
        let mut triangle = BezPath::new();
        triangle.move_to((20.0, 20.0));
        triangle.line_to((60.0, 20.0));
        triangle.line_to((40.0, 50.0));
        triangle.close_path();

        clips.push_clip_path(
            &triangle,
            &mut parent_generator,
            Fill::NonZero,
            Affine::IDENTITY,
            None,
        );
        assert_eq!(clips.get().unwrap().shape, ClipShape::Path);

        clips.push_root_viewport(PaddingU16::new(4, 8, 4, 8), &mut filter_generator);
        assert_eq!(
            clips.get().unwrap().shape,
            ClipShape::AxisAlignedRect(Rect::new(20.0, 20.0, 72.0, 68.0))
        );

        clips.pop_root_viewport();
        assert_eq!(clips.get().unwrap().shape, ClipShape::Path);
    }

    #[test]
    fn clips_expand_by_every_later_filter_viewport() {
        let mut parent_generator = StripGenerator::new(100, 100, Level::baseline());
        let mut outer_generator = StripGenerator::new(116, 116, Level::baseline());
        let mut inner_generator = StripGenerator::new(132, 132, Level::baseline());
        let mut clips = ClipState::new();
        let padding = PaddingU16::new(4, 8, 4, 8);

        clips.push_clip_rect(&Rect::new(20.0, 20.0, 40.0, 40.0), &mut parent_generator);
        clips.push_root_viewport(padding, &mut outer_generator);
        assert_eq!(
            clips.get().unwrap().shape,
            ClipShape::AxisAlignedRect(Rect::new(20.0, 20.0, 48.0, 56.0))
        );

        clips.push_clip_rect(&Rect::new(10.0, 10.0, 90.0, 90.0), &mut outer_generator);
        assert_eq!(
            clips.get().unwrap().shape,
            ClipShape::AxisAlignedRect(Rect::new(20.0, 20.0, 48.0, 56.0))
        );

        clips.push_root_viewport(padding, &mut inner_generator);
        assert_eq!(
            clips.get().unwrap().shape,
            ClipShape::AxisAlignedRect(Rect::new(20.0, 20.0, 56.0, 72.0))
        );

        clips.pop_root_viewport();
        assert_eq!(
            clips.get().unwrap().shape,
            ClipShape::AxisAlignedRect(Rect::new(20.0, 20.0, 48.0, 56.0))
        );
        clips.pop_clip();
        clips.pop_root_viewport();
        assert_eq!(
            clips.get().unwrap().shape,
            ClipShape::AxisAlignedRect(Rect::new(20.0, 20.0, 40.0, 40.0))
        );
    }

    #[test]
    fn empty_clip_has_empty_bounds_in_filter_viewport() {
        let mut parent_generator = StripGenerator::new(100, 100, Level::baseline());
        let mut filter_generator = StripGenerator::new(116, 116, Level::baseline());
        let mut clips = ClipState::new();

        clips.push_clip_rect(&Rect::new(10.0, 10.0, 30.0, 30.0), &mut parent_generator);
        clips.push_clip_rect(&Rect::new(50.0, 50.0, 70.0, 70.0), &mut parent_generator);
        clips.push_root_viewport(PaddingU16::new(4, 8, 4, 8), &mut filter_generator);
        assert_eq!(
            clips.get().unwrap().shape,
            ClipShape::AxisAlignedRect(Rect::ZERO)
        );
    }

    #[test]
    fn intersect_partly_overlapping_strips() {
        let path_1 = StripBuilder::new().add_strip(0, 0, 32, false).finish();

        let path_2 = StripBuilder::new().add_strip(8, 0, 44, false).finish();

        let expected = StripBuilder::new().add_strip(8, 0, 32, false).finish();

        run_test(expected, path_1, path_2);
    }

    #[test]
    fn intersect_multiple_overlapping_strips() {
        let path_1 = StripBuilder::new()
            .add_strip(0, 1, 4, false)
            .add_strip(12, 1, 20, true)
            .add_strip(28, 1, 32, false)
            .add_strip(44, 1, 52, true)
            .finish();

        let path_2 = StripBuilder::new()
            .add_strip(4, 1, 8, false)
            .add_strip(16, 1, 20, true)
            .add_strip(24, 1, 28, false)
            .add_strip(32, 1, 36, false)
            .add_strip(44, 1, 48, true)
            .finish();

        let expected = StripBuilder::new()
            .add_strip(4, 1, 8, false)
            .add_strip(12, 1, 20, true)
            .add_strip(32, 1, 36, false)
            .add_strip(44, 1, 48, true)
            .finish();

        run_test(expected, path_1, path_2);
    }

    #[test]
    fn multiple_rows() {
        let path_1 = StripBuilder::new()
            .add_strip(0, 0, 4, false)
            .add_strip(16, 0, 20, true)
            .add_strip(4, 1, 8, false)
            .add_strip(12, 1, 24, true)
            .add_strip(4, 2, 8, false)
            .add_strip(16, 2, 32, true)
            .finish();

        let path_2 = StripBuilder::new()
            .add_strip(0, 2, 4, false)
            .add_strip(16, 2, 24, true)
            .add_strip(8, 3, 12, false)
            .add_strip(16, 3, 28, true)
            .finish();

        let expected = StripBuilder::new()
            .add_strip(4, 2, 8, false)
            .add_strip(16, 2, 24, true)
            .finish();

        run_test(expected, path_1, path_2);
    }

    #[test]
    fn alpha_buffer_correct_width() {
        let path_1 = StripBuilder::new()
            .add_strip(0, 0, 4, false)
            .add_strip(0, 1, 12, false)
            .finish();

        let path_2 = StripBuilder::new()
            .add_strip(4, 0, 8, false)
            .add_strip(0, 1, 4, false)
            .add_strip(12, 1, 16, true)
            .finish();

        let expected = StripBuilder::new().add_strip(0, 1, 12, false).finish();

        run_test(expected, path_1, path_2);
    }

    #[test]
    fn first_strip_at_or_after_returns_first_matching_strip_y() {
        let path = StripBuilder::new()
            .add_strip(0, 0, 4, false)
            .add_strip(0, 2, 4, false)
            .add_strip(8, 2, 12, false)
            .add_strip(16, 2, 20, false)
            .add_strip(0, 4, 4, false)
            .add_strip(8, 4, 12, false)
            .add_strip(0, 6, 4, false)
            .finish();

        assert_eq!(first_strip_at_or_after(&path.strips, 0), 0);
        assert_eq!(first_strip_at_or_after(&path.strips, 2), 1);
        assert_eq!(first_strip_at_or_after(&path.strips, 3), 4);
        assert_eq!(first_strip_at_or_after(&path.strips, 4), 4);
        assert_eq!(first_strip_at_or_after(&path.strips, 5), 6);
        assert_eq!(first_strip_at_or_after(&path.strips, 6), 6);
        assert_eq!(first_strip_at_or_after(&path.strips, 7), path.strips.len());
    }

    #[test]
    fn row_iterator_abort_next_line() {
        let path_1 = StripBuilder::new()
            .add_strip(0, 0, 4, false)
            .add_strip(0, 1, 4, false)
            .finish();

        let path_ref = PathDataRef {
            strips: &path_1.strips,
            alphas: &path_1.alphas,
            bbox: RectU16::new(0, 0, u16::MAX, u16::MAX),
            lazy_rect: None,
        };

        let mut idx = 0;
        let mut iter = RowIterator::new(path_ref, &mut idx, 0);

        assert!(iter.next().is_some());
        assert!(iter.next().is_none());
    }

    #[test]
    fn row_iterator_row_end_fill_gap() {
        let path = StripBuilder::new()
            .add_strip(0, 0, Tile::WIDTH, false)
            .finish_with_fill_gap_row_end(16);
        let path_ref = path_ref(&path);

        let mut idx = 0;
        let mut iter = RowIterator::new(path_ref, &mut idx, 0);

        assert_strip_region(iter.next(), 0, Tile::WIDTH);
        assert_fill_region(iter.next(), Tile::WIDTH, 16 - Tile::WIDTH);
        assert!(iter.next().is_none());
    }

    #[test]
    fn intersect_strip_with_row_end_fill_gap() {
        let path_1 = StripBuilder::new()
            .add_strip(0, 0, Tile::WIDTH, false)
            .finish_with_fill_gap_row_end(16);
        let path_2 = StripBuilder::new().add_strip(8, 0, 12, false).finish();
        let expected = StripBuilder::new().add_strip(8, 0, 12, false).finish();

        run_test(expected, path_1, path_2);
    }

    #[test]
    fn intersect_two_row_end_fill_gaps() {
        let path_1 = StripBuilder::new()
            .add_strip(0, 0, 8, false)
            .finish_with_fill_gap_row_end(16);
        let path_2 = StripBuilder::new()
            .add_strip(4, 0, 12, false)
            .finish_with_fill_gap_row_end(20);
        let expected = StripBuilder::new()
            .add_strip(4, 0, 12, false)
            .finish_with_fill_gap_row_end(16);

        run_test(expected, path_1, path_2);
    }

    #[test]
    fn row_iterator_fill_gap_stops_at_row_boundary() {
        let path = StripBuilder::new()
            .add_strip(0, 0, 4, false)
            .add_row_end(0, 16, true)
            .add_strip(0, 1, 4, false)
            .finish();

        let path_ref = path_ref(&path);
        let mut idx = 0;
        let mut iter = RowIterator::new(path_ref, &mut idx, 0);

        assert_strip_region(iter.next(), 0, 4);
        assert_fill_region(iter.next(), 4, 12);
        assert!(iter.next().is_none());

        let mut iter = RowIterator::new(path_ref, &mut idx, 1);

        assert_strip_region(iter.next(), 0, Tile::WIDTH);
        assert!(iter.next().is_none());
    }

    #[test]
    fn row_iterator_adjacent_unmerged_strips_no_fill() {
        let path = StripBuilder::new()
            .add_strip(0, 0, 4, false)
            .add_strip(4, 0, 8, false)
            .finish();
        let path_ref = path_ref(&path);

        let mut idx = 0;
        let mut iter = RowIterator::new(path_ref, &mut idx, 0);

        assert_strip_region(iter.next(), 0, 4);
        assert_strip_region(iter.next(), 4, 4);
        assert!(iter.next().is_none());
    }

    #[test]
    fn row_iterator_adjacent_unmerged_strips_with_fill_gap() {
        let path = StripBuilder::new()
            .add_strip(0, 0, 4, false)
            .add_strip(4, 0, 8, true)
            .finish();
        let path_ref = path_ref(&path);

        let mut idx = 0;
        let mut iter = RowIterator::new(path_ref, &mut idx, 0);

        assert_strip_region(iter.next(), 0, 4);
        assert_strip_region(iter.next(), 4, 4);
        assert!(iter.next().is_none());
    }

    #[test]
    fn intersect_adjacent_unmerged_strips() {
        let path = StripBuilder::new()
            .add_strip(0, 0, 4, false)
            .add_strip(4, 0, 8, true)
            .finish();
        let cover = StripBuilder::new().add_strip(0, 0, 8, false).finish();
        let expected = StripBuilder::new().add_strip(0, 0, 8, false).finish();

        run_test(expected, path, cover);
    }

    fn run_test(expected: StripStorage, path_1: StripStorage, path_2: StripStorage) {
        let mut write_target = StripStorage::default();

        let path_1 = path_ref(&path_1);
        let path_2 = path_ref(&path_2);

        intersect(Level::new(), path_1, path_2, &mut write_target);

        assert_eq!(write_target, expected);
    }

    fn path_ref(path: &StripStorage) -> PathDataRef<'_> {
        PathDataRef {
            strips: &path.strips,
            alphas: &path.alphas,
            bbox: RectU16::new(0, 0, u16::MAX, u16::MAX),
            lazy_rect: None,
        }
    }

    fn assert_strip_region(region: Option<Region<'_>>, start: u16, width: u16) {
        match region {
            Some(Region::Strip(strip)) => {
                assert_eq!(strip.start, start);
                assert_eq!(strip.width, width);
                assert_eq!(strip.alphas.len(), (width * Tile::HEIGHT) as usize);
            }
            other => panic!("expected strip region, got {other:?}"),
        }
    }

    fn assert_fill_region(region: Option<Region<'_>>, start: u16, width: u16) {
        match region {
            Some(Region::Fill(fill)) => {
                assert_eq!(fill.start, start);
                assert_eq!(fill.width, width);
            }
            other => panic!("expected fill region, got {other:?}"),
        }
    }

    struct StripBuilder {
        storage: StripStorage,
    }

    impl StripBuilder {
        fn new() -> Self {
            Self {
                storage: StripStorage::default(),
            }
        }

        fn add_strip(self, x: u16, strip_y: u16, end: u16, fill_gap: bool) -> Self {
            let width = end - x;
            self.add_strip_with(
                x,
                strip_y,
                end,
                fill_gap,
                &vec![0; (width * Tile::HEIGHT) as usize],
            )
        }

        fn add_strip_with(
            mut self,
            x: u16,
            strip_y: u16,
            end: u16,
            fill_gap: bool,
            alphas: &[u8],
        ) -> Self {
            let width = end - x;
            assert_eq!(alphas.len(), (width * Tile::HEIGHT) as usize);
            let idx = self.storage.alphas.len();
            self.storage
                .strips
                .push(Strip::new(x, strip_y * Tile::HEIGHT, idx as u32, fill_gap));
            self.storage.alphas.extend_from_slice(alphas);

            self
        }

        fn finish(mut self) -> StripStorage {
            let last_y = self.storage.strips.last().unwrap().y;
            let idx = self.storage.alphas.len();

            self.storage
                .strips
                .push(Strip::sentinel(last_y, idx as u32));

            self.storage
        }

        fn add_row_end(mut self, strip_y: u16, x: u16, fill_gap: bool) -> Self {
            let idx = self.storage.alphas.len();
            self.storage
                .strips
                .push(Strip::new(x, strip_y * Tile::HEIGHT, idx as u32, fill_gap));

            self
        }

        fn finish_with_fill_gap_row_end(self, x: u16) -> StripStorage {
            let strip_y = self.storage.strips.last().unwrap().strip_y();

            self.add_row_end(strip_y, x, true).finish()
        }
    }
}
