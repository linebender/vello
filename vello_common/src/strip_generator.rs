// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Abstraction for generating strips from paths.

use crate::clip::{ClipRef, ClipShape, PathDataRef, intersect};
use crate::fearless_simd::Level;
use crate::flatten::{FlattenCtx, Line};
use crate::geometry::RectU16;
use crate::kurbo::{Affine, PathEl, Rect, Stroke};
use crate::peniko::Fill;
use crate::strip::Strip;
use crate::tile::Tiles;
use crate::{flatten, rect, strip};
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::ops::Range;
use peniko::kurbo::StrokeCtx;

/// A storage for storing strip-related data.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct StripStorage {
    /// The strips in the storage.
    pub strips: Vec<Strip>,
    /// The alphas in the storage.
    pub alphas: Vec<u8>,
    generation_mode: GenerationMode,
}

/// The generation mode of the strip storage.
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub enum GenerationMode {
    #[default]
    /// Clear strips before generating the new ones.
    Replace,
    /// Don't clear strips, append to the existing buffer.
    Append,
    /// Truncate strips to the given index before generating new ones,
    /// preserving strips in `[0..n]`.
    ReplaceAfter(usize),
}

impl StripStorage {
    /// Create a new strip storage with the given generation mode.
    pub fn new(generation_mode: GenerationMode) -> Self {
        Self {
            strips: Vec::new(),
            alphas: Vec::new(),
            generation_mode,
        }
    }

    /// Reset the storage.
    pub fn clear(&mut self) {
        self.strips.clear();
        self.alphas.clear();
    }

    /// Get the current generation mode.
    pub fn generation_mode(&self) -> GenerationMode {
        self.generation_mode
    }

    /// Set the generation mode of the storage.
    pub fn set_generation_mode(&mut self, mode: GenerationMode) {
        self.generation_mode = mode;
    }

    /// Whether the strip storage is empty.
    pub fn is_empty(&self) -> bool {
        self.strips.is_empty() && self.alphas.is_empty()
    }

    /// Extend the current strip storage with the data from another storage.
    pub fn extend(&mut self, other: &Self) {
        self.strips.extend(&other.strips);
        self.alphas.extend(&other.alphas);
    }
}

/// A curve applied to the coverage of a filled path before it is clipped.
///
/// Set it on a fill with [`FillDraw::with_coverage_transfer`], and on the filled outline glyphs of
/// a run with glifo's `GlyphRunBuilder::coverage_transfer`.
///
/// Coverage `a` becomes `a + a(1 - a)(weight + sharpness · (2a - 1))`, clamped to `[0, 1]`, so
/// empty and fully covered pixels keep their coverage. A positive sharpness steepens edges around
/// `a = 0.5` (`1.0` gives a smoothstep) and a negative one softens them. A positive weight thickens
/// the shape and a negative one thins it. The curve acts on coverage in device pixels, so its
/// effect does not scale with the transform.
///
/// Sharpness is clamped to `[-1, 2]` and weight to `[-1.5, 1.5]`, which keeps the curve monotonic.
/// Both are stored in steps of 1/256, and `NaN` is treated as `0`.
///
/// [`FillDraw::with_coverage_transfer`]: crate::draw::FillDraw::with_coverage_transfer
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CoverageTransfer {
    sharpness: i16,
    weight: i16,
}

impl CoverageTransfer {
    /// The transfer that leaves coverage unchanged.
    pub const IDENTITY: Self = Self {
        sharpness: 0,
        weight: 0,
    };

    /// Create a coverage transfer from its sharpness and weight.
    pub const fn new(sharpness: f32, weight: f32) -> Self {
        Self {
            sharpness: to_fixed(sharpness, -1.0, 2.0),
            weight: to_fixed(weight, -1.5, 1.5),
        }
    }

    fn apply(self, alphas: &mut [u8]) {
        let sharpness = f32::from(self.sharpness) / 256.0;
        let weight = f32::from(self.weight) / 256.0;
        for alpha in alphas {
            let coverage = f32::from(*alpha);
            // `255 · a(1 - a)` for the normalized coverage `a`, exactly zero at 0 and 255.
            let edge = coverage * (255.0 - coverage) * (1.0 / 255.0);
            let shift = weight + sharpness * (2.0 * coverage - 255.0) * (1.0 / 255.0);
            *alpha = ((coverage + edge * shift).clamp(0.0, 255.0) + 0.5) as u8;
        }
    }
}

/// Every coverage value mapped through the last transfer a strip generator applied, so that
/// applying it is a table lookup.
///
/// The table is allocated on the first transfer, so a generator that never applies one allocates
/// and initializes nothing, and stays small to move.
#[derive(Debug, Default)]
struct CoverageTable {
    mapped: Option<Box<(CoverageTransfer, [u8; 256])>>,
}

impl CoverageTable {
    /// Map `alphas` through `transfer`, which is not the identity.
    // Out of line, so that the fill path around its call stays small.
    #[inline(never)]
    fn map(&mut self, transfer: CoverageTransfer, alphas: &mut [u8]) {
        if alphas.is_empty() {
            // A culled path leaves the table as it is.
            return;
        }
        let (_, values) = &mut **match &mut self.mapped {
            Some(mapped) if mapped.0 == transfer => mapped,
            mapped => {
                let mut values = core::array::from_fn(|i| i as u8);
                transfer.apply(&mut values);
                match mapped {
                    // A new transfer reuses the allocation of the previous one.
                    Some(previous) => {
                        **previous = (transfer, values);
                        previous
                    }
                    None => mapped.insert(Box::new((transfer, values))),
                }
            }
        };
        for alpha in alphas {
            *alpha = values[usize::from(*alpha)];
        }
    }
}

const fn to_fixed(value: f32, min: f32, max: f32) -> i16 {
    let scaled = value.clamp(min, max) as f64 * 256.0;
    // The cast rounds toward zero and maps `NaN` to zero.
    (if scaled < 0.0 {
        scaled - 0.5
    } else {
        scaled + 0.5
    }) as i16
}

/// An object for easily generating strips for a filled/stroked path.
#[derive(Debug)]
pub struct StripGenerator {
    pub(crate) level: Level,
    line_buf: Vec<Line>,
    flatten_ctx: FlattenCtx,
    stroke_ctx: StrokeCtx,
    temp_storage: StripStorage,
    tiles: Tiles,
    coverage_table: CoverageTable,
    width: u16,
    height: u16,
}

impl StripGenerator {
    /// Create a new strip generator.
    pub fn new(width: u16, height: u16, level: Level) -> Self {
        Self {
            level,
            line_buf: Vec::new(),
            tiles: Tiles::new(level, width, height),
            flatten_ctx: FlattenCtx::default(),
            stroke_ctx: StrokeCtx::default(),
            temp_storage: StripStorage::default(),
            coverage_table: CoverageTable::default(),
            width,
            height,
        }
    }

    /// Get this strip generator's viewport width.
    #[inline(always)]
    pub fn width(&self) -> u16 {
        self.width
    }

    /// Get this strip generator's viewport height.
    #[inline(always)]
    pub fn height(&self) -> u16 {
        self.height
    }

    /// Generate the strips for a filled path, mapping its coverage through `coverage_transfer`
    /// before it is clipped.
    pub fn generate_filled_path(
        &mut self,
        path: impl IntoIterator<Item = PathEl>,
        fill_rule: Fill,
        transform: Affine,
        aliasing_threshold: Option<u8>,
        coverage_transfer: CoverageTransfer,
        strip_storage: &mut StripStorage,
        clip_path: Option<PathDataRef<'_>>,
    ) {
        let cull_bbox = clip_path
            .map(|clip_path| clip_path.bbox)
            .unwrap_or(RectU16::new(0, 0, self.width, self.height));
        flatten::fill(
            self.level,
            path,
            transform,
            &mut self.line_buf,
            &mut self.flatten_ctx,
            cull_bbox,
        );

        self.generate_with_clip(
            aliasing_threshold,
            coverage_transfer,
            strip_storage,
            fill_rule,
            clip_path,
        );
    }

    /// Generate the strips for a stroked path.
    pub fn generate_stroked_path(
        &mut self,
        path: impl IntoIterator<Item = PathEl>,
        stroke: &Stroke,
        transform: Affine,
        aliasing_threshold: Option<u8>,
        strip_storage: &mut StripStorage,
        clip_path: Option<PathDataRef<'_>>,
    ) {
        let cull_bbox = clip_path
            .map(|clip_path| clip_path.bbox)
            .unwrap_or(RectU16::new(0, 0, self.width, self.height));
        flatten::stroke(
            self.level,
            path,
            stroke,
            transform,
            &mut self.line_buf,
            &mut self.flatten_ctx,
            &mut self.stroke_ctx,
            cull_bbox,
        );
        self.generate_with_clip(
            aliasing_threshold,
            CoverageTransfer::IDENTITY,
            strip_storage,
            Fill::NonZero,
            clip_path,
        );
    }

    fn generate_with_clip(
        &mut self,
        aliasing_threshold: Option<u8>,
        coverage_transfer: CoverageTransfer,
        strip_storage: &mut StripStorage,
        fill_rule: Fill,
        clip_path: Option<PathDataRef<'_>>,
    ) {
        self.tiles
            .make_tiles_analytic_aa(self.level, &self.line_buf, self.width, self.height);

        self.tiles.sort_tiles();

        let level = self.level;
        let tiles = &self.tiles;
        let line_buf = &self.line_buf;
        let render = |strips: &mut Vec<Strip>, alphas: &mut Vec<u8>| {
            strip::render(
                level,
                tiles,
                strips,
                alphas,
                fill_rule,
                aliasing_threshold,
                line_buf,
            );
        };
        // A fill without a transfer only pays for this check.
        if coverage_transfer == CoverageTransfer::IDENTITY {
            render_with_clip(
                level,
                &mut self.temp_storage,
                strip_storage,
                clip_path,
                render,
            );
        } else {
            let coverage_table = &mut self.coverage_table;
            render_with_clip(
                level,
                &mut self.temp_storage,
                strip_storage,
                clip_path,
                |strips, alphas| {
                    let alphas_start = alphas.len();
                    render(strips, alphas);
                    coverage_table.map(coverage_transfer, &mut alphas[alphas_start..]);
                },
            );
        }
    }

    /// Generate the clip of a layer: its clip path, or the whole viewport if it has none,
    /// intersected with `active_clip`. Returns `None` if there is neither.
    pub fn generate_layer_clip(
        &mut self,
        clip_path: Option<(impl IntoIterator<Item = PathEl>, Fill, Affine, Option<u8>)>,
        active_clip: Option<ClipRef<'_>>,
        strip_storage: &mut StripStorage,
    ) -> Option<Range<usize>> {
        let strip_start = strip_storage.strips.len();
        match (clip_path, active_clip) {
            (Some((path, fill_rule, transform, aliasing_threshold)), _) => self
                .generate_filled_path(
                    path,
                    fill_rule,
                    transform,
                    aliasing_threshold,
                    CoverageTransfer::IDENTITY,
                    strip_storage,
                    active_clip.map(|clip| clip.path),
                ),
            (None, Some(active_clip)) => {
                let viewport = Rect::new(0.0, 0.0, f64::from(self.width), f64::from(self.height));
                self.generate_filled_rect_fast(&viewport, strip_storage, Some(active_clip));
            }
            (None, None) => return None,
        }
        Some(strip_start..strip_storage.strips.len())
    }

    /// Generate strips directly for a pixel-aligned rectangle.
    ///
    /// This bypasses the full path processing pipeline (flatten -> tiles -> strips)
    /// by directly creating strip coverage data for the rectangle.
    pub fn generate_filled_rect_fast(
        &mut self,
        rect: &Rect,
        strip_storage: &mut StripStorage,
        clip_path: Option<ClipRef<'_>>,
    ) -> ClipShape {
        let viewport = Rect::new(0.0, 0.0, self.width as f64, self.height as f64);
        let rect = rect.abs();
        let (clamped, complex_clip, shape) = match clip_path {
            None => {
                let clamped = rect.intersect(viewport);
                (clamped, None, ClipShape::AxisAlignedRect(clamped))
            }
            Some(ClipRef {
                shape: ClipShape::AxisAlignedRect(clip_rect),
                ..
            }) => {
                let clamped = rect.intersect(clip_rect);
                (clamped, None, ClipShape::AxisAlignedRect(clamped))
            }
            Some(ClipRef {
                path,
                shape: ClipShape::Path,
            }) => {
                // Clip bbox is always guaranteed to be within viewport bounds, so no need to
                // intersect again.
                let bbox = path.bbox;
                let clip_bbox = Rect::new(
                    f64::from(bbox.x0),
                    f64::from(bbox.y0),
                    f64::from(bbox.x1),
                    f64::from(bbox.y1),
                );
                (rect.intersect(clip_bbox), Some(path), ClipShape::Path)
            }
        };

        let level = self.level;
        render_with_clip(
            level,
            &mut self.temp_storage,
            strip_storage,
            complex_clip,
            |strips, alphas| {
                rect::render(level, clamped, strips, alphas);
            },
        );

        shape
    }

    /// Reset the strip generator for a viewport size, resizing only when needed.
    pub fn reset(&mut self, width: u16, height: u16) {
        self.width = width;
        self.height = height;
        self.line_buf.clear();
        self.tiles.reset(width, height);
        self.temp_storage.clear();
    }
}

/// Render strips via `render_fn` with optional clip intersection.
///
/// When `clip_path` is `Some`, strips are rendered into `temp_storage` first, then
/// intersected with the clip mask into `strip_storage`. Otherwise strips are rendered
/// directly into `strip_storage`.
fn render_with_clip(
    level: Level,
    temp_storage: &mut StripStorage,
    strip_storage: &mut StripStorage,
    clip_path: Option<PathDataRef<'_>>,
    render_fn: impl FnOnce(&mut Vec<Strip>, &mut Vec<u8>),
) {
    match strip_storage.generation_mode {
        GenerationMode::Replace => strip_storage.strips.clear(),
        GenerationMode::Append => {}
        GenerationMode::ReplaceAfter(n) => strip_storage.strips.truncate(n),
    }

    if let Some(clip_path) = clip_path {
        temp_storage.clear();

        render_fn(&mut temp_storage.strips, &mut temp_storage.alphas);

        let path_data = PathDataRef {
            strips: &temp_storage.strips,
            alphas: &temp_storage.alphas,
            bbox: RectU16::new(0, 0, u16::MAX, u16::MAX),
        };
        intersect(level, clip_path, path_data, strip_storage);
    } else {
        render_fn(&mut strip_storage.strips, &mut strip_storage.alphas);
    }
}

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::vec::Vec;

    use crate::clip::{PathDataRef, intersect};
    use crate::fearless_simd::Level;
    use crate::geometry::RectU16;
    use crate::kurbo::{Affine, Circle, PathEl, Rect, Shape, Stroke};
    use crate::peniko::Fill;
    use crate::strip_generator::{CoverageTransfer, GenerationMode, StripGenerator, StripStorage};

    #[test]
    fn reset() {
        let mut generator = StripGenerator::new(100, 100, Level::baseline());
        let mut storage = StripStorage::default();
        let rect = Rect::new(0.0, 0.0, 100.0, 100.0);

        generator.generate_filled_path(
            rect.to_path(0.1),
            Fill::NonZero,
            Affine::IDENTITY,
            None,
            CoverageTransfer::IDENTITY,
            &mut storage,
            None,
        );

        assert!(!generator.line_buf.is_empty());
        assert!(!storage.is_empty());

        generator.reset(100, 100);
        storage.clear();

        assert!(generator.line_buf.is_empty());
        assert!(storage.is_empty());
    }

    /// Assert that `generate_filled_rect_fast` produces the same strips as the
    /// path-based pipeline for the given rectangle.
    fn assert_rect_fast_eq_path(rect: Rect, test_name: &str) {
        let mut generator = StripGenerator::new(100, 100, Level::baseline());
        let mut storage_path = StripStorage::default();
        let mut storage_rect = StripStorage::default();

        generator.generate_filled_path(
            rect.to_path(0.1),
            Fill::NonZero,
            Affine::IDENTITY,
            None,
            CoverageTransfer::IDENTITY,
            &mut storage_path,
            None,
        );
        generator.reset(100, 100);

        generator.generate_filled_rect_fast(&rect, &mut storage_rect, None);

        assert_eq!(
            storage_path.strips, storage_rect.strips,
            "{test_name}: strips mismatch",
        );
        assert_eq!(
            storage_path.alphas, storage_rect.alphas,
            "{test_name}: alphas mismatch",
        );
    }

    #[test]
    fn rect_small_single_tile() {
        assert_rect_fast_eq_path(Rect::new(1.0, 1.0, 3.0, 3.0), "small_single_tile");
    }

    #[test]
    fn rect_spanning_multiple_tiles_horizontally() {
        assert_rect_fast_eq_path(Rect::new(2.0, 1.0, 14.0, 3.0), "spanning_horizontal");
    }

    #[test]
    fn rect_spanning_multiple_tiles_vertically() {
        assert_rect_fast_eq_path(Rect::new(1.0, 2.0, 3.0, 14.0), "spanning_vertical");
    }

    #[test]
    fn rect_spanning_multiple_tiles_both_directions() {
        assert_rect_fast_eq_path(Rect::new(2.0, 2.0, 18.0, 18.0), "spanning_both");
    }

    #[test]
    fn rect_tile_aligned() {
        assert_rect_fast_eq_path(Rect::new(0.0, 0.0, 8.0, 8.0), "tile_aligned");
    }

    #[test]
    fn rect_one_pixel_wide() {
        assert_rect_fast_eq_path(Rect::new(5.0, 2.0, 6.0, 12.0), "one_pixel_wide");
    }

    #[test]
    fn rect_one_pixel_tall() {
        assert_rect_fast_eq_path(Rect::new(2.0, 5.0, 12.0, 6.0), "one_pixel_tall");
    }

    #[test]
    fn rect_fractional_within_single_tile() {
        let cases: &[(f64, f64, f64, f64)] = &[
            (0.25, 0.75, 2.5, 3.5),
            (1.2, 1.3, 1.8, 1.7),
            (0.1, 0.1, 3.9, 3.9),
            (2.5, 2.5, 2.6, 2.6),
            (0.01, 0.99, 3.99, 3.01),
        ];
        for (i, &(x0, y0, x1, y1)) in cases.iter().enumerate() {
            assert_rect_fast_eq_path(Rect::new(x0, y0, x1, y1), &format!("single_tile_{i}"));
        }
    }

    #[test]
    fn rect_fractional_multi_tile() {
        let cases: &[(f64, f64, f64, f64)] = &[
            (1.5, 2.3, 10.7, 8.9),
            (0.5, 0.5, 8.5, 8.5),
            (2.3, 5.1, 15.7, 5.9),
            (5.1, 2.3, 5.9, 15.7),
            (0.25, 0.25, 12.75, 12.75),
            (1.0 / 3.0, 2.0 / 3.0, 10.33, 8.67),
            (1.99, 2.01, 9.01, 7.99),
            (3.9, 3.9, 8.1, 8.1),
            (3.2, 6.3, 14.8, 6.7),
            (6.3, 3.2, 6.7, 14.8),
            (0.1, 0.9, 49.9, 49.1),
            (4.0, 2.7, 12.0, 9.3),
            (2.7, 4.0, 9.3, 12.0),
            (1.5, 1.2, 10.5, 2.8),
            (1.5, 2.5, 14.5, 18.5),
            (0.7, 0.3, 30.2, 25.8),
            (7.9, 7.9, 8.1, 8.1),
            (3.5, 0.5, 4.5, 0.9),
            (0.01, 0.01, 99.99, 99.99),
            (10.0, 10.0, 10.1, 10.1),
        ];
        for (i, &(x0, y0, x1, y1)) in cases.iter().enumerate() {
            assert_rect_fast_eq_path(Rect::new(x0, y0, x1, y1), &format!("multi_tile_{i}"));
        }
    }

    #[test]
    fn rect_fractional_exhaustive() {
        for xi in 0..100_u32 {
            for yi in 0..100_u32 {
                let dx = xi as f64 * 0.01;
                let dy = yi as f64 * 0.01;
                let rect = Rect::new(dx, dy, 50.0 + dx, 50.0 + dy);
                assert_rect_fast_eq_path(rect, &format!("exhaustive_{dx}_{dy}"));
            }
        }
    }

    #[test]
    fn rect_inverted_both_axes() {
        assert_rect_fast_eq_path(Rect::new(18.0, 18.0, 2.0, 2.0), "inverted_both_axes");
    }

    /// The documented curve, evaluated in `f64` for parameters given in steps of 1/256.
    ///
    /// The `f32` evaluation is within one level of this for every transfer, and equal to it for
    /// the transfers tested here.
    fn reference_transfer(sharpness: i16, weight: i16, coverage: u8) -> u8 {
        let s = f64::from(sharpness) / 256.0;
        let w = f64::from(weight) / 256.0;
        let a = f64::from(coverage) / 255.0;
        let t = a + a * (1.0 - a) * (w + s * (2.0 * a - 1.0));
        ((t * 255.0).clamp(0.0, 255.0) + 0.5) as u8
    }

    fn transferred(transfer: CoverageTransfer, alphas: &[u8]) -> Vec<u8> {
        let mut alphas = alphas.to_vec();
        transfer.apply(&mut alphas);
        alphas
    }

    #[test]
    fn coverage_transfer_matches_curve() {
        let all: Vec<u8> = (0..=u8::MAX).collect();
        assert_eq!(transferred(CoverageTransfer::IDENTITY, &all), all);

        // The last four are the corners of the parameter range.
        for (sharpness, weight) in [
            (256, 0),
            (154, 0),
            (-115, -198),
            (-96, 199),
            (0, 128),
            (0, -128),
            (512, 384),
            (-256, -384),
            (512, -384),
            (-256, 384),
        ] {
            let transfer =
                CoverageTransfer::new(f32::from(sharpness) / 256.0, f32::from(weight) / 256.0);
            let expected: Vec<u8> = all
                .iter()
                .map(|&a| reference_transfer(sharpness, weight, a))
                .collect();
            assert_eq!(
                transferred(transfer, &all),
                expected,
                "sharpness {sharpness}/256, weight {weight}/256"
            );
        }
    }

    #[test]
    fn coverage_transfer_parameters() {
        const HALF: CoverageTransfer = CoverageTransfer::new(0.5, 0.25);
        assert_eq!(HALF, CoverageTransfer::new(0.5001, 0.2499));
        assert_ne!(HALF, CoverageTransfer::new(0.5 + 1.0 / 256.0, 0.25));
        assert_eq!(
            CoverageTransfer::new(5.0, -7.0),
            CoverageTransfer::new(2.0, -1.5)
        );
        assert_eq!(
            CoverageTransfer::new(-5.0, 7.0),
            CoverageTransfer::new(-1.0, 1.5)
        );
        assert_eq!(
            CoverageTransfer::new(f32::INFINITY, f32::NEG_INFINITY),
            CoverageTransfer::new(2.0, -1.5)
        );
        assert_eq!(
            CoverageTransfer::new(f32::NAN, f32::NAN),
            CoverageTransfer::IDENTITY
        );
        assert_eq!(CoverageTransfer::new(-0.0, 0.0), CoverageTransfer::IDENTITY);
        // Rounds to the nearest step, ties away from zero.
        assert_eq!(
            CoverageTransfer::new(0.0, f32::from_bits(0x3aff_ffff)),
            CoverageTransfer::IDENTITY
        );
        assert_ne!(
            CoverageTransfer::new(0.0, 1.0 / 512.0),
            CoverageTransfer::IDENTITY
        );
    }

    fn transfer_test_path() -> impl Iterator<Item = PathEl> {
        Circle::new((20.3, 18.7), 13.4).path_elements(0.1)
    }

    #[test]
    fn coverage_transfer_maps_only_new_alphas() {
        let a = CoverageTransfer::new(0.8, 0.2);
        let b = CoverageTransfer::new(-0.4, 0.6);
        let transfers = [CoverageTransfer::IDENTITY, a, b, a];
        let mut generator = StripGenerator::new(40, 40, Level::baseline());
        let mut storage = StripStorage::new(GenerationMode::Append);

        for transfer in transfers {
            generator.generate_filled_path(
                transfer_test_path(),
                Fill::NonZero,
                Affine::IDENTITY,
                None,
                transfer,
                &mut storage,
                None,
            );
        }

        let linear = &storage.alphas[..storage.alphas.len() / transfers.len()];
        assert_ne!(transferred(a, linear), transferred(b, linear));
        for (alphas, transfer) in storage.alphas.chunks(linear.len()).zip(transfers) {
            assert_eq!(alphas, transferred(transfer, linear));
        }

        // A stroke after a transferred fill keeps its own coverage.
        let stroke = |generator: &mut StripGenerator| {
            let mut storage = StripStorage::default();
            generator.generate_stroked_path(
                transfer_test_path(),
                &Stroke::new(1.5),
                Affine::IDENTITY,
                None,
                &mut storage,
                None,
            );
            storage
        };
        assert_eq!(
            stroke(&mut generator),
            stroke(&mut StripGenerator::new(40, 40, Level::baseline()))
        );
    }

    #[test]
    fn coverage_transfer_applies_before_clipping() {
        let level = Level::baseline();
        let transfer = CoverageTransfer::new(0.8, 0.2);
        let mut generator = StripGenerator::new(40, 40, level);

        let mut clip = StripStorage::default();
        generator.generate_filled_path(
            Circle::new((26.6, 22.2), 11.3).path_elements(0.1),
            Fill::NonZero,
            Affine::IDENTITY,
            None,
            CoverageTransfer::IDENTITY,
            &mut clip,
            None,
        );
        let clip = PathDataRef {
            strips: &clip.strips,
            alphas: &clip.alphas,
            bbox: RectU16::new(0, 0, 40, 40),
        };
        let generate = |generator: &mut StripGenerator, transfer, clip| {
            let mut storage = StripStorage::default();
            generator.generate_filled_path(
                transfer_test_path(),
                Fill::NonZero,
                Affine::IDENTITY,
                None,
                transfer,
                &mut storage,
                clip,
            );
            storage
        };
        let clip_storage = |path: &StripStorage| {
            let path = PathDataRef {
                strips: &path.strips,
                alphas: &path.alphas,
                bbox: RectU16::new(0, 0, u16::MAX, u16::MAX),
            };
            let mut clipped = StripStorage::default();
            intersect(level, clip, path, &mut clipped);
            clipped
        };

        let clipped = generate(&mut generator, transfer, Some(clip));
        let expected = clip_storage(&generate(&mut generator, transfer, None));
        assert_eq!(clipped, expected);
        assert_ne!(
            clipped,
            generate(&mut generator, CoverageTransfer::IDENTITY, Some(clip))
        );

        let mut transferred_after_clipping =
            clip_storage(&generate(&mut generator, CoverageTransfer::IDENTITY, None));
        transfer.apply(&mut transferred_after_clipping.alphas);
        assert_ne!(clipped.alphas, transferred_after_clipping.alphas);
    }
}
