// Copyright 2025 the Vello Authors and the Parley Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Processing and drawing glyphs.

#![allow(
    clippy::cast_possible_truncation,
    reason = "We temporarily ignore these because the casts\
only break in edge cases, and some of them are also only related to conversions from f64 to f32."
)]

use crate::Pixmap;
use crate::atlas::AtlasSlot;
use crate::atlas::GlyphCacheKey;
use crate::atlas::key::{SUBPIXEL_BITMAP, SUBPIXEL_COLR, pack_color};
use crate::atlas::{GlyphAtlas, ImageCache};
use crate::color::PremulRgba8;
use crate::color::palette::css::BLACK;
use crate::colr::{convert_bounding_box, get_colr_info};
use crate::kurbo::Point;
use crate::kurbo::Rect;
use crate::kurbo::Vec2;
use crate::kurbo::{self, Affine, BezPath, Diagonal2, Join, Line, ParamCurve as _, PathSeg, Shape};
use crate::peniko::FontData;
use crate::renderer::{fill_glyph, render_cached_glyph, stroke_glyph};
use crate::util::AffineExt;
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt::{Debug, Formatter};
use core::ops::RangeInclusive;
#[cfg(not(feature = "std"))]
use core_maths::CoreFloat as _;
use hashbrown::hash_map::{Entry, RawEntryMut};
use hashbrown::{Equivalent, HashMap};
use skrifa::bitmap::{BitmapData, BitmapFormat, Origin};
use skrifa::instance::{LocationRef, Size};
use skrifa::outline::{DrawSettings, OutlineGlyphFormat};
use skrifa::outline::{HintingInstance, HintingOptions, OutlinePen};
use skrifa::raw::TableProvider;
use skrifa::{FontRef, OutlineGlyphCollection};
use skrifa::{GlyphId, MetadataProvider};
use smallvec::SmallVec;
use vello_common::draw::FillDraw;
use vello_common::paint::{BrushRef, PaintRef};

/// Positioned glyph.
#[derive(Copy, Clone, Default, Debug, PartialEq)]
pub struct Glyph {
    /// The font-specific identifier for this glyph.
    ///
    /// This ID is specific to the font being used and corresponds to the
    /// glyph index within that font. It is *not* a Unicode code point.
    pub id: u32,
    /// X-offset in run, relative to transform.
    pub x: f32,
    /// Y-offset in run, relative to transform.
    pub y: f32,
}

/// Information about glyphs that rendered as blank in a glyph run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlyphRenderError {
    /// The first glyph that could not be rendered.
    pub first_skipped: SkippedGlyph,
    /// Total number of glyphs that could not be rendered.
    pub skipped_count: usize,
}

impl core::fmt::Display for GlyphRenderError {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} glyph{} could not be rendered (first skipped at index {}: {:?})",
            self.skipped_count,
            if self.skipped_count == 1 { "" } else { "s" },
            self.first_skipped.index,
            self.first_skipped.reason,
        )
    }
}

impl core::error::Error for GlyphRenderError {}

/// The first skipped glyph in a glyph run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkippedGlyph {
    /// Zero-based index in the supplied glyph iterator.
    pub index: usize,
    /// The glyph that could not be rendered.
    pub glyph: Glyph,
    /// Why the glyph could not be rendered.
    pub reason: GlyphSkipReason,
}

/// Why a glyph rendered as blank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GlyphSkipReason {
    /// The glyph has PNG bitmap data, but PNG support is disabled.
    PngSupportDisabled,
    /// The glyph has PNG bitmap data, and the [`BitmapGlyphProvider`] is still preparing its
    /// image ([`BitmapGlyphImage::Pending`]).
    BitmapPending,
    /// The glyph has bitmap data in a format that is not supported.
    UnsupportedBitmapFormat,
    /// The glyph's PNG bitmap data could not be decoded.
    BitmapDecodeFailed,
    /// No renderable color, bitmap, or outline representation was found.
    NoRenderableRepresentation,
}

/// Supplies the decoded images of PNG bitmap glyphs.
///
/// This lets a host draw PNG bitmap glyphs without the `png` feature, for example with a
/// platform image decoder, or reuse images it has already decoded. Glifo asks the provider
/// before decoding a PNG itself, and positions, scales and caches the returned image in the
/// glyph atlas exactly like one it decoded. A glyph is not requested again while the atlas holds
/// it, for runs that draw it from the atlas, or keeps its image, for runs that draw it as a
/// pixmap (see [`GlyphAtlas`]).
///
/// The provider is called while the glyph run is drawn. A host that decodes asynchronously
/// can record the requests it cannot answer yet, return [`BitmapGlyphImage::Pending`], and
/// draw again once the images are ready. Pending glyphs that have an outline are drawn from
/// it without an error, so a host that draws only once, for example for an export, should
/// supply every image instead of returning `Pending`.
///
/// This is implemented for closures with the signature of [`png_image`](Self::png_image).
pub trait BitmapGlyphProvider {
    /// Returns the decoded image for `request`, or why it can't be supplied now.
    fn png_image(&self, request: &BitmapGlyphRequest<'_>) -> BitmapGlyphImage;
}

impl<F> BitmapGlyphProvider for F
where
    F: Fn(&BitmapGlyphRequest<'_>) -> BitmapGlyphImage + ?Sized,
{
    fn png_image(&self, request: &BitmapGlyphRequest<'_>) -> BitmapGlyphImage {
        self(request)
    }
}

/// The answer of a [`BitmapGlyphProvider`] to a [`BitmapGlyphRequest`].
#[derive(Clone, Debug)]
pub enum BitmapGlyphImage {
    /// The decoded image, which must have the pixel size of the PNG image in
    /// [`BitmapGlyphRequest::png_data`].
    Ready(Arc<Pixmap>),
    /// The image is being prepared and can be supplied on a later draw.
    ///
    /// Glifo doesn't decode the PNG itself. Until the image is supplied, the glyph is drawn
    /// from its outline, which is not cached in the glyph atlas, or reported with
    /// [`GlyphSkipReason::BitmapPending`] if it has none.
    Pending,
    /// The provider won't supply the image.
    ///
    /// Glifo handles the glyph as if there were no provider: it decodes the PNG itself with
    /// the `png` feature, and otherwise draws the glyph from its outline or reports it with
    /// [`GlyphSkipReason::PngSupportDisabled`].
    Unavailable,
}

/// A request to a [`BitmapGlyphProvider`] for the image of a PNG bitmap glyph.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct BitmapGlyphRequest<'a> {
    /// Identifies the image.
    pub key: BitmapGlyphKey,
    /// The PNG data stored in the font.
    pub png_data: &'a [u8],
}

/// Identifies the image of a glyph in a bitmap strike of a font.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct BitmapGlyphKey {
    /// The ID of the font data's [`Blob`](crate::peniko::Blob).
    pub font_id: u64,
    /// The index of the font in its font data.
    pub font_index: u32,
    /// The glyph ID.
    pub glyph_id: u32,
    /// The size of the strike, in pixels per em.
    pub ppem: u16,
}

/// A borrowed [`BitmapGlyphProvider`], wrapped so that glyph runs can implement `Debug`.
#[derive(Clone, Copy)]
struct BitmapProviderRef<'a>(&'a dyn BitmapGlyphProvider);

impl Debug for BitmapProviderRef<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        f.write_str("BitmapGlyphProvider")
    }
}

/// Synthetic embolden settings for a glyph run.
#[derive(Clone, Copy, Debug)]
pub struct FontEmbolden {
    /// Synthetic embolden amount per side, in pixels at the run's font size.
    ///
    /// Like the glyph outlines, the amount is scaled by the run transform.
    pub amount: Diagonal2,
    /// Join style used when expanding outlines.
    pub join: Join,
    /// Miter limit used when expanding outlines.
    pub miter_limit: f64,
    /// Tolerance used when expanding outlines, in the same units as `amount`.
    pub tolerance: f64,
}

impl FontEmbolden {
    /// Create synthetic embolden settings with default expansion controls.
    pub fn new(amount: Diagonal2) -> Self {
        Self {
            amount,
            ..Self::default()
        }
    }

    /// Set the join style used when expanding outlines.
    pub fn with_join(mut self, join: Join) -> Self {
        self.join = join;
        self
    }

    /// Set the miter limit used when expanding outlines.
    pub fn with_miter_limit(mut self, miter_limit: f64) -> Self {
        self.miter_limit = miter_limit;
        self
    }

    /// Set the tolerance used when expanding outlines.
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }
}

impl Default for FontEmbolden {
    fn default() -> Self {
        Self {
            amount: Diagonal2::new(0.0, 0.0),
            join: Join::Miter,
            miter_limit: 4.0,
            tolerance: 0.1,
        }
    }
}

/// Pre-packed `BLACK` color as a `u32` for use in `GlyphCacheKey`.
const BLACK_PACKED: u32 = PremulRgba8 {
    r: 0,
    g: 0,
    b: 0,
    a: 255,
}
.to_u32();

/// A type of glyph.
#[derive(Debug)]
pub(crate) enum GlyphType<'a> {
    /// An outline glyph.
    Outline(GlyphOutline),
    /// A bitmap glyph.
    Bitmap(GlyphBitmap),
    /// A COLR glyph.
    Colr(Box<GlyphColr<'a>>),
}

/// Type hint for cached glyph rendering.
///
/// Used when rendering directly from the atlas cache to skip glyph preparation.
#[derive(Debug, Clone, Copy)]
pub(crate) enum CachedGlyphType {
    /// An outline glyph cached in the atlas.
    Outline,
    /// A bitmap glyph cached in the atlas.
    Bitmap,
    /// A COLR glyph cached in the atlas.
    /// The `Rect` parameter contains the fractional area dimensions
    /// to preserve sub-pixel accuracy during rendering.
    Colr(Rect),
}

/// A simplified representation of a glyph, prepared for easy rendering.
#[derive(Debug)]
pub(crate) struct PreparedGlyph<'a> {
    /// The type of glyph.
    pub(crate) glyph_type: GlyphType<'a>,
    /// Per-glyph outline transform: maps the draw-unit glyph outline
    /// (after font-size absorption) to scene coordinates.
    pub(crate) outline_transform: Affine,
    /// The transform of the paint, relative to [`PreparedGlyph::outline_transform`] *
    /// [`GlyphScaleProperties::draw_scale`].
    pub(crate) relative_paint_transform: Affine,
    /// Cache key for renderers that implement glyph caching.
    /// This is `Some` for glyphs that can be cached, `None` otherwise.
    ///
    /// For COLR glyphs, `context_color` is extracted from the glyph run's
    /// paint during cache key creation.
    pub(crate) cache_key: Option<GlyphCacheKey>,
}

/// A glyph defined by a path (its outline) and a local transform.
#[derive(Debug)]
pub(crate) struct GlyphOutline {
    /// The path of the glyph (shared with the outline cache via `Arc`).
    pub(crate) path: Arc<BezPath>,
    /// Precise bounding box of the path at the cached outline size.
    pub(crate) bbox: Rect,
    /// Scale from the cached outline size to the requested draw size.
    pub(crate) scale: f64,
}

/// A glyph defined by a bitmap.
#[derive(Debug)]
pub(crate) struct GlyphBitmap {
    /// The pixmap of the glyph.
    pub(crate) pixmap: Arc<Pixmap>,
    /// The rectangular area that should be filled with the bitmap when painting.
    pub(crate) area: Rect,
    /// The key to keep the image under if the glyph is drawn as a pixmap: set when it was
    /// decoded (or provided) for this draw with atlas caching enabled.
    pub(crate) decoded_key: Option<BitmapGlyphKey>,
}

/// Basic metadata about a font.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FontInfo {
    /// Unique identifier for the font data.
    pub(crate) id: u64,
    /// Index of the font within the font data.
    pub(crate) index: u32,
    /// Font units per em.
    pub(crate) upem: f32,
}

/// A glyph defined by a COLR glyph description.
///
/// Clients are supposed to first draw the glyph into an intermediate image texture/pixmap
/// and then render that into the actual scene, in a similar fashion to
/// bitmap glyphs.
pub struct GlyphColr<'a> {
    /// The original skrifa color glyph.
    pub skrifa_glyph: skrifa::color::ColorGlyph<'a>,
    /// The location of the glyph.
    pub location: LocationRef<'a>,
    /// The font reference.
    pub font_ref: &'a FontRef<'a>,
    /// Basic metadata about the font.
    pub(crate) font_info: FontInfo,
    /// The transform to apply to the glyph.
    pub draw_transform: Affine,
    /// The rectangular area that should be filled with the rendered representation of the
    /// COLR glyph when painting.
    pub area: Rect,
    /// The width of the pixmap/texture in pixels to which the glyph should be rendered to.
    pub pix_width: u16,
    /// The height of the pixmap/texture in pixels to which the glyph should be rendered to.
    pub pix_height: u16,
    /// Whether the glyph paint graph uses a non-default blend mode.
    pub has_non_default_blend: bool,
}

impl Debug for GlyphColr<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        write!(f, "GlyphColr")
    }
}

/// Caches used for preparing glyph drawing.
#[derive(Debug, Default)]
pub struct GlyphPrepCache {
    /// Caches glyph outlines.
    pub(crate) outline_cache: OutlineCache,
    /// Caches hinting instances.
    pub(crate) hinting_cache: HintCache,
    /// Horizontal spans excluded from "ink-skipping" underlines.
    pub(crate) underline_exclusions: Vec<(f64, f64)>,
}

impl GlyphPrepCache {
    /// Creates empty caches whose hint cache uses the given configuration.
    pub fn with_hint_cache_config(config: HintCacheConfig) -> Self {
        Self {
            hinting_cache: HintCache::with_config(config),
            ..Self::default()
        }
    }

    /// Returns the configuration of the hint cache.
    pub fn hint_cache_config(&self) -> &HintCacheConfig {
        self.hinting_cache.config()
    }

    /// Borrow this cache bundle mutable for glyph run construction.
    pub fn as_mut(&mut self) -> GlyphPrepCacheMut<'_> {
        GlyphPrepCacheMut {
            outline_cache: &mut self.outline_cache,
            hinting_cache: &mut self.hinting_cache,
            underline_exclusions: &mut self.underline_exclusions,
        }
    }

    /// Clear the glyph preparation caches.
    pub fn clear(&mut self) {
        self.outline_cache.clear();
        self.hinting_cache.clear();
        self.underline_exclusions.clear();
    }

    /// Maintain the glyph preparation caches.
    pub fn maintain(&mut self) {
        self.outline_cache.maintain();
    }
}

/// Mutably borrowed caches used for preparing glyph drawing.
#[derive(Debug)]
pub struct GlyphPrepCacheMut<'a> {
    /// Caches glyph outlines.
    pub(crate) outline_cache: &'a mut OutlineCache,
    /// Caches hinting instances .
    pub(crate) hinting_cache: &'a mut HintCache,
    /// Horizontal spans excluded from "ink-skipping" underlines.
    pub(crate) underline_exclusions: &'a mut Vec<(f64, f64)>,
}

/// Determines whether atlas-backed glyph caching is available for a draw.
#[derive(Debug)]
pub enum AtlasCacher<'a> {
    /// Draw directly without using the atlas cache.
    Disabled,
    /// Enable atlas-backed caching using the provided glyph atlas and image
    /// allocator.
    Enabled(&'a mut GlyphAtlas, &'a mut ImageCache),
}

impl AtlasCacher<'_> {
    fn config(&self) -> Option<&crate::atlas::GlyphCacheConfig> {
        match self {
            Self::Disabled => None,
            Self::Enabled(glyph_atlas, _) => Some(glyph_atlas.config()),
        }
    }

    fn get(&mut self, key: &GlyphCacheKey) -> Option<AtlasSlot> {
        match self {
            Self::Disabled => None,
            Self::Enabled(glyph_atlas, _) => glyph_atlas.get(key),
        }
    }

    fn decoded_bitmap(&mut self, key: &BitmapGlyphKey) -> Option<Arc<Pixmap>> {
        match self {
            Self::Disabled => None,
            Self::Enabled(glyph_atlas, _) => glyph_atlas.decoded_bitmap(key),
        }
    }
}

/// A backend for glyph run builders.
pub trait GlyphRunBackend<'a>: Sized {
    /// Enable or disable atlas-backed glyph caching for the glyph run.
    ///
    /// **Note: Atlas caching is currently highly experimental and not
    /// recommended for external use.**
    fn atlas_cache(self, enabled: bool) -> Self;

    /// Fill the given glyph sequence using the configured builder state.
    ///
    /// Returns an error if at least one glyph failed to render properly. All
    /// unaffected glyphs are still rendered when an error is returned.
    fn fill_glyphs<Glyphs>(self, run: GlyphRun<'a>, glyphs: Glyphs) -> Result<(), GlyphRenderError>
    where
        Glyphs: Iterator<Item = Glyph> + Clone;

    /// Stroke the given glyph sequence with `stroke` using the configured builder state.
    ///
    /// Returns an error if at least one glyph failed to render properly. All
    /// unaffected glyphs are still rendered when an error is returned.
    fn stroke_glyphs<Glyphs>(
        self,
        run: GlyphRun<'a>,
        stroke: &kurbo::Stroke,
        glyphs: Glyphs,
    ) -> Result<(), GlyphRenderError>
    where
        Glyphs: Iterator<Item = Glyph> + Clone;

    /// Render a decoration (e.g. underline) with skip-ink behavior.
    fn render_decoration<Glyphs>(
        self,
        run: GlyphRun<'a>,
        glyphs: Glyphs,
        x_range: RangeInclusive<f32>,
        baseline_y: f32,
        offset: f32,
        size: f32,
        buffer: f32,
    ) where
        Glyphs: Iterator<Item = Glyph> + Clone;
}

/// Helper struct for rendering a prepared glyph run.
#[derive(Debug)]
pub struct GlyphRunRenderer<'a, 'b, Glyphs: Iterator<Item = Glyph> + Clone> {
    prepared_run: PreparedGlyphRun<'a>,
    outline_cache: &'b mut OutlineCache,
    underline_span_cache: &'b mut Vec<(f64, f64)>,
    glyph_iterator: Glyphs,
    atlas_cacher: AtlasCacher<'b>,
}

impl<'a, 'b, Glyphs: Iterator<Item = Glyph> + Clone> GlyphRunRenderer<'a, 'b, Glyphs> {
    /// Fills the glyphs with the current configuration.
    ///
    /// Returns an error if at least one glyph failed to render properly. All
    /// unaffected glyphs are still rendered when an error is returned.
    pub fn fill_glyphs(
        &mut self,
        renderer: &mut impl crate::GlyphRenderer,
    ) -> Result<(), GlyphRenderError> {
        self.draw_glyphs(None, renderer)
    }

    /// Strokes the glyphs with `stroke`.
    ///
    /// Returns an error if at least one glyph failed to render properly. All
    /// unaffected glyphs are still rendered when an error is returned.
    pub fn stroke_glyphs(
        &mut self,
        stroke: &kurbo::Stroke,
        renderer: &mut impl crate::GlyphRenderer,
    ) -> Result<(), GlyphRenderError> {
        let mut stroke = stroke.clone();
        stroke.width *= self.stroke_adjustment();
        self.draw_glyphs(Some(&stroke), renderer)
    }

    /// Core rendering loop shared by [`fill_glyphs`](Self::fill_glyphs) and
    /// [`stroke_glyphs`](Self::stroke_glyphs).
    ///
    /// Each glyph is resolved through a priority cascade: COLR > bitmap > outline.
    /// The first matching representation wins. Within each branch the atlas cache
    /// is checked before falling through to the slow path (rasterization / path
    /// construction).
    fn draw_glyphs(
        &mut self,
        stroke: Option<&kurbo::Stroke>,
        renderer: &mut impl crate::GlyphRenderer,
    ) -> Result<(), GlyphRenderError> {
        let style = if stroke.is_some() {
            Style::Stroke
        } else {
            Style::Fill
        };
        let paint = self.prepared_run.paint;
        let font_ref = self.prepared_run.font.as_skrifa();

        let outlines = font_ref.outline_glyphs();
        let color_glyphs = font_ref.color_glyphs();
        let bitmaps = font_ref.bitmap_strikes();
        let is_apple_color_emoji = bitmaps.format() == Some(BitmapFormat::Sbix)
            && font_ref
                .localized_strings(skrifa::string::StringId::POSTSCRIPT_NAME)
                .any(|name| name.chars().eq("AppleColorEmoji".chars()));

        let mut outline_cache_session = OutlineCacheSession::new(
            self.outline_cache,
            VarLookupKey::new(self.prepared_run.normalized_coords),
        );
        let scene_paint_transform = self.prepared_run.transform * paint.transform;
        let PreparedGlyphRun {
            draw_props,
            run_size,
            font_info,
            font_embolden,
            normalized_coords,
            hinting_instance,
            bitmap_provider,
            ..
        } = self.prepared_run;

        let hinted = hinting_instance.is_some();

        let atlas_cache_enabled = self.atlas_cacher.config().is_some();
        let colr_bitmap_cache_enabled = self
            .atlas_cacher
            .config()
            .is_some_and(|config| draw_props.font_size <= config.max_cached_font_size);
        let outline_cache_enabled = colr_bitmap_cache_enabled
            // Due to the various parameters that would need to be considered in the cache key,
            // we never cache stroked outlines for now. For COLR and bitmap, this doesn't matter
            // because they are always filled anyway.
            && style == Style::Fill
            // We use image tinting to color cached glyphs, which is not 
            // supported for complex paints.
            && matches!(paint.brush, BrushRef::Solid(_));

        let context_color = crate::renderer::context_color(paint);
        let context_color_packed = pack_color(context_color);
        let scale_props =
            GlyphScaleProperties::new(draw_props.font_size, font_info.upem, hinted, style);
        let font_embolden = scale_props.embolden_in_cache_units(font_embolden, run_size);
        // Without `png`, the outline of a PNG bitmap glyph is only a fallback, and finding it
        // in the atlas first would keep a provider from being asked for the image.
        let speculate_outline = cfg!(feature = "png")
            || !matches!(
                bitmaps.format(),
                Some(BitmapFormat::Sbix | BitmapFormat::Cbdt)
            );

        let mut first_skipped = None;
        let mut skipped_count = 0;
        for (index, glyph) in self.glyph_iterator.clone().enumerate() {
            // TODO: Add a mechanism such that glyphs that are completely outside of the viewport
            // (especially for more expensive COLR glyphs), we don't do any processing in the
            // first place and cull them.
            let glyph_id = GlyphId::new(glyph.id);

            // ── Speculative outline cache check ─────────────────────────
            // ~99% of glyphs are outlines. The transform and cache key are
            // pure arithmetic, so we probe the cache before the expensive
            // color_glyphs.get() / bitmaps.glyph_for_size() font-table lookups.
            // On a miss we keep both for reuse in the outline branch below.
            let outline_transform =
                calculate_outline_transform(glyph, draw_props, hinting_instance);
            let outline_draw_transform = outline_transform.pre_scale(scale_props.draw_scale);

            // We assume that the backend calculates the absolute paint transform
            // by concatenating scene transform and (relative) paint transform.
            // (This is currently the case for Vello CPU / Vello GPU, but will
            // also be assumed to be the case for any other potential backend.)
            // Therefore, we can calculate the relative paint transform for
            // the glyph by pre-concatenating it with the inverted outline transform.
            let outline_cache_key = outline_cache_enabled.then(|| {
                let fractional_x = outline_transform.translation().x.fract() as f32;
                GlyphCacheKey::new(
                    font_info.id,
                    font_info.index,
                    glyph.id,
                    draw_props.font_size,
                    hinted,
                    fractional_x,
                    BLACK,
                    BLACK_PACKED,
                    font_embolden,
                    normalized_coords,
                )
            });
            if speculate_outline
                && let Some(ref key) = outline_cache_key
                && let Some(cached_slot) = self.atlas_cacher.get(key)
            {
                render_cached_glyph(
                    renderer,
                    paint,
                    cached_slot,
                    outline_transform,
                    CachedGlyphType::Outline,
                );
                continue;
            }

            // ── COLR Glyphs ───────────────────────────────────────────
            if let Some(color_glyph) = color_glyphs.get(glyph_id) {
                let location = LocationRef::new(normalized_coords);
                let metrics = calculate_colr_metrics(
                    draw_props.font_size,
                    draw_props,
                    glyph,
                    &font_ref,
                    &color_glyph,
                    location,
                    &mut outline_cache_session,
                    font_info,
                );
                let outline_transform = calculate_colr_transform(&metrics);

                // COLR glyphs are never hinted and have no sub-pixel offset;
                // context_color is part of the key because it affects painted layers.
                let cache_key = colr_bitmap_cache_enabled.then(|| GlyphCacheKey {
                    font_id: font_info.id,
                    font_index: font_info.index,
                    glyph_id: glyph.id,
                    size_bits: draw_props.font_size.to_bits(),
                    hinted: false,
                    subpixel_x: SUBPIXEL_COLR,
                    context_color,
                    context_color_packed,
                    embolden_x_bits: 0,
                    embolden_y_bits: 0,
                    embolden_join_bits: join_bits(Join::Miter),
                    embolden_miter_limit_bits: 4.0_f32.to_bits(),
                    embolden_tolerance_bits: 0.1_f32.to_bits(),
                    var_coords: SmallVec::from_slice(normalized_coords),
                });

                if let Some(ref key) = cache_key
                    && let Some(cached_slot) = self.atlas_cacher.get(key)
                {
                    // Use fractional scaled_bbox dimensions to preserve sub-pixel accuracy.
                    let area = Rect::new(
                        0.0,
                        0.0,
                        metrics.scaled_bbox.width(),
                        metrics.scaled_bbox.height(),
                    );
                    render_cached_glyph(
                        renderer,
                        paint,
                        cached_slot,
                        outline_transform,
                        CachedGlyphType::Colr(area),
                    );
                    continue;
                }

                // Cache miss — rasterize the COLR glyph from scratch.
                let glyph_type = create_colr_glyph(
                    &font_ref,
                    &metrics,
                    color_glyph,
                    normalized_coords,
                    font_info,
                );

                let prepared_glyph = PreparedGlyph {
                    glyph_type,
                    outline_transform,
                    relative_paint_transform: Affine::IDENTITY,
                    cache_key,
                };
                match stroke {
                    None => fill_glyph(
                        renderer,
                        paint,
                        prepared_glyph,
                        &mut self.atlas_cacher,
                        &mut outline_cache_session,
                    ),
                    Some(stroke) => stroke_glyph(
                        renderer,
                        paint,
                        stroke,
                        prepared_glyph,
                        &mut self.atlas_cacher,
                        &mut outline_cache_session,
                    ),
                }
                continue;
            }

            // ── Bitmap Glyphs ────────────────────────────────────────────
            let mut bitmap_unavailable_reason = None;
            let bitmap_glyph = bitmaps
                .glyph_for_size(Size::new(draw_props.font_size), glyph_id)
                .and_then(|bitmap_glyph| match bitmap_glyph.data {
                    BitmapData::Png(png_data) => Some((bitmap_glyph, png_data)),
                    // The others are not worth implementing for now (unless we can find a test case),
                    // they should be very rare.
                    BitmapData::Bgra(_) | BitmapData::Mask(_) => {
                        bitmap_unavailable_reason = Some(GlyphSkipReason::UnsupportedBitmapFormat);
                        None
                    }
                });

            if let Some((bitmap_glyph, png_data)) = bitmap_glyph {
                // Bitmaps use the strike's own ppem, not the run's, because the
                // image was pre-rendered at that specific size. Strikes are selected by
                // their vertical ppem, which may differ from the horizontal one.
                let bitmap_ppem = bitmap_glyph.ppem_y;
                let bitmap_transform = |height| {
                    calculate_bitmap_transform(
                        glyph,
                        height,
                        draw_props,
                        draw_props.font_size,
                        font_info.upem,
                        &bitmap_glyph,
                        is_apple_color_emoji,
                    )
                };

                // Bitmaps are not hinted and have no sub-pixel offset or
                // context color; variation coords are irrelevant for fixed strikes.
                let cache_key = colr_bitmap_cache_enabled.then(|| GlyphCacheKey {
                    font_id: font_info.id,
                    font_index: font_info.index,
                    glyph_id: glyph.id,
                    size_bits: bitmap_ppem.to_bits(),
                    hinted: false,
                    subpixel_x: SUBPIXEL_BITMAP,
                    context_color: BLACK,
                    context_color_packed: BLACK_PACKED,
                    embolden_x_bits: 0,
                    embolden_y_bits: 0,
                    embolden_join_bits: join_bits(Join::Miter),
                    embolden_miter_limit_bits: 4.0_f32.to_bits(),
                    embolden_tolerance_bits: 0.1_f32.to_bits(),
                    var_coords: SmallVec::new(),
                });

                // A cache hit needs no decoded image: the slot has the same size as the
                // pixmap it was filled from.
                if let Some(ref key) = cache_key
                    && let Some(cached_slot) = self.atlas_cacher.get(key)
                {
                    render_cached_glyph(
                        renderer,
                        paint,
                        cached_slot,
                        bitmap_transform(cached_slot.height),
                        CachedGlyphType::Bitmap,
                    );
                    continue;
                }

                // Cache miss — take the image kept from an earlier draw as a pixmap, or decode
                // the bitmap, and wrap it for rendering.
                let key = BitmapGlyphKey {
                    font_id: font_info.id,
                    font_index: font_info.index,
                    glyph_id: glyph.id,
                    ppem: bitmap_glyph.ppem_y as u16,
                };
                let image = match self.atlas_cacher.decoded_bitmap(&key) {
                    Some(pixmap) => Ok((pixmap, None)),
                    None => decode_png_glyph(png_data, key, bitmap_provider)
                        .map(|pixmap| (pixmap, atlas_cache_enabled.then_some(key))),
                };
                match image {
                    Ok((pixmap, decoded_key)) => {
                        let outline_transform = bitmap_transform(pixmap.height());
                        let glyph_type = create_bitmap_glyph(pixmap, decoded_key);

                        let prepared_glyph = PreparedGlyph {
                            glyph_type,
                            outline_transform,
                            relative_paint_transform: Affine::IDENTITY,
                            cache_key,
                        };
                        match stroke {
                            None => fill_glyph(
                                renderer,
                                paint,
                                prepared_glyph,
                                &mut self.atlas_cacher,
                                &mut outline_cache_session,
                            ),
                            Some(stroke) => stroke_glyph(
                                renderer,
                                paint,
                                stroke,
                                prepared_glyph,
                                &mut self.atlas_cacher,
                                &mut outline_cache_session,
                            ),
                        }
                        continue;
                    }
                    Err(reason) => bitmap_unavailable_reason = Some(reason),
                }
            }

            // ── Outline Glyphs ──────────────────────────────────────────
            // Transform and cache key were already computed at the top of the
            // loop for the speculative check. Reuse them here on a cache miss.
            if !speculate_outline
                && let Some(ref key) = outline_cache_key
                && let Some(cached_slot) = self.atlas_cacher.get(key)
            {
                render_cached_glyph(
                    renderer,
                    paint,
                    cached_slot,
                    outline_transform,
                    CachedGlyphType::Outline,
                );
                continue;
            }

            // Cache miss — fetch the outline from skrifa (expensive: parses font
            // tables), then build the path. Deferred to here so cache hits skip it.
            let Some(outline) = outlines.get(glyph_id) else {
                let reason = bitmap_unavailable_reason
                    .unwrap_or(GlyphSkipReason::NoRenderableRepresentation);
                first_skipped.get_or_insert(SkippedGlyph {
                    index,
                    glyph,
                    reason,
                });
                skipped_count += 1;
                continue;
            };

            let glyph_type = create_outline_glyph(
                glyph.id,
                font_info,
                &mut outline_cache_session,
                scale_props.cache_size,
                scale_props.draw_scale,
                font_embolden,
                &outline,
                hinting_instance,
                normalized_coords,
            );

            let relative_paint_transform = outline_draw_transform.inverse() * scene_paint_transform;

            // A provider may supply the missing PNG image on a later draw, which would not ask
            // for it again if it found the outline in the atlas first.
            let png_pending = bitmap_unavailable_reason == Some(GlyphSkipReason::BitmapPending);
            let prepared_glyph = PreparedGlyph {
                glyph_type,
                outline_transform,
                relative_paint_transform,
                cache_key: outline_cache_key.filter(|_| !png_pending),
            };
            match stroke {
                None => fill_glyph(
                    renderer,
                    paint,
                    prepared_glyph,
                    &mut self.atlas_cacher,
                    &mut outline_cache_session,
                ),
                Some(stroke) => stroke_glyph(
                    renderer,
                    paint,
                    stroke,
                    prepared_glyph,
                    &mut self.atlas_cacher,
                    &mut outline_cache_session,
                ),
            }
        }

        match first_skipped {
            Some(first_skipped) => Err(GlyphRenderError {
                first_skipped,
                skipped_count,
            }),
            None => Ok(()),
        }
    }

    /// Return the scaling factor that should be applied to the stroke width when stroking this
    /// glyph run.
    fn stroke_adjustment(&self) -> f64 {
        let run_size = self.prepared_run.run_size;

        if run_size == 0.0 {
            1.0
        } else {
            f64::from(self.prepared_run.draw_props.font_size / run_size)
        }
    }

    /// Render a decoration (like an underline) that skips over glyph descenders.
    ///
    /// This implements `text-decoration-skip-ink`-like behavior, where the decoration line is interrupted where it
    /// would overlap with glyph outlines.
    ///
    /// The `x_range` specifies the horizontal position of the decoration, and the `offset` and `size` specify its
    /// vertical position and height (relative to the baseline). The `buffer` specifies how much horizontal space to
    /// leave around each descender.
    pub fn render_decoration(
        &mut self,
        x_range: RangeInclusive<f32>,
        baseline_y: f32,
        offset: f32,
        size: f32,
        buffer: f32,
        renderer: &mut impl crate::DrawSink,
    ) {
        let paint = self.prepared_run.paint;
        let transform = self.prepared_run.transform;
        self.decoration_spans(x_range, baseline_y, offset, size, buffer)
            .for_each(|rect| {
                renderer.fill(FillDraw::new(rect, paint).with_transform(transform));
            });
    }

    fn decoration_spans<'c>(
        &'c mut self,
        x_range: RangeInclusive<f32>,
        baseline_y: f32,
        offset: f32,
        size: f32,
        buffer: f32,
    ) -> impl Iterator<Item = Rect> + 'c {
        let font_ref = self.prepared_run.font.as_skrifa();
        let outlines = font_ref.outline_glyphs();

        let PreparedGlyphRun {
            draw_props,
            font_info,
            font_embolden,
            hinting_instance,
            ..
        } = self.prepared_run;

        // The glyph_transform (e.g. skew for fake italics) affects where the outline points end up. We apply it along
        // with the Y flip to transform from font space (Y up) to layout space (Y down).
        //
        // During the preparation of the glyph run, the transform of the run may be absorbed into
        // `draw_props.font_size`, outlines are generated in that scaled coordinate space. We scale them back
        // to the nominal coordinate space. The glyph-drawing path handles this by
        // simply drawing in global space, but we need to invert it for drawing decorations.
        let scale_props = GlyphScaleProperties::new(
            draw_props.font_size,
            font_info.upem,
            hinting_instance.is_some(),
            Style::Fill,
        );
        let font_embolden =
            scale_props.embolden_in_cache_units(font_embolden, self.prepared_run.run_size);
        let outline_to_nominal_scale =
            f64::from(self.prepared_run.run_size / scale_props.cache_size);
        let outline_transform = self
            .prepared_run
            .glyph_transform
            .unwrap_or(Affine::IDENTITY)
            * Affine::FLIP_Y
            * Affine::scale(outline_to_nominal_scale);

        // Buffer to add around each exclusion zone
        let buffer = f64::from(buffer);

        // X range for the decoration line
        let x0 = f64::from(*x_range.start());
        let x1 = f64::from(*x_range.end());

        // Convert offset/size to layout space (Y down).
        // offset is positive above baseline, so negate for layout coordinates.
        let layout_y0 = f64::from(-offset);
        let layout_y1 = f64::from(-offset + size);

        // Get a cache session for this font's variation coordinates
        let var_key = VarLookupKey::new(self.prepared_run.normalized_coords);
        let mut outline_cache_session = OutlineCacheSession::new(self.outline_cache, var_key);

        // Collect and merge exclusion zones from all glyphs.
        let exclusions = &mut self.underline_span_cache;
        // We `drain` this when creating the iterator, but just in case...
        exclusions.clear();

        for glyph in self.glyph_iterator.clone() {
            // TODO: skip ink for color and bitmap glyphs
            let Some(outline) = outlines.get(GlyphId::new(glyph.id)) else {
                continue;
            };

            let cached = outline_cache_session.get_or_insert(
                glyph.id,
                font_info,
                scale_props.cache_size,
                font_embolden,
                var_key,
                &outline,
                hinting_instance,
            );

            let glyph_dy = f64::from(glyph.y) - f64::from(baseline_y);
            let band_y0 = layout_y0 - glyph_dy;
            let band_y1 = layout_y1 - glyph_dy;

            // If the glyph's bounding box doesn't intersect the underline at all, we don't need to calculate
            // intersections. This saves a lot of time, since most glyphs don't have descenders.
            //
            // We only need the y-extent of the transformed bbox, so we compute it directly using the formula:
            // y' = b*x + d*y + f
            let [_, b, _, d, _, f] = outline_transform.as_coeffs();
            let (y_min, y_max) = {
                let bx0 = b * cached.bbox.x0;
                let bx1 = b * cached.bbox.x1;
                let dy0 = d * cached.bbox.y0;
                let dy1 = d * cached.bbox.y1;
                (
                    f + bx0.min(bx1) + dy0.min(dy1),
                    f + bx0.max(bx1) + dy0.max(dy1),
                )
            };
            if y_max < band_y0 || y_min > band_y1 {
                continue;
            }

            let mut rect = Rect {
                x0: f64::INFINITY,
                x1: f64::NEG_INFINITY,
                y0: band_y0,
                y1: band_y1,
            };

            for seg in cached.path.segments() {
                // Transform the segment to layout space
                let seg = outline_transform * seg;
                expand_rect_with_segment(&mut rect, seg, band_y0..=band_y1);
            }

            // Add glyph position and buffer, then clip to decoration x-range
            let excl_start = (rect.x0 + f64::from(glyph.x) - buffer).max(x0);
            let excl_end = (rect.x1 + f64::from(glyph.x) + buffer).min(x1);

            // Skip if no valid exclusion (empty intersection or outside x-range)
            if excl_start >= excl_end {
                continue;
            }

            // Insert in sorted order and merge with overlapping ranges
            insert_and_merge_range(exclusions, excl_start, excl_end);
        }

        // Draw decoration segments, skipping the exclusion zones
        let y0 = f64::from(baseline_y) + layout_y0;
        let y1 = f64::from(baseline_y) + layout_y1;

        let mut state = Some((exclusions.drain(..), x0));
        core::iter::from_fn(move || {
            let (iter, current_x) = state.as_mut()?;
            let Some((excl_start, excl_end)) = iter.next() else {
                // Draw the trailing rectangle
                let final_rect = Rect::new(*current_x, y0, x1, y1);
                state = None;
                return (final_rect.width() > 0.0).then_some(final_rect);
            };

            // Draw segment before this exclusion
            let rect = Rect::new(*current_x, y0, excl_start, y1);
            *current_x = excl_end;
            Some(rect)
        })
    }
}

/// A builder for configuring and drawing glyphs.
#[derive(Debug)]
#[must_use = "Methods on the builder don't do anything until `render` is called."]
pub struct GlyphRunBuilder<'a, B> {
    run: GlyphRun<'a>,
    backend: B,
}

impl<'a, B> GlyphRunBuilder<'a, B> {
    /// Creates a new builder for drawing glyphs with a pre-bound backend.
    pub fn new(font: FontData, transform: Affine, paint: PaintRef<'a>, backend: B) -> Self {
        Self {
            // Note: This needs to be kept in sync with the default in vello_common!
            run: GlyphRun {
                font,
                font_size: 16.0,
                font_embolden: FontEmbolden::default(),
                transform,
                paint,
                glyph_transform: None,
                hint: true,
                normalized_coords: &[],
                bitmap_provider: None,
            },
            backend,
        }
    }

    /// Set the font size in pixels per em.
    pub fn font_size(mut self, size: f32) -> Self {
        self.run.font_size = size;
        self
    }

    /// Set synthetic embolden settings.
    pub fn font_embolden(mut self, embolden: FontEmbolden) -> Self {
        self.run.font_embolden = embolden;
        self
    }

    /// Set the per-glyph transform. Use `Affine::skew` with a horizontal-only skew to simulate
    /// italic text.
    pub fn glyph_transform(mut self, transform: Affine) -> Self {
        self.run.glyph_transform = Some(transform);
        self
    }

    /// Set whether font hinting is enabled.
    ///
    /// This performs vertical hinting only. Hinting is performed only if the combined `transform`
    /// and `glyph_transform` have a uniform scale and no vertical skew or rotation.
    pub fn hint(mut self, hint: bool) -> Self {
        self.run.hint = hint;
        self
    }

    /// Set normalized variation coordinates for variable fonts.
    pub fn normalized_coords(mut self, coords: &'a [NormalizedCoord]) -> Self {
        self.run.normalized_coords = bytemuck::cast_slice(coords);
        self
    }

    /// Set the provider that is asked for the images of PNG bitmap glyphs.
    ///
    /// Runs that share a glyph atlas should use providers that return the same images, since
    /// the atlas keeps the image that was drawn first.
    pub fn bitmap_provider(mut self, provider: &'a dyn BitmapGlyphProvider) -> Self {
        self.run.bitmap_provider = Some(BitmapProviderRef(provider));
        self
    }
}

impl<'a> GlyphRun<'a> {
    // Note: Not sure if we should just remove that method and let each backend
    // call `prepare_glyph_run` manually, it might allow us to reduce the number of
    // generics we need to use. But for now, it seems nice to be able to abstract away
    // the `prepare_glyph_run` method call.
    /// Returns a renderer that can fill, stroke, and decorate this glyph run.
    #[doc(hidden)]
    pub fn build<'b: 'a, Glyphs: Iterator<Item = Glyph> + Clone>(
        self,
        glyphs: Glyphs,
        prep_cache: GlyphPrepCacheMut<'b>,
        atlas_cacher: AtlasCacher<'b>,
    ) -> GlyphRunRenderer<'a, 'b, Glyphs> {
        let prepared_run = prepare_glyph_run(self, prep_cache.hinting_cache);
        GlyphRunRenderer {
            prepared_run,
            glyph_iterator: glyphs,
            outline_cache: prep_cache.outline_cache,
            underline_span_cache: prep_cache.underline_exclusions,
            atlas_cacher,
        }
    }
}

impl<'a, B> GlyphRunBuilder<'a, B>
where
    B: GlyphRunBackend<'a>,
{
    /// Enable or disable the glyph atlas cache.
    ///
    /// **Note: Atlas caching is currently highly experimental and not
    /// recommended for external use.**
    pub fn atlas_cache(self, enabled: bool) -> Self {
        Self {
            run: self.run,
            backend: self.backend.atlas_cache(enabled),
        }
    }

    /// Fill the glyphs using the current settings.
    ///
    /// Returns an error if at least one glyph failed to render properly. All
    /// unaffected glyphs are still rendered when an error is returned.
    pub fn fill_glyphs<Glyphs>(self, glyphs: Glyphs) -> Result<(), GlyphRenderError>
    where
        Glyphs: Iterator<Item = Glyph> + Clone,
    {
        let GlyphRunBuilder { run, backend } = self;
        backend.fill_glyphs(run, glyphs)
    }

    /// Stroke the glyphs with `stroke` using the current settings.
    ///
    /// Returns an error if at least one glyph failed to render properly. All
    /// unaffected glyphs are still rendered when an error is returned.
    pub fn stroke_glyphs<Glyphs>(
        self,
        stroke: &kurbo::Stroke,
        glyphs: Glyphs,
    ) -> Result<(), GlyphRenderError>
    where
        Glyphs: Iterator<Item = Glyph> + Clone,
    {
        let GlyphRunBuilder { run, backend } = self;
        backend.stroke_glyphs(run, stroke, glyphs)
    }

    /// Render a decoration (e.g. underline) with skip-ink behavior.
    ///
    /// See [`GlyphRunRenderer::render_decoration`].
    pub fn render_decoration<Glyphs>(
        self,
        glyphs: Glyphs,
        x_range: RangeInclusive<f32>,
        baseline_y: f32,
        offset: f32,
        size: f32,
        buffer: f32,
    ) where
        Glyphs: Iterator<Item = Glyph> + Clone,
    {
        let GlyphRunBuilder { run, backend } = self;
        backend.render_decoration(run, glyphs, x_range, baseline_y, offset, size, buffer);
    }
}

/// Insert a range into a sorted list, merging with any overlapping ranges.
fn insert_and_merge_range(ranges: &mut Vec<(f64, f64)>, start: f64, end: f64) {
    // Search backwards from the end to find insertion point. Since glyphs come in visual (left-to-right) order, new
    // ranges are usually at or near the end, making this O(1) in the common case.
    let insert_pos = ranges
        .iter()
        .rposition(|r| r.0 <= start)
        .map_or(0, |i| i + 1);

    // Check if we overlap with the previous range
    let merge_start = insert_pos
        .checked_sub(1)
        .filter(|&i| ranges[i].1 >= start)
        .unwrap_or(insert_pos);

    // Find all overlapping ranges and compute merged bounds
    let new_end = ranges[merge_start..]
        .iter()
        .take_while(|(s, _)| *s <= end)
        .fold(end, |acc, (_, e)| acc.max(*e));

    let merge_end = merge_start
        + ranges[merge_start..]
            .iter()
            .take_while(|(s, _)| *s <= new_end)
            .count();

    // Replace the overlapping ranges with the merged range
    if merge_start < merge_end {
        let new_start = start.min(ranges[merge_start].0);
        ranges.splice(merge_start..merge_end, [(new_start, new_end)]);
    } else {
        ranges.insert(insert_pos, (start, end));
    }
}

fn expand_rect_with_segment(rect: &mut Rect, seg: PathSeg, y_span: RangeInclusive<f64>) {
    // Calculate the rough bounds of the segment from its control points. This is *not* the same as
    // `kurbo::Shape::bounding_box`, which returns a precise bounding box but requires expensively calculating the curve
    // extrema.
    let (mut x_bounds, y_bounds) = match seg {
        PathSeg::Line(line) => (
            (line.p0.x.min(line.p1.x), line.p0.x.max(line.p1.x)),
            (line.p0.y.min(line.p1.y), line.p0.y.max(line.p1.y)),
        ),
        PathSeg::Quad(quad) => (
            (
                quad.p0.x.min(quad.p1.x).min(quad.p2.x),
                quad.p0.x.max(quad.p1.x).max(quad.p2.x),
            ),
            (
                quad.p0.y.min(quad.p1.y).min(quad.p2.y),
                quad.p0.y.max(quad.p1.y).max(quad.p2.y),
            ),
        ),
        PathSeg::Cubic(cubic) => (
            (
                cubic.p0.x.min(cubic.p1.x).min(cubic.p2.x).min(cubic.p3.x),
                cubic.p0.x.max(cubic.p1.x).max(cubic.p2.x).max(cubic.p3.x),
            ),
            (
                cubic.p0.y.min(cubic.p1.y).min(cubic.p2.y).min(cubic.p3.y),
                cubic.p0.y.max(cubic.p1.y).max(cubic.p2.y).max(cubic.p3.y),
            ),
        ),
    };
    // Skip segments entirely outside the y_span
    if y_bounds.1 < *y_span.start() || y_bounds.0 > *y_span.end() {
        return;
    }

    // All we care about are the x-intersections. The intersection methods don't work on infinitely-long lines, so we
    // construct a "long enough" line based on segment bounds. This expansion allows for a little bit of error.
    x_bounds.0 -= 1.0;
    x_bounds.1 += 1.0;
    let top_line = Line::new((x_bounds.0, *y_span.start()), (x_bounds.1, *y_span.start()));
    let bottom_line = Line::new((x_bounds.0, *y_span.end()), (x_bounds.1, *y_span.end()));

    for intersection in seg.intersect_line(top_line) {
        let point = top_line.eval(intersection.line_t);
        // There might be some slight inaccuracy calculating `point` from `line_t`, so we only adjust the x-values
        // instead of using `union_pt`, which may also expand the y-values.
        rect.x0 = rect.x0.min(point.x);
        rect.x1 = rect.x1.max(point.x);
    }

    for intersection in seg.intersect_line(bottom_line) {
        let point = bottom_line.eval(intersection.line_t);
        rect.x0 = rect.x0.min(point.x);
        rect.x1 = rect.x1.max(point.x);
    }

    // Also check segment endpoints that lie within the y-range
    let (seg_start, seg_end) = match seg {
        PathSeg::Line(line) => (line.p0, line.p1),
        PathSeg::Quad(quad) => (quad.p0, quad.p2),
        PathSeg::Cubic(cubic) => (cubic.p0, cubic.p3),
    };

    for point in [seg_start, seg_end] {
        if (*y_span.start()..=*y_span.end()).contains(&point.y) {
            rect.x0 = rect.x0.min(point.x);
            rect.x1 = rect.x1.max(point.x);
        }
    }
}

/// Create outline glyph data from cache.
///
/// This extracts the glyph path from the outline cache, creating a `GlyphType::Outline`
/// without any positioning information.
fn create_outline_glyph<'a>(
    glyph_id: u32,
    font_info: FontInfo,
    outline_cache: &mut OutlineCacheSession<'_>,
    size: f32,
    scale: f64,
    embolden: FontEmbolden,
    outline_glyph: &skrifa::outline::OutlineGlyph<'a>,
    hinting_instance: Option<&HintingInstance>,
    normalized_coords: &[skrifa::instance::NormalizedCoord],
) -> GlyphType<'a> {
    let cached = outline_cache.get_or_insert(
        glyph_id,
        font_info,
        size,
        embolden,
        VarLookupKey::new(normalized_coords),
        outline_glyph,
        hinting_instance,
    );

    GlyphType::Outline(GlyphOutline {
        path: Arc::clone(cached.path),
        bbox: cached.bbox,
        scale,
    })
}

struct GlyphScaleProperties {
    /// The size at which the outline was cached.
    cache_size: f32,
    /// The scale factor that needs to be applied to scale the outline
    /// to the draw size.
    draw_scale: f64,
}

impl GlyphScaleProperties {
    fn new(draw_font_size: f32, upem: f32, hinted: bool, style: Style) -> Self {
        if hinted || style == Style::Stroke {
            // For hinting, we need to preserve the original font size since outlines are
            // scale-dependent.
            // For stroking, we need to preserve the font size because the stroke width would
            // be affected by any additional transform (we could support them
            // in the future by scaling the outlines directly instead of folding the scale into
            // the draw transform, but that would require cloning the `BezPath`).
            Self {
                cache_size: draw_font_size,
                draw_scale: 1.0,
            }
        } else {
            Self {
                cache_size: upem,
                draw_scale: f64::from(draw_font_size / upem),
            }
        }
    }

    /// Convert embolden settings from pixels at the run's font size into the units of the
    /// cached outline.
    ///
    /// The embolden amount and tolerance are in the same space as `GlyphRun::font_size`, so
    /// emboldening scales with the run transform, like the rest of the glyph. This keeps the
    /// result independent of whether that transform was folded into the font size.
    fn embolden_in_cache_units(&self, embolden: FontEmbolden, run_size: f32) -> FontEmbolden {
        if embolden.amount == Diagonal2::new(0.0, 0.0) || run_size == 0.0 {
            return embolden;
        }
        let factor = f64::from(self.cache_size / run_size);
        FontEmbolden {
            amount: Diagonal2::new(embolden.amount.xx * factor, embolden.amount.yy * factor),
            tolerance: embolden.tolerance * factor,
            ..embolden
        }
    }
}

/// Calculate transform for outline glyphs.
///
/// This computes the final positioning transform for an outline glyph, taking into account:
/// - Glyph position within the run
/// - Run-space glyph positioning
/// - Y-axis flip (fonts use upside-down coordinate system)
/// - Hinting adjustments (snap y-offset to integer)
fn calculate_outline_transform(
    glyph: Glyph,
    draw_props: DrawProps,
    hinting_instance: Option<&HintingInstance>,
) -> Affine {
    let mut final_transform = draw_props
        .positioned_transform(glyph)
        .pre_scale_non_uniform(1.0, -1.0)
        .as_coeffs();

    if hinting_instance.is_some() {
        final_transform[5] = final_transform[5].round();
    }

    Affine::new(final_transform)
}

/// Create bitmap glyph data.
///
/// This wraps the pixmap in a `GlyphType::Bitmap` with its display area,
/// without any positioning information.
fn create_bitmap_glyph(
    pixmap: Arc<Pixmap>,
    decoded_key: Option<BitmapGlyphKey>,
) -> GlyphType<'static> {
    // Scale factor already accounts for ppem, so we can just draw in the size of the
    // actual image
    let area = Rect::new(
        0.0,
        0.0,
        f64::from(pixmap.width()),
        f64::from(pixmap.height()),
    );

    GlyphType::Bitmap(GlyphBitmap {
        pixmap,
        area,
        decoded_key,
    })
}

/// Decode the image of a PNG bitmap glyph, asking `provider` first.
fn decode_png_glyph(
    png_data: &[u8],
    key: BitmapGlyphKey,
    provider: Option<BitmapProviderRef<'_>>,
) -> Result<Arc<Pixmap>, GlyphSkipReason> {
    let request = BitmapGlyphRequest { key, png_data };
    match provider.map(|provider| provider.0.png_image(&request)) {
        Some(BitmapGlyphImage::Ready(pixmap)) => return Ok(pixmap),
        Some(BitmapGlyphImage::Pending) => return Err(GlyphSkipReason::BitmapPending),
        Some(BitmapGlyphImage::Unavailable) | None => {}
    }
    #[cfg(feature = "png")]
    let decoded = Pixmap::from_png(std::io::Cursor::new(png_data))
        .map(Arc::new)
        .map_err(|_| GlyphSkipReason::BitmapDecodeFailed);
    #[cfg(not(feature = "png"))]
    let decoded = Err(GlyphSkipReason::PngSupportDisabled);
    decoded
}

/// Calculate transform for bitmap glyphs.
///
/// This computes the final positioning transform for a bitmap glyph, taking into account:
/// - Glyph position within the run
/// - Bitmap scaling to match requested font size
/// - Bearing adjustments (outer and inner)
/// - Origin placement (top-left vs bottom-left)
/// - Special handling for Apple Color Emoji
///
/// `height` is the height of the bitmap image in pixels.
fn calculate_bitmap_transform(
    glyph: Glyph,
    height: u16,
    draw_props: DrawProps,
    font_size: f32,
    upem: f32,
    bitmap_glyph: &skrifa::bitmap::BitmapGlyph<'_>,
    is_apple_color_emoji: bool,
) -> Affine {
    let x_scale_factor = font_size / bitmap_glyph.ppem_x;
    let y_scale_factor = font_size / bitmap_glyph.ppem_y;
    let font_units_to_size = font_size / upem;

    // Apple applies a hardcoded shift to Apple Color Emoji, see
    // https://wh0.github.io/2024/12/31/emoji-metrics.html
    // and https://github.com/harfbuzz/harfbuzz/issues/2679#issuecomment-1345595425.
    let outer_offset = if is_apple_color_emoji {
        Vec2::new(0.0, f64::from(font_size) / 8.0)
    } else {
        Vec2::new(
            f64::from(bitmap_glyph.bearing_x * font_units_to_size),
            -f64::from(bitmap_glyph.bearing_y * font_units_to_size),
        )
    };

    let origin_shift = match bitmap_glyph.placement_origin {
        Origin::TopLeft => Vec2::default(),
        Origin::BottomLeft => Vec2 {
            x: 0.,
            y: -f64::from(height),
        },
    };

    draw_props
        .positioned_transform(glyph)
        // Apply outer bearings.
        .pre_translate(outer_offset)
        // Scale to pixel-space.
        .pre_scale_non_uniform(f64::from(x_scale_factor), f64::from(y_scale_factor))
        // Apply inner bearings.
        .pre_translate(Vec2 {
            x: bitmap_glyph.inner_bearing_x.into(),
            y: (-bitmap_glyph.inner_bearing_y).into(),
        })
        .pre_translate(origin_shift)
}

/// Helper struct containing computed COLR glyph metrics.
struct ColrMetrics {
    /// Base transform with glyph position applied.
    transform: Affine,
    /// Scaled bounding box in device coordinates.
    scaled_bbox: Rect,
    /// Scale factor for x-axis.
    scale_factor_x: f64,
    /// Scale factor for y-axis.
    scale_factor_y: f64,
    /// Font size scale (`font_size` / `upem`).
    font_size_scale: f64,
    has_non_default_blend: bool,
}

/// Calculate COLR glyph metrics (scale factors, bounding box, etc.).
///
/// This computes the intermediate values needed for both creating the `GlyphColr`
/// and calculating its positioning transform.
fn calculate_colr_metrics<'a>(
    font_size: f32,
    draw_props: DrawProps,
    glyph: Glyph,
    font_ref: &'a FontRef<'a>,
    color_glyph: &skrifa::color::ColorGlyph<'a>,
    location: LocationRef<'a>,
    outline_cache: &mut OutlineCacheSession<'_>,
    font_info: FontInfo,
) -> ColrMetrics {
    // The scale factor we need to apply to scale from font units to our font size.
    let font_size_scale = (font_size / font_info.upem) as f64;
    let transform = draw_props.positioned_transform(glyph);

    // Estimate the size of the intermediate pixmap. Ideally, the intermediate bitmap should have
    // exactly one pixel (or more) per device pixel, to ensure that no quality is lost. Therefore,
    // we simply use the scaling/skewing factor to calculate how much to scale each axis by.
    let (scale_factor_x, scale_factor_y) = {
        let (x_vec, y_vec) = x_y_advances(&transform.pre_scale(font_size_scale));
        (x_vec.length(), y_vec.length())
    };

    // TODO: Cache this across frames.
    let colr_info = get_colr_info(font_ref, color_glyph, location, outline_cache, font_info);
    // First try to get the clip bbox from the COLR table, as this one has the highest priority.
    let clip_box = color_glyph
        .bounding_box(location, Size::unscaled())
        .map(convert_bounding_box);
    let has_clip_box = clip_box.is_some();
    let bbox = clip_box
        // Otherwise, we use the conservative bounding box we determined before.
        .or(colr_info.bbox)
        .unwrap_or(Rect::ZERO);

    // Calculate the position of the rectangle that will contain the rendered pixmap in device
    // coordinates.
    let mut scaled_bbox = Rect {
        x0: bbox.x0 * scale_factor_x,
        y0: bbox.y0 * scale_factor_y,
        x1: bbox.x1 * scale_factor_x,
        y1: bbox.y1 * scale_factor_y,
    };

    // Inflate bbox to avoid conflation artifacts, see <https://github.com/linebender/vello/issues/1983>
    if !has_clip_box && colr_info.bbox.is_some() {
        scaled_bbox = scaled_bbox.inflate(2.0, 2.0);
    }

    ColrMetrics {
        transform,
        scaled_bbox,
        scale_factor_x,
        scale_factor_y,
        font_size_scale,
        has_non_default_blend: colr_info.has_non_default_blend,
    }
}

/// Calculate transform for COLR glyphs.
///
/// This uses pre-calculated metrics to compute the final positioning transform for a COLR glyph,
/// taking into account:
/// - Y-axis flip (fonts use upside-down coordinate system)
/// - Scale compensation (to avoid double-application of run transform scale)
/// - Bounding box alignment
fn calculate_colr_transform(metrics: &ColrMetrics) -> Affine {
    metrics.transform
        // There are two things going on here:
        // - On the one hand, for images, the position (0, 0) will be at the top-left, while
        //   for images, the position will be at the bottom-left.
        // - COLR glyphs have a flipped y-axis, so in the intermediate image they will be
        //   upside down.
        // Because of both of these, all we simply need to do is to flip the image on the y-axis.
        // This will ensure that the glyph in the image isn't upside down anymore, and at the same
        // time also flips from having the origin in the top-left to having the origin in the
        // bottom-right.
        * Affine::scale_non_uniform(1.0, -1.0)
        // Overall, the whole pixmap is scaled by `scale_factor_x` and `scale_factor_y`. `scale_factor_x`
        // and `scale_factor_y` are composed by the scale necessary to adjust for the glyph size,
        // as well as the scale that has been applied to the whole glyph run. However, the scale
        // of the whole glyph run will be applied later on in the render context. If
        // we didn't do anything, the scales would be applied twice (see https://github.com/linebender/vello/pull/1370).
        // Therefore, we apply another scale factor that unapplies the effect of the glyph run transform
        // and only retains the transform necessary to account for the size of the glyph.
        * Affine::scale_non_uniform(
            metrics.font_size_scale / metrics.scale_factor_x,
            metrics.font_size_scale / metrics.scale_factor_y,
        )
        // Shift the pixmap back so that the bbox aligns with the original position
        // of where the glyph should be placed.
        * Affine::translate((metrics.scaled_bbox.x0, metrics.scaled_bbox.y0))
}

/// Create COLR glyph data with intermediate texture parameters.
///
/// This uses pre-calculated metrics to create a `GlyphType::Colr` with all necessary
/// data for rendering to an intermediate texture.
fn create_colr_glyph<'a>(
    font_ref: &'a FontRef<'a>,
    metrics: &ColrMetrics,
    color_glyph: skrifa::color::ColorGlyph<'a>,
    normalized_coords: &'a [skrifa::instance::NormalizedCoord],
    font_info: FontInfo,
) -> GlyphType<'a> {
    let (pix_width, pix_height) = (
        metrics.scaled_bbox.width().ceil() as u16,
        metrics.scaled_bbox.height().ceil() as u16,
    );

    let draw_transform =
        // Shift everything so that the bbox starts at (0, 0) and the whole visible area of
        // the glyph will be contained in the intermediate pixmap.
        Affine::translate((-metrics.scaled_bbox.x0, -metrics.scaled_bbox.y0)) *
        // Scale down to the actual size that the COLR glyph will have in device units.
        Affine::scale_non_uniform(metrics.scale_factor_x, metrics.scale_factor_y);

    // The shift-back happens in `glyph_transform`, so here we can assume (0.0, 0.0) as the origin
    // of the area we want to draw to.
    let area = Rect::new(
        0.0,
        0.0,
        metrics.scaled_bbox.width(),
        metrics.scaled_bbox.height(),
    );

    let location = LocationRef::new(normalized_coords);

    GlyphType::Colr(Box::new(GlyphColr {
        skrifa_glyph: color_glyph,
        font_ref,
        location,
        area,
        pix_width,
        pix_height,
        draw_transform,
        has_non_default_blend: metrics.has_non_default_blend,
        font_info,
    }))
}

trait FontDataExt {
    fn as_skrifa(&self) -> FontRef<'_>;
}

impl FontDataExt for FontData {
    fn as_skrifa(&self) -> FontRef<'_> {
        FontRef::from_index(self.data.data(), self.index).unwrap()
    }
}

/// Rendering style for glyphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Style {
    /// Fill the glyph.
    Fill,
    /// Stroke the glyph.
    Stroke,
}

/// A sequence of glyphs with shared rendering properties.
#[derive(Clone, Debug)]
pub struct GlyphRun<'a> {
    /// Font for all glyphs in the run.
    font: FontData,
    /// Size of the font in pixels per em.
    font_size: f32,
    /// Synthetic embolden settings.
    font_embolden: FontEmbolden,
    /// Global transform.
    transform: Affine,
    /// The paint of the glyphs, relative to `transform`.
    paint: PaintRef<'a>,
    /// Per-glyph transform. Use [`Affine::skew`] with horizontal-skew only to simulate italic
    /// text.
    glyph_transform: Option<Affine>,
    /// Normalized variation coordinates for variable fonts.
    normalized_coords: &'a [skrifa::instance::NormalizedCoord],
    /// Controls whether font hinting is enabled.
    hint: bool,
    /// Supplies the images of PNG bitmap glyphs.
    bitmap_provider: Option<BitmapProviderRef<'a>>,
}

struct PreparedGlyphRun<'a> {
    /// The underlying font data.
    font: FontData,
    /// Basic metadata about the underlying font.
    font_info: FontInfo,
    // The fact that we store `run_size` and `glyph_transform` here, as well
    // as having more transforms and an effective font size inside of the `draw_props` field is pretty
    // confusing, so here is a brief explanation:
    // Basically, the reason why we need both `run_size` and `glyph_transform` here is that
    // we need to store some of the original metadata in scene space for certain functionality
    // (for example handling of underlines).
    /// The original run size supplied by the caller.
    run_size: f32,
    /// Synthetic embolden settings.
    font_embolden: FontEmbolden,
    /// The original per-glyph transform supplied by the caller.
    glyph_transform: Option<Affine>,
    // Continuing the above comment, the problem is that we also need to precalculate data
    // that is needed specifically for glyph rendering. This includes:
    // 1) We need to concatenate run transform and glyph transform to compute the final transform
    // for the glyph outline.
    // 2) Whenever possible, we need to try to _absorb_ the font size into the draw transform,
    // such that we can just use the font size to uniquely identify a glyph cache hit (for example,
    // if we draw a glyph at font size 12 with scale 2, it's the same as drawing the glyph at font size 24).
    // While it would make things easier to just use the cache key in the transform and accept less
    // caching potential for easier code, we would still need scaling absorption to implement proper
    // hinting. Hence, it makes sense to just generalize the whole absorption procedure.
    // In any case, since we do scaling absorption, we cannot use `run_size`, `GlyphRun::transform` and
    // `glyph_transform` for glyph drawing purposes anymore. In particular, it can easily happen
    // that
    // 1) `run_size` != `draw_props.font_size`
    // 2) `run_transform` * `glyph_transform` != `draw_props.effective_transform`.
    // Therefore, we need to track a separate set of fields for glyph-drawing operations.
    /// Properties for turning glyph-local positions into final draw transforms.
    draw_props: DrawProps,
    /// The transform of the run.
    transform: Affine,
    /// The paint of the run.
    paint: PaintRef<'a>,
    normalized_coords: &'a [skrifa::instance::NormalizedCoord],
    hinting_instance: Option<&'a HintingInstance>,
    bitmap_provider: Option<BitmapProviderRef<'a>>,
}

/// Properties for easily calculating the transform of a positioned glyph.
#[derive(Clone, Copy, Debug)]
struct DrawProps {
    // Why do we need two separate transforms? Fundamentally, the problem is that the order
    // of application should be:
    // `run_transform` * `glyph_position` * `font_size` * `glyph_transform`.
    // As part of absorption, we are only left with a potentially new `font_size` and a merged
    // `effective_transform`. However, the translation that results form `glyph_position` logically
    // needs to be applied after `run_transform` but before `glyph_transform`.
    // Therefore, we need to store two separate transforms: One that is used only to transform
    // the original glyph position, and another one that is used to actually transform the glyph
    // outlines.
    /// A positioning transform for the glyph.
    positioning_transform: Affine,
    /// A transform to apply to the glyph after positioning.
    effective_transform: Affine,
    /// The actual font size that should be assumed for drawing and caching
    /// purposes.
    font_size: f32,
}

impl DrawProps {
    #[inline]
    fn positioned_transform(self, glyph: Glyph) -> Affine {
        // First, determine the "coarse" location of the glyph by applying the scaling/skewing
        // of the original run transform to the glyph position. Note that `positioning_transform`
        // has a translation factor of zero (since it has been absorbed into `effective_transform`), so
        // only the skewing and scaling factors are relevant.
        let translation = self.positioning_transform * Point::new(glyph.x as f64, glyph.y as f64);

        // Now, apply the final draw transform on top of that, which will also consider
        // the original glyph transform.
        Affine::translate(translation.to_vec2()) * self.effective_transform
    }
}

impl Debug for PreparedGlyphRun<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        // HintingInstance doesn't implement Debug so we have to do this manually :(
        f.debug_struct("PreparedGlyphRun")
            .field("font", &self.font)
            .field("font_info", &self.font_info)
            .field("run_size", &self.run_size)
            .field("font_embolden", &self.font_embolden)
            .field("glyph_transform", &self.glyph_transform)
            .field("transforms", &self.draw_props)
            .field("normalized_coords", &self.normalized_coords)
            .finish()
    }
}

/// Prepare a glyph run for rendering.
fn prepare_glyph_run<'a>(run: GlyphRun<'a>, hint_cache: &'a mut HintCache) -> PreparedGlyphRun<'a> {
    let full_transform = run.transform * run.glyph_transform.unwrap_or(Affine::IDENTITY);
    let [_, _, t_c, t_d, t_e, t_f] = full_transform.as_coeffs();

    /// The mode that should be used to handle transforms.
    #[derive(Clone, Copy, Debug)]
    enum PreparedGlyphRunMode {
        /// No absorption has happened, the font size stays the same and the effective transform
        /// is simply the concatenation of run transform and glyph transform.
        ///
        /// No hinting should be applied.
        Direct,
        /// The scaling factor has been absorbed, and hinting should be applied.
        AbsorbScaleUnhinted,
        /// The scaling factor has been absorbed, but not hinting should be applied.
        AbsorbScaleHinted,
    }

    let mode = if !run.hint {
        // TODO: We could explore generalizing this by decomposing the transform, such that
        // we always absorb it, even if there is a skewing factor in the transform. This won't
        // automatically make them eligible for caching because any skewing factor is currently
        // rejected for caching, but it might make the code a bit more consistent.
        if full_transform.is_positive_uniform_scale_without_skew() {
            PreparedGlyphRunMode::AbsorbScaleUnhinted
        } else {
            PreparedGlyphRunMode::Direct
        }
    } else {
        // We perform vertical-only hinting.
        //
        // Hinting doesn't make sense if we later scale the glyphs via some transform. So, similarly to
        // normal glyph runs, we try to extract the scale. As is currently done for unhinted glyph runs, we
        // also expect the scale to be uniform: Simply using the vertical scale as font
        // size and then transforming by the relative horizontal scale can cause, e.g., overlapping
        // glyphs. Note that this extracted scale should be later applied to the glyph's position.
        //
        // As the hinting is vertical-only, we can handle horizontal skew, but not vertical skew or
        // rotations.
        if full_transform.is_positive_uniform_scale_without_vertical_skew() {
            PreparedGlyphRunMode::AbsorbScaleHinted
        } else {
            PreparedGlyphRunMode::Direct
        }
    };

    let (effective_transform, draw_font_size, hinting_instance) = match mode {
        PreparedGlyphRunMode::Direct => (full_transform, run.font_size, None),
        PreparedGlyphRunMode::AbsorbScaleUnhinted => (
            Affine::new([1., 0., 0., 1., t_e, t_f]),
            run.font_size * t_d as f32,
            None,
        ),
        PreparedGlyphRunMode::AbsorbScaleHinted => {
            let vertical_font_size = run.font_size * t_d as f32;
            let font_ref = run.font.as_skrifa();
            let outlines = font_ref.outline_glyphs();
            let hinting_instance = hint_cache.get(&HintKey {
                font_id: run.font.data.id(),
                font_index: run.font.index,
                outlines: &outlines,
                size: vertical_font_size,
                coords: run.normalized_coords,
            });

            (
                // The scale has been absorbed into the font size, so we need to remove it from the skew
                // coefficient (t_c) as well. Otherwise the skew would be applied twice: once via the
                // larger outline, once via the transform. The translation (t_e, t_f) stays as-is since
                // it positions the run in scene coordinates.
                Affine::new([1., 0., t_c / t_d, 1., t_e, t_f]),
                vertical_font_size,
                hinting_instance,
            )
        }
    };

    let upem = run
        .font
        .as_skrifa()
        .head()
        .map(|h| h.units_per_em())
        .unwrap()
        .into();
    let font_info = FontInfo {
        id: run.font.data.id(),
        index: run.font.index,
        upem,
    };

    PreparedGlyphRun {
        font: run.font,
        font_info,
        run_size: run.font_size,
        font_embolden: run.font_embolden,
        glyph_transform: run.glyph_transform,
        draw_props: DrawProps {
            positioning_transform: run
                .transform
                // Translation factor is already considered in `effective_transform`, so we need to remove
                // it here.
                .with_translation(Vec2::ZERO),
            effective_transform,
            font_size: draw_font_size,
        },
        transform: run.transform,
        paint: run.paint,
        normalized_coords: run.normalized_coords,
        hinting_instance,
        bitmap_provider: run.bitmap_provider,
    }
}

// TODO: Although these are sane defaults, we might want to make them
// configurable.
const HINTING_OPTIONS: HintingOptions = HintingOptions {
    engine: skrifa::outline::Engine::AutoFallback,
    target: skrifa::outline::Target::Smooth {
        mode: skrifa::outline::SmoothMode::Lcd,
        symmetric_rendering: false,
        preserve_linear_metrics: true,
    },
};

#[derive(Clone, Default)]
pub(crate) struct OutlinePath {
    pub(crate) path: BezPath,
}

impl OutlinePath {
    pub(crate) fn new() -> Self {
        Self {
            path: BezPath::new(),
        }
    }

    pub(crate) fn reuse(&mut self) {
        self.path.truncate(0);
    }
}

// Note that we flip the y-axis to match our coordinate system.
impl OutlinePen for OutlinePath {
    #[inline]
    fn move_to(&mut self, x: f32, y: f32) {
        self.path.move_to((x, y));
    }

    #[inline]
    fn line_to(&mut self, x: f32, y: f32) {
        self.path.line_to((x, y));
    }

    #[inline]
    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.path.curve_to((cx0, cy0), (cx1, cy1), (x, y));
    }

    #[inline]
    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        self.path.quad_to((cx, cy), (x, y));
    }

    #[inline]
    fn close(&mut self) {
        self.path.close_path();
    }
}

/// A normalized variation coordinate (for variable fonts) in 2.14 fixed point format.
///
/// In most cases, this can be [cast](bytemuck::cast_slice) from the
/// normalised coords provided by your text layout library.
///
/// Equivalent to [`skrifa::instance::NormalizedCoord`], but defined
/// in Glifo so that Skrifa is not part of Glifo's public API.
/// This allows Glifo to update its Skrifa in a patch release, and limits
/// the need for updates only to align Skrifa versions.
pub type NormalizedCoord = i16;

#[derive(Copy, Clone, PartialEq, Eq, Hash, Default, Debug)]
struct OutlineKey {
    font_id: u64,
    font_index: u32,
    glyph_id: u32,
    size_bits: u32,
    embolden_x_bits: u32,
    embolden_y_bits: u32,
    embolden_join_bits: u8,
    embolden_miter_limit_bits: u32,
    embolden_tolerance_bits: u32,
    hint: bool,
}

#[inline(always)]
fn join_bits(join: Join) -> u8 {
    match join {
        Join::Bevel => 0,
        Join::Miter => 1,
        Join::Round => 2,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Cache keys intentionally store embolden parameters at f32 precision."
)]
#[inline(always)]
fn f32_bits(value: f64) -> u32 {
    (value as f32).to_bits()
}

struct OutlineEntry {
    path: Arc<BezPath>,
    bbox: Rect,
    serial: u32,
}

impl OutlineEntry {
    fn new(path: Arc<BezPath>, bbox: Rect, serial: u32) -> Self {
        Self { path, bbox, serial }
    }

    /// Takes the inner `BezPath` out of this entry if the `Arc` is uniquely owned.
    fn take_path(&mut self) -> Option<OutlinePath> {
        let arc = core::mem::replace(&mut self.path, Arc::new(BezPath::new()));
        Arc::try_unwrap(arc).ok().map(|path| OutlinePath { path })
    }
}

/// A cached outline glyph path with its precise bounding box.
pub(crate) struct CachedOutline<'a> {
    pub(crate) path: &'a Arc<BezPath>,
    pub(crate) bbox: Rect,
}

/// Caches glyph outlines for reuse.
/// Heavily inspired by `vello_encoding::glyph_cache`.
#[derive(Default)]
pub struct OutlineCache {
    free_list: Vec<OutlinePath>,
    static_map: HashMap<OutlineKey, OutlineEntry>,
    variable_map: HashMap<VarKey, HashMap<OutlineKey, OutlineEntry>>,
    cached_count: usize,
    serial: u32,
    last_prune_serial: u32,
}

impl Debug for OutlineCache {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("OutlineCache")
            .field("free_list", &self.free_list.len())
            .field("static_map", &self.static_map.len())
            .field("variable_map", &self.variable_map.len())
            .field("cached_count", &self.cached_count)
            .field("serial", &self.serial)
            .field("last_prune_serial", &self.last_prune_serial)
            .finish()
    }
}

impl OutlineCache {
    /// Maintains the outline cache by evicting unused cache entries.
    ///
    /// Should be called once per scene rendering.
    pub fn maintain(&mut self) {
        // Maximum number of full renders where we'll retain an unused glyph
        const MAX_ENTRY_AGE: u32 = 64;
        // Maximum number of full renders before we force a prune
        const PRUNE_FREQUENCY: u32 = 64;
        // Always prune if the cached count is greater than this value
        const CACHED_COUNT_THRESHOLD: usize = 256;
        // Number of encoding buffers we'll keep on the free list
        const MAX_FREE_LIST_SIZE: usize = 128;

        let free_list = &mut self.free_list;
        let serial = self.serial;
        self.serial += 1;
        // Don't iterate over the whole cache every frame
        if serial - self.last_prune_serial < PRUNE_FREQUENCY
            && self.cached_count < CACHED_COUNT_THRESHOLD
        {
            return;
        }
        self.last_prune_serial = serial;
        self.static_map.retain(|_, entry| {
            if serial - entry.serial > MAX_ENTRY_AGE {
                if free_list.len() < MAX_FREE_LIST_SIZE {
                    // Try to recover the inner BezPath for reuse as a drawing buffer.
                    // This succeeds when the Arc has no other owners (refcount == 1).
                    if let Some(path) = entry.take_path() {
                        free_list.push(path);
                    }
                }
                self.cached_count -= 1;
                false
            } else {
                true
            }
        });
        self.variable_map.retain(|_, map| {
            map.retain(|_, entry| {
                if serial - entry.serial > MAX_ENTRY_AGE {
                    if free_list.len() < MAX_FREE_LIST_SIZE
                        && let Some(path) = entry.take_path()
                    {
                        free_list.push(path);
                    }
                    self.cached_count -= 1;
                    false
                } else {
                    true
                }
            });
            !map.is_empty()
        });
    }

    /// Clears the outline cache.
    pub fn clear(&mut self) {
        self.free_list.clear();
        self.static_map.clear();
        self.variable_map.clear();
        self.cached_count = 0;
        self.serial = 0;
        self.last_prune_serial = 0;
    }
}

pub(crate) struct OutlineCacheSession<'a> {
    map: &'a mut HashMap<OutlineKey, OutlineEntry>,
    free_list: &'a mut Vec<OutlinePath>,
    serial: u32,
    cached_count: &'a mut usize,
}

impl<'a> OutlineCacheSession<'a> {
    fn new(outline_cache: &'a mut OutlineCache, var_key: VarLookupKey<'_>) -> Self {
        let map = if var_key.coords().is_empty() {
            &mut outline_cache.static_map
        } else {
            match outline_cache
                .variable_map
                .raw_entry_mut()
                .from_key(&var_key)
            {
                RawEntryMut::Occupied(entry) => entry.into_mut(),
                RawEntryMut::Vacant(entry) => entry.insert(var_key.into(), HashMap::new()).1,
            }
        };
        Self {
            map,
            free_list: &mut outline_cache.free_list,
            serial: outline_cache.serial,
            cached_count: &mut outline_cache.cached_count,
        }
    }

    pub(crate) fn get_or_insert(
        &mut self,
        glyph_id: u32,
        font_info: FontInfo,
        size: f32,
        embolden: FontEmbolden,
        var_key: VarLookupKey<'_>,
        outline_glyph: &skrifa::outline::OutlineGlyph<'_>,
        hinting_instance: Option<&HintingInstance>,
    ) -> CachedOutline<'_> {
        let key = OutlineKey {
            glyph_id,
            font_id: font_info.id,
            font_index: font_info.index,
            size_bits: size.to_bits(),
            embolden_x_bits: f32_bits(embolden.amount.xx),
            embolden_y_bits: f32_bits(embolden.amount.yy),
            embolden_join_bits: join_bits(embolden.join),
            embolden_miter_limit_bits: f32_bits(embolden.miter_limit),
            embolden_tolerance_bits: f32_bits(embolden.tolerance),
            hint: hinting_instance.is_some(),
        };

        match self.map.entry(key) {
            Entry::Occupied(mut entry) => {
                entry.get_mut().serial = self.serial;
                let entry = entry.into_mut();
                CachedOutline {
                    path: &entry.path,
                    bbox: entry.bbox,
                }
            }
            Entry::Vacant(entry) => {
                // Pop a drawing buffer from the free list (or create a new one).
                let mut drawing_buf = self.free_list.pop().unwrap_or_default();

                let draw_settings = if let Some(hinting_instance) = hinting_instance {
                    DrawSettings::hinted(hinting_instance, false)
                } else {
                    DrawSettings::unhinted(Size::new(size), var_key.coords())
                };

                drawing_buf.reuse();
                outline_glyph.draw(draw_settings, &mut drawing_buf).unwrap();
                if embolden.amount != Diagonal2::new(0.0, 0.0) {
                    drawing_buf.path = kurbo::expand_path(
                        &drawing_buf.path,
                        embolden.amount,
                        embolden.join,
                        embolden.miter_limit,
                        embolden.tolerance,
                    );
                }

                let bbox = drawing_buf.path.bounding_box();
                let entry = entry.insert(OutlineEntry::new(
                    Arc::new(drawing_buf.path),
                    bbox,
                    self.serial,
                ));
                *self.cached_count += 1;
                CachedOutline {
                    path: &entry.path,
                    bbox: entry.bbox,
                }
            }
        }
    }
}

/// Key for variable font caches.
type VarKey = SmallVec<[skrifa::instance::NormalizedCoord; 4]>;

/// Lookup key for variable font caches.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct VarLookupKey<'a>(&'a [skrifa::instance::NormalizedCoord]);

impl<'a> VarLookupKey<'a> {
    pub(crate) fn new(coords: &'a [skrifa::instance::NormalizedCoord]) -> Self {
        Self(coords)
    }

    fn coords(self) -> &'a [skrifa::instance::NormalizedCoord] {
        self.0
    }
}

impl Equivalent<VarKey> for VarLookupKey<'_> {
    fn equivalent(&self, other: &VarKey) -> bool {
        self.0 == other.as_slice()
    }
}

impl From<VarLookupKey<'_>> for VarKey {
    fn from(key: VarLookupKey<'_>) -> Self {
        Self::from_slice(key.0)
    }
}

/// Configuration for [`HintCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HintCacheConfig {
    /// Maximum number of hinting instances kept for each outline format.
    ///
    /// An instance covers one combination of font, size, and variation
    /// coordinates. Set this above the number of combinations a frame draws:
    /// with fewer slots, the LRU order evicts each instance just before it is
    /// needed again, so every hinted run rebuilds its instance, which costs
    /// tens of microseconds. Instances are looked up with a linear search,
    /// and each retains up to a few kilobytes until evicted or cleared.
    ///
    /// Defaults to 16. Values below 1 are treated as 1.
    pub max_instances: usize,
}

impl Default for HintCacheConfig {
    fn default() -> Self {
        Self { max_instances: 16 }
    }
}

/// Hint key for hinting instances.
#[derive(Debug)]
pub struct HintKey<'a> {
    font_id: u64,
    font_index: u32,
    outlines: &'a OutlineGlyphCollection<'a>,
    size: f32,
    coords: &'a [skrifa::instance::NormalizedCoord],
}

impl HintKey<'_> {
    fn instance(&self) -> Option<HintingInstance> {
        HintingInstance::new(
            self.outlines,
            Size::new(self.size),
            self.coords,
            HINTING_OPTIONS,
        )
        .ok()
    }
}

/// LRU cache for hinting instances.
///
/// Heavily inspired by `vello_encoding::glyph_cache`.
#[derive(Default)]
pub struct HintCache {
    // Split caches for glyf/cff because the instance type can reuse
    // internal memory when reconfigured for the same format.
    glyf_entries: Vec<HintEntry>,
    cff_entries: Vec<HintEntry>,
    varc_entries: Vec<HintEntry>,
    serial: u64,
    config: HintCacheConfig,
}

impl Debug for HintCache {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HintCache")
            .field("config", &self.config)
            .field("glyf_entries", &self.glyf_entries.len())
            .field("cff_entries", &self.cff_entries.len())
            .field("varc_entries", &self.varc_entries.len())
            .field("serial", &self.serial)
            .finish()
    }
}

impl HintCache {
    /// Creates an empty hint cache with the given configuration.
    pub fn with_config(config: HintCacheConfig) -> Self {
        Self {
            config: HintCacheConfig {
                max_instances: config.max_instances.max(1),
            },
            ..Self::default()
        }
    }

    /// Returns the configuration of this cache.
    pub fn config(&self) -> &HintCacheConfig {
        &self.config
    }

    /// Gets a hinting instance for the given key.
    pub fn get(&mut self, key: &HintKey<'_>) -> Option<&HintingInstance> {
        let entries = match key.outlines.format()? {
            OutlineGlyphFormat::Glyf => &mut self.glyf_entries,
            OutlineGlyphFormat::Cff | OutlineGlyphFormat::Cff2 => &mut self.cff_entries,
            OutlineGlyphFormat::Varc => &mut self.varc_entries,
        };
        let (entry_ix, is_current) = find_hint_entry(entries, key, self.config.max_instances)?;
        let entry = entries.get_mut(entry_ix)?;
        self.serial += 1;
        entry.serial = self.serial;
        if !is_current {
            entry.font_id = key.font_id;
            entry.font_index = key.font_index;
            entry
                .instance
                .reconfigure(
                    key.outlines,
                    Size::new(key.size),
                    key.coords,
                    HINTING_OPTIONS,
                )
                .ok()?;
        }
        Some(&entry.instance)
    }

    /// Clears the hint cache.
    pub fn clear(&mut self) {
        self.glyf_entries.clear();
        self.cff_entries.clear();
        self.varc_entries.clear();
        self.serial = 0;
    }
}

struct HintEntry {
    font_id: u64,
    font_index: u32,
    instance: HintingInstance,
    serial: u64,
}

fn find_hint_entry(
    entries: &mut Vec<HintEntry>,
    key: &HintKey<'_>,
    max_instances: usize,
) -> Option<(usize, bool)> {
    let mut found_serial = u64::MAX;
    let mut found_index = 0;
    for (ix, entry) in entries.iter().enumerate() {
        if entry.font_id == key.font_id
            && entry.font_index == key.font_index
            && entry.instance.size() == Size::new(key.size)
            && entry.instance.location().coords() == key.coords
        {
            return Some((ix, true));
        }
        if entry.serial < found_serial {
            found_serial = entry.serial;
            found_index = ix;
        }
    }
    if entries.len() < max_instances {
        let instance = key.instance()?;
        let ix = entries.len();
        entries.push(HintEntry {
            font_id: key.font_id,
            font_index: key.font_index,
            instance,
            // This should be updated by the caller.
            serial: 0,
        });
        Some((ix, true))
    } else {
        Some((found_index, false))
    }
}

fn x_y_advances(transform: &Affine) -> (Vec2, Vec2) {
    let scale_skew_transform = {
        let c = transform.as_coeffs();
        Affine::new([c[0], c[1], c[2], c[3], 0.0, 0.0])
    };

    let x_advance = scale_skew_transform * Point::new(1.0, 0.0);
    let y_advance = scale_skew_transform * Point::new(0.0, 1.0);

    (
        Vec2::new(x_advance.x, x_advance.y),
        Vec2::new(y_advance.x, y_advance.y),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atlas::AtlasConfig;
    use crate::interface::{DrawSink, GlyphRenderer};
    use crate::peniko::BlendMode;
    use crate::peniko::Blob;
    use alloc::sync::Arc;
    use core::cell::{Cell, RefCell};
    use vello_common::draw::{Clip, DrawShape, StrokeDraw};
    use vello_common::paint::{BrushRef, ImageId, ImageSource};

    const _NORMALISED_COORD_SIZE_MATCHES: () =
        assert!(size_of::<skrifa::instance::NormalizedCoord>() == size_of::<NormalizedCoord>());

    const ROBOTO_FONT: &[u8] = include_bytes!("../../assets/roboto/Roboto-Regular.ttf");
    const NOTO_COLR_FONT: &[u8] =
        include_bytes!("../../assets/noto_color_emoji/NotoColorEmoji-Subset.ttf");
    const NOTO_CBTF_FONT: &[u8] =
        include_bytes!("../../assets/noto_color_emoji/NotoColorEmoji-CBTF-Subset.ttf");
    const SBIX_FONT: &[u8] = include_bytes!("../../assets/sbix/sbix.ttf");

    #[derive(Clone, Copy)]
    enum TestGlyphKind {
        Outline,
        Colr,
        #[cfg(feature = "png")]
        Bitmap,
    }

    /// Draws nothing, but records where rectangles (and so bitmap glyphs) are filled, and with
    /// which pixmaps.
    #[derive(Default)]
    struct TestRenderer {
        filled_rects: Vec<(Affine, Rect)>,
        painted_pixmaps: Vec<Arc<Pixmap>>,
    }

    struct TestResources {
        renderer: TestRenderer,
        prep_cache: GlyphPrepCache,
        glyph_atlas: GlyphAtlas,
        image_cache: ImageCache,
    }

    impl Default for TestResources {
        fn default() -> Self {
            Self {
                renderer: TestRenderer::default(),
                prep_cache: GlyphPrepCache::default(),
                glyph_atlas: GlyphAtlas::default(),
                image_cache: ImageCache::new_with_config(AtlasConfig {
                    atlas_size: (512, 512),
                    ..AtlasConfig::default()
                }),
            }
        }
    }

    impl DrawSink for TestRenderer {
        fn fill(&mut self, draw: FillDraw<'_>) {
            let DrawShape::Rect(rect) = draw.shape else {
                return;
            };
            self.filled_rects.push((draw.transform, rect));
            if let BrushRef::Image(image) = draw.paint.brush
                && let ImageSource::Pixmap(pixmap) = &image.image.image
            {
                self.painted_pixmaps.push(pixmap.clone());
            }
        }

        fn push_clip_layer(&mut self, _clip: Clip<'_>, _transform: Affine) {}

        fn push_blend_layer(&mut self, _blend_mode: BlendMode) {}

        fn pop_layer(&mut self) {}

        fn width(&self) -> u16 {
            512
        }

        fn height(&self) -> u16 {
            512
        }
    }

    impl GlyphRenderer for TestRenderer {
        fn stroke(&mut self, _draw: StrokeDraw<'_>) {}

        fn atlas_image_source(&self, atlas_slot: &AtlasSlot) -> ImageSource {
            ImageSource::Atlas(ImageId::new(atlas_slot.page_index))
        }

        fn atlas_paint_transform(&self, atlas_slot: &AtlasSlot) -> Affine {
            Affine::translate((-(atlas_slot.x as f64), -(atlas_slot.y as f64)))
        }
    }

    fn test_font(kind: TestGlyphKind) -> FontData {
        let bytes = match kind {
            TestGlyphKind::Outline => ROBOTO_FONT,
            TestGlyphKind::Colr => NOTO_COLR_FONT,
            #[cfg(feature = "png")]
            TestGlyphKind::Bitmap => NOTO_CBTF_FONT,
        };
        FontData::new(Blob::new(Arc::new(bytes)), 0)
    }

    fn test_glyph(font: &FontData, kind: TestGlyphKind) -> Glyph {
        let ch = match kind {
            TestGlyphKind::Outline => 'H',
            TestGlyphKind::Colr => '✅',
            #[cfg(feature = "png")]
            TestGlyphKind::Bitmap => '✅',
        };
        let glyph_id = font.as_skrifa().charmap().map(ch).unwrap();
        Glyph {
            id: glyph_id.to_u32(),
            x: 0.0,
            y: 0.0,
        }
    }

    fn draw_test_glyph(
        font: &FontData,
        glyph: Glyph,
        atlas_cache_enabled: bool,
        style: Style,
        resources: &mut TestResources,
    ) {
        let result = try_draw_test_glyph(font, glyph, atlas_cache_enabled, style, resources, None);
        assert_eq!(result, Ok(()));
    }

    fn try_draw_test_glyph(
        font: &FontData,
        glyph: Glyph,
        atlas_cache_enabled: bool,
        style: Style,
        resources: &mut TestResources,
        bitmap_provider: Option<&dyn BitmapGlyphProvider>,
    ) -> Result<(), GlyphRenderError> {
        try_draw_test_glyph_with(
            font,
            glyph,
            20.0,
            Affine::translate((0.0, 20.0)),
            atlas_cache_enabled,
            style,
            resources,
            bitmap_provider,
        )
    }

    fn try_draw_test_glyph_with(
        font: &FontData,
        glyph: Glyph,
        font_size: f32,
        transform: Affine,
        atlas_cache_enabled: bool,
        style: Style,
        resources: &mut TestResources,
        bitmap_provider: Option<&dyn BitmapGlyphProvider>,
    ) -> Result<(), GlyphRenderError> {
        let atlas_cacher = if atlas_cache_enabled {
            AtlasCacher::Enabled(&mut resources.glyph_atlas, &mut resources.image_cache)
        } else {
            AtlasCacher::Disabled
        };

        let mut run = GlyphRun {
            font: font.clone(),
            font_size,
            font_embolden: FontEmbolden::default(),
            transform,
            paint: PaintRef::default(),
            glyph_transform: None,
            normalized_coords: &[],
            hint: false,
            bitmap_provider: bitmap_provider.map(BitmapProviderRef),
        }
        .build(
            core::iter::once(glyph),
            resources.prep_cache.as_mut(),
            atlas_cacher,
        );

        match style {
            Style::Fill => run.fill_glyphs(&mut resources.renderer),
            Style::Stroke => run.stroke_glyphs(&kurbo::Stroke::default(), &mut resources.renderer),
        }
    }

    fn ensure_cache(kind: TestGlyphKind, style: Style) {
        let font = test_font(kind);
        let glyph = test_glyph(&font, kind);
        let mut resources = TestResources::default();

        draw_test_glyph(&font, glyph, true, style, &mut resources);

        assert_eq!(resources.glyph_atlas.len(), 1);
        assert_eq!(resources.glyph_atlas.cache_hits(), 0);
        // Note that we are checking > 0 instead of == 1 here because
        // COLR actually has slightly different cache access behavior than
        // normal outlines (we first perform a speculative check for normal outlines
        // and then get a second cache miss for the actual COLR glyph).
        assert!(resources.glyph_atlas.cache_misses() > 0);

        draw_test_glyph(&font, glyph, true, style, &mut resources);

        assert_eq!(resources.glyph_atlas.len(), 1);
        assert_eq!(resources.glyph_atlas.cache_hits(), 1);
        assert!(resources.glyph_atlas.cache_misses() > 0);
    }

    fn ensure_no_cache(kind: TestGlyphKind, style: Style, atlas_cache_enabled: bool) {
        let font = test_font(kind);
        let glyph = test_glyph(&font, kind);
        let mut resources = TestResources::default();

        draw_test_glyph(&font, glyph, atlas_cache_enabled, style, &mut resources);

        assert_eq!(resources.glyph_atlas.len(), 0);
        assert_eq!(resources.glyph_atlas.cache_hits(), 0);
        assert_eq!(resources.glyph_atlas.cache_misses(), 0);

        draw_test_glyph(&font, glyph, atlas_cache_enabled, style, &mut resources);

        assert_eq!(resources.glyph_atlas.len(), 0);
        assert_eq!(resources.glyph_atlas.cache_hits(), 0);
        assert_eq!(resources.glyph_atlas.cache_misses(), 0);
    }

    #[test]
    fn outline_glyph_is_cached_when_atlas_cache_is_enabled() {
        ensure_cache(TestGlyphKind::Outline, Style::Fill);
    }

    #[test]
    fn outline_glyph_is_not_cached_when_atlas_cache_is_disabled() {
        ensure_no_cache(TestGlyphKind::Outline, Style::Fill, false);
    }

    #[test]
    fn empty_outline_glyph_is_supported() {
        let font = test_font(TestGlyphKind::Outline);
        let glyph_id = font.as_skrifa().charmap().map(' ').unwrap();
        let glyph = Glyph {
            id: glyph_id.to_u32(),
            x: 0.0,
            y: 0.0,
        };
        let mut resources = TestResources::default();

        draw_test_glyph(&font, glyph, false, Style::Fill, &mut resources);
    }

    // This might change in the future, but for now they are not cached.
    #[test]
    fn stroked_outline_glyph_is_not_cached_when_atlas_cache_is_enabled() {
        ensure_no_cache(TestGlyphKind::Outline, Style::Stroke, true);
    }

    #[test]
    fn stroked_outline_glyph_is_not_cached_when_atlas_cache_is_disabled() {
        ensure_no_cache(TestGlyphKind::Outline, Style::Stroke, false);
    }

    #[test]
    fn colr_glyph_is_cached_when_atlas_cache_is_enabled() {
        ensure_cache(TestGlyphKind::Colr, Style::Fill);
    }

    #[test]
    fn colr_glyph_is_not_cached_when_atlas_cache_is_disabled() {
        ensure_no_cache(TestGlyphKind::Colr, Style::Fill, false);
    }

    #[cfg(feature = "png")]
    #[test]
    fn bitmap_glyph_is_cached_when_atlas_cache_is_enabled() {
        ensure_cache(TestGlyphKind::Bitmap, Style::Fill);
    }

    #[cfg(feature = "png")]
    #[test]
    fn bitmap_glyph_is_not_cached_when_atlas_cache_is_disabled() {
        ensure_no_cache(TestGlyphKind::Bitmap, Style::Fill, false);
    }

    // `sbix` bitmaps are placed from their bottom-left corner, so this needs the image height
    // even when the glyph comes from the atlas.
    #[cfg(feature = "png")]
    #[test]
    fn cached_bitmap_glyph_is_placed_like_an_uncached_one() {
        let font = FontData::new(Blob::new(Arc::new(SBIX_FONT)), 0);
        let glyph = Glyph {
            id: font.as_skrifa().charmap().map('A').unwrap().to_u32(),
            x: 0.0,
            y: 0.0,
        };
        let mut resources = TestResources::default();

        draw_test_glyph(&font, glyph, false, Style::Fill, &mut resources);
        draw_test_glyph(&font, glyph, true, Style::Fill, &mut resources);
        draw_test_glyph(&font, glyph, true, Style::Fill, &mut resources);

        assert_eq!(resources.glyph_atlas.cache_hits(), 1);
        let [uncached, inserted, cached] = resources.renderer.filled_rects[..] else {
            panic!("expected one filled rectangle per draw");
        };
        assert_eq!(inserted, uncached);
        assert_eq!(cached, uncached);
    }

    fn sbix_font_and_glyph() -> (FontData, Glyph) {
        let font = FontData::new(Blob::new(Arc::new(SBIX_FONT)), 0);
        let glyph = Glyph {
            id: font.as_skrifa().charmap().map('A').unwrap().to_u32(),
            x: 0.0,
            y: 0.0,
        };
        (font, glyph)
    }

    /// Returns a transparent image with the size of the PNG image.
    fn blank_image_for_png(png_data: &[u8]) -> Arc<Pixmap> {
        let read_u16 = |offset: usize| u16::from_be_bytes([png_data[offset], png_data[offset + 1]]);
        // The width and height are big-endian `u32`s at offsets 16 and 20 of the `IHDR` chunk.
        Arc::new(Pixmap::new(read_u16(18), read_u16(22)))
    }

    #[test]
    fn png_bitmap_glyph_is_drawn_from_provided_image() {
        let (font, glyph) = sbix_font_and_glyph();
        let strike = font
            .as_skrifa()
            .bitmap_strikes()
            .glyph_for_size(Size::new(20.0), GlyphId::new(glyph.id))
            .unwrap();

        for style in [Style::Fill, Style::Stroke] {
            let provided = RefCell::new(Vec::new());
            let provider = |request: &BitmapGlyphRequest<'_>| {
                let image = blank_image_for_png(request.png_data);
                provided
                    .borrow_mut()
                    .push((request.key, Arc::clone(&image)));
                BitmapGlyphImage::Ready(image)
            };
            let mut resources = TestResources::default();

            let result =
                try_draw_test_glyph(&font, glyph, false, style, &mut resources, Some(&provider));

            assert_eq!(result, Ok(()));
            let [(key, ref image)] = provided.borrow()[..] else {
                panic!("expected one request");
            };
            assert_eq!(
                key,
                BitmapGlyphKey {
                    font_id: font.data.id(),
                    font_index: 0,
                    glyph_id: glyph.id,
                    ppem: strike.ppem_y as u16,
                }
            );
            let [ref painted] = resources.renderer.painted_pixmaps[..] else {
                panic!("expected one painted pixmap");
            };
            assert!(Arc::ptr_eq(painted, image));
        }
    }

    #[test]
    fn provided_image_is_not_requested_again_once_in_atlas() {
        let (font, glyph) = sbix_font_and_glyph();
        let requests = Cell::new(0);
        let provider = |request: &BitmapGlyphRequest<'_>| {
            requests.set(requests.get() + 1);
            BitmapGlyphImage::Ready(blank_image_for_png(request.png_data))
        };
        let mut resources = TestResources::default();

        for _ in 0..2 {
            let result = try_draw_test_glyph(
                &font,
                glyph,
                true,
                Style::Fill,
                &mut resources,
                Some(&provider),
            );
            assert_eq!(result, Ok(()));
        }

        assert_eq!(requests.get(), 1);
        assert_eq!(resources.glyph_atlas.cache_hits(), 1);
        assert_eq!(resources.glyph_atlas.drain_pending_uploads().count(), 1);
    }

    #[test]
    fn bitmap_glyph_image_is_requested_once_under_any_transform_and_size() {
        let (font, glyph) = sbix_font_and_glyph();
        let requests = Cell::new(0);
        let provider = |request: &BitmapGlyphRequest<'_>| {
            requests.set(requests.get() + 1);
            BitmapGlyphImage::Ready(blank_image_for_png(request.png_data))
        };
        let mut resources = TestResources::default();

        // Every run selects the font's 128 px strike. None of them can put the glyph in the atlas,
        // so each draws it as a pixmap, from the image kept since the first draw.
        for (font_size, transform) in [
            (100.0, Affine::rotate(0.3)),
            (100.0, Affine::skew(-0.35, 0.0)),
            (100.0, Affine::scale_non_uniform(-1.0, 1.0)),
            (100.0, Affine::scale_non_uniform(1.0, -1.0)),
            (150.0, Affine::IDENTITY),
        ] {
            let result = try_draw_test_glyph_with(
                &font,
                glyph,
                font_size,
                Affine::translate((0.0, 20.0)) * transform,
                true,
                Style::Fill,
                &mut resources,
                Some(&provider),
            );
            assert_eq!(result, Ok(()));
            assert_eq!(requests.get(), 1, "{font_size} px, {transform:?}");
        }

        assert!(resources.glyph_atlas.is_empty());
        assert_eq!(resources.glyph_atlas.drain_pending_uploads().count(), 0);
        let [first, rest @ ..] = &resources.renderer.painted_pixmaps[..] else {
            panic!("expected painted pixmaps");
        };
        assert_eq!(rest.len(), 4);
        assert!(rest.iter().all(|pixmap| Arc::ptr_eq(pixmap, first)));
    }

    /// The Noto CBDT test font, with a second strike that has the first one's glyphs and
    /// horizontal ppem, 109, but a vertical ppem of 120.
    fn cbdt_font_with_strikes_sharing_ppem_x() -> FontData {
        let mut font = NOTO_CBTF_FONT.to_vec();
        let read_u32 = |data: &[u8], offset: usize| {
            u32::from_be_bytes(data[offset..offset + 4].try_into().unwrap())
        };
        let num_tables = usize::from(u16::from_be_bytes([font[4], font[5]]));
        let record = (0..num_tables)
            .map(|index| 12 + 16 * index)
            .find(|&record| &font[record..record + 4] == b"CBLC")
            .unwrap();
        let offset = read_u32(&font, record + 8) as usize;
        let length = read_u32(&font, record + 12) as usize;
        let cblc = font[offset..offset + length].to_vec();
        // An 8-byte header, ending with the number of strikes, then a 48-byte `BitmapSize` per
        // strike, which starts with the offset of its index subtables from the start of the table
        // and ends with `ppemX`, `ppemY`, `bitDepth` and `flags`.
        assert_eq!(read_u32(&cblc, 4), 1);
        let strike = &cblc[8..56];
        assert_eq!(strike[44..46], [109, 109]);

        let mut new_cblc = cblc[..4].to_vec();
        new_cblc.extend(2_u32.to_be_bytes());
        for ppem_y in [109, 120] {
            let mut new_strike = strike.to_vec();
            new_strike[..4].copy_from_slice(&(read_u32(strike, 0) + 48).to_be_bytes());
            new_strike[45] = ppem_y;
            new_cblc.extend(new_strike);
        }
        new_cblc.extend(&cblc[56..]);

        // Append the new table and point the table record at it.
        font.resize(font.len().next_multiple_of(4), 0);
        let new_offset = u32::try_from(font.len()).unwrap();
        let new_length = u32::try_from(new_cblc.len()).unwrap();
        font.extend(new_cblc);
        font[record + 8..record + 12].copy_from_slice(&new_offset.to_be_bytes());
        font[record + 12..record + 16].copy_from_slice(&new_length.to_be_bytes());
        FontData::new(Blob::new(Arc::new(font)), 0)
    }

    #[test]
    fn bitmap_strikes_that_share_their_horizontal_ppem_are_cached_apart() {
        let font = cbdt_font_with_strikes_sharing_ppem_x();
        let glyph = Glyph {
            id: font.as_skrifa().charmap().map('✅').unwrap().to_u32(),
            x: 0.0,
            y: 0.0,
        };
        let requested = RefCell::new(Vec::new());
        let provider = |request: &BitmapGlyphRequest<'_>| {
            requested.borrow_mut().push(request.key.ppem);
            BitmapGlyphImage::Ready(blank_image_for_png(request.png_data))
        };
        let mut resources = TestResources::default();

        // 100 px selects the strike with a vertical ppem of 109, 115 px the one with 120.
        for font_size in [100.0, 115.0, 100.0, 115.0] {
            let result = try_draw_test_glyph_with(
                &font,
                glyph,
                font_size,
                Affine::translate((0.0, 20.0)),
                true,
                Style::Fill,
                &mut resources,
                Some(&provider),
            );
            assert_eq!(result, Ok(()));
        }

        assert_eq!(*requested.borrow(), [109, 120]);
        assert_eq!(resources.glyph_atlas.len(), 2);
    }

    #[test]
    fn bitmap_glyph_drawn_as_a_pixmap_goes_into_the_atlas_from_its_kept_image() {
        let (font, glyph) = sbix_font_and_glyph();
        let requests = Cell::new(0);
        let provider = |request: &BitmapGlyphRequest<'_>| {
            requests.set(requests.get() + 1);
            BitmapGlyphImage::Ready(blank_image_for_png(request.png_data))
        };
        let mut resources = TestResources::default();

        // Rotated, the glyph is drawn as a pixmap. Upright, it goes into the atlas, from the kept
        // image. Rotated again, it is drawn from the atlas, as any run is whose font size the atlas
        // takes.
        for transform in [Affine::rotate(0.3), Affine::IDENTITY, Affine::rotate(0.3)] {
            let result = try_draw_test_glyph_with(
                &font,
                glyph,
                100.0,
                Affine::translate((0.0, 20.0)) * transform,
                true,
                Style::Fill,
                &mut resources,
                Some(&provider),
            );
            assert_eq!(result, Ok(()));
        }

        assert_eq!(requests.get(), 1);
        assert_eq!(resources.glyph_atlas.len(), 1);
        assert_eq!(resources.glyph_atlas.drain_pending_uploads().count(), 1);
        assert_eq!(resources.renderer.filled_rects.len(), 3);
        assert_eq!(resources.renderer.painted_pixmaps.len(), 1);
    }

    #[test]
    fn bitmap_glyph_above_max_cached_font_size_is_drawn_from_a_kept_image() {
        let (font, glyph) = sbix_font_and_glyph();
        let requests = Cell::new(0);
        let provider = |request: &BitmapGlyphRequest<'_>| {
            requests.set(requests.get() + 1);
            BitmapGlyphImage::Ready(blank_image_for_png(request.png_data))
        };
        let mut resources = TestResources::default();

        // At 100 px the glyph goes into the atlas. At 150 px, above `max_cached_font_size`, it is
        // never drawn from the atlas, but from an image kept since the first such draw.
        for font_size in [100.0, 150.0, 150.0] {
            let result = try_draw_test_glyph_with(
                &font,
                glyph,
                font_size,
                Affine::translate((0.0, 20.0)),
                true,
                Style::Fill,
                &mut resources,
                Some(&provider),
            );
            assert_eq!(result, Ok(()));
        }

        assert_eq!(requests.get(), 2);
        assert_eq!(resources.glyph_atlas.len(), 1);
        let [ref first, ref second] = resources.renderer.painted_pixmaps[..] else {
            panic!("expected two painted pixmaps");
        };
        assert!(Arc::ptr_eq(first, second));
    }

    #[test]
    fn bitmap_glyph_that_does_not_fit_into_the_atlas_is_drawn_from_a_kept_image() {
        let (font, glyph) = sbix_font_and_glyph();
        let requests = Cell::new(0);
        let provider = |request: &BitmapGlyphRequest<'_>| {
            requests.set(requests.get() + 1);
            BitmapGlyphImage::Ready(blank_image_for_png(request.png_data))
        };
        // An atlas whose only page is smaller than the glyph's 128 px strike.
        let mut resources = TestResources {
            image_cache: ImageCache::new_with_config(AtlasConfig {
                atlas_size: (16, 16),
                max_atlases: 1,
                ..AtlasConfig::default()
            }),
            ..TestResources::default()
        };

        // Upright at 100 px, the atlas would take the glyph if it had room.
        for _ in 0..2 {
            let result = try_draw_test_glyph_with(
                &font,
                glyph,
                100.0,
                Affine::translate((0.0, 20.0)),
                true,
                Style::Fill,
                &mut resources,
                Some(&provider),
            );
            assert_eq!(result, Ok(()));
        }

        assert_eq!(requests.get(), 1);
        assert!(resources.glyph_atlas.is_empty());
        let [ref first, ref second] = resources.renderer.painted_pixmaps[..] else {
            panic!("expected two painted pixmaps");
        };
        assert!(Arc::ptr_eq(first, second));
    }

    #[test]
    fn bitmap_glyph_images_are_kept_only_when_provided_and_with_atlas_caching() {
        let (font, glyph) = sbix_font_and_glyph();
        let ready = Cell::new(false);
        let requests = Cell::new(0);
        let provider = |request: &BitmapGlyphRequest<'_>| {
            requests.set(requests.get() + 1);
            if ready.get() {
                BitmapGlyphImage::Ready(blank_image_for_png(request.png_data))
            } else {
                BitmapGlyphImage::Pending
            }
        };
        let mut resources = TestResources::default();
        let draw = |atlas_cache_enabled, resources: &mut TestResources| {
            let result = try_draw_test_glyph_with(
                &font,
                glyph,
                100.0,
                Affine::translate((0.0, 20.0)) * Affine::rotate(0.3),
                atlas_cache_enabled,
                Style::Fill,
                resources,
                Some(&provider),
            );
            assert_eq!(result, Ok(()));
        };

        // A pending image is asked for again.
        draw(true, &mut resources);
        ready.set(true);
        draw(true, &mut resources);
        draw(true, &mut resources);
        assert_eq!(requests.get(), 2);
        assert_eq!(resources.renderer.painted_pixmaps.len(), 2);

        // Without atlas caching, nothing is kept or reused.
        let mut uncached = TestResources::default();
        draw(false, &mut uncached);
        draw(false, &mut uncached);
        assert_eq!(requests.get(), 4);
    }

    #[test]
    fn provided_image_is_requested_again_after_eviction() {
        let (font, glyph) = sbix_font_and_glyph();
        let requests = Cell::new(0);
        let provider = |request: &BitmapGlyphRequest<'_>| {
            requests.set(requests.get() + 1);
            BitmapGlyphImage::Ready(blank_image_for_png(request.png_data))
        };
        let mut resources = TestResources {
            glyph_atlas: GlyphAtlas::with_config(crate::GlyphCacheConfig {
                max_entry_age: 0,
                eviction_frequency: 1,
                ..Default::default()
            }),
            ..TestResources::default()
        };

        for _ in 0..2 {
            let result = try_draw_test_glyph(
                &font,
                glyph,
                true,
                Style::Fill,
                &mut resources,
                Some(&provider),
            );
            assert_eq!(result, Ok(()));
            resources.glyph_atlas.maintain(&mut resources.image_cache);
        }

        assert_eq!(requests.get(), 2);
        assert_eq!(resources.glyph_atlas.drain_pending_uploads().count(), 2);
    }

    #[test]
    fn pending_image_is_drawn_once_provided() {
        let (font, glyph) = sbix_font_and_glyph();
        let ready = Cell::new(false);
        let provider = |request: &BitmapGlyphRequest<'_>| {
            if ready.get() {
                BitmapGlyphImage::Ready(blank_image_for_png(request.png_data))
            } else {
                BitmapGlyphImage::Pending
            }
        };
        let mut resources = TestResources::default();

        let result = try_draw_test_glyph(
            &font,
            glyph,
            true,
            Style::Fill,
            &mut resources,
            Some(&provider),
        );
        assert_eq!(result, Ok(()));
        assert!(resources.renderer.painted_pixmaps.is_empty());
        assert_eq!(resources.glyph_atlas.drain_pending_uploads().count(), 0);

        ready.set(true);
        let result = try_draw_test_glyph(
            &font,
            glyph,
            true,
            Style::Fill,
            &mut resources,
            Some(&provider),
        );

        assert_eq!(result, Ok(()));
        assert_eq!(resources.glyph_atlas.drain_pending_uploads().count(), 1);
    }

    #[cfg(not(feature = "png"))]
    #[test]
    fn outline_fallback_is_cached_without_a_provider() {
        let (font, glyph) = sbix_font_and_glyph();
        let mut resources = TestResources::default();

        draw_test_glyph(&font, glyph, true, Style::Fill, &mut resources);
        draw_test_glyph(&font, glyph, true, Style::Fill, &mut resources);

        assert_eq!(resources.glyph_atlas.cache_hits(), 1);
    }

    #[cfg(not(feature = "png"))]
    #[test]
    fn outline_fallback_is_cached_when_image_is_unavailable() {
        let (font, glyph) = sbix_font_and_glyph();
        let provider = |_: &BitmapGlyphRequest<'_>| BitmapGlyphImage::Unavailable;
        let mut resources = TestResources::default();

        for _ in 0..2 {
            let result = try_draw_test_glyph(
                &font,
                glyph,
                true,
                Style::Fill,
                &mut resources,
                Some(&provider),
            );
            assert_eq!(result, Ok(()));
        }

        assert_eq!(resources.glyph_atlas.cache_hits(), 1);
    }

    #[cfg(not(feature = "png"))]
    #[test]
    fn provider_is_asked_after_outline_fallback_was_cached() {
        let (font, glyph) = sbix_font_and_glyph();
        let requests = Cell::new(0);
        let provider = |request: &BitmapGlyphRequest<'_>| {
            requests.set(requests.get() + 1);
            BitmapGlyphImage::Ready(blank_image_for_png(request.png_data))
        };
        let mut resources = TestResources::default();

        draw_test_glyph(&font, glyph, true, Style::Fill, &mut resources);
        assert_eq!(resources.glyph_atlas.len(), 1);
        let result = try_draw_test_glyph(
            &font,
            glyph,
            true,
            Style::Fill,
            &mut resources,
            Some(&provider),
        );

        assert_eq!(result, Ok(()));
        assert_eq!(requests.get(), 1);
        assert_eq!(resources.glyph_atlas.drain_pending_uploads().count(), 1);
    }

    // The `CBDT` font has no outlines to fall back to.
    #[cfg(not(feature = "png"))]
    #[test]
    fn missing_png_image_is_reported_with_its_reason() {
        let font = FontData::new(Blob::new(Arc::new(NOTO_CBTF_FONT)), 0);
        let glyph = Glyph {
            id: font.as_skrifa().charmap().map('✅').unwrap().to_u32(),
            x: 0.0,
            y: 0.0,
        };
        let skipped = |reason| -> Result<(), GlyphRenderError> {
            Err(GlyphRenderError {
                first_skipped: SkippedGlyph {
                    index: 0,
                    glyph,
                    reason,
                },
                skipped_count: 1,
            })
        };
        let mut resources = TestResources::default();

        let result = try_draw_test_glyph(&font, glyph, false, Style::Fill, &mut resources, None);
        assert_eq!(result, skipped(GlyphSkipReason::PngSupportDisabled));

        let result = try_draw_test_glyph(
            &font,
            glyph,
            false,
            Style::Fill,
            &mut resources,
            Some(&|_: &BitmapGlyphRequest<'_>| BitmapGlyphImage::Unavailable),
        );
        assert_eq!(result, skipped(GlyphSkipReason::PngSupportDisabled));

        let result = try_draw_test_glyph(
            &font,
            glyph,
            false,
            Style::Fill,
            &mut resources,
            Some(&|_: &BitmapGlyphRequest<'_>| BitmapGlyphImage::Pending),
        );
        assert_eq!(result, skipped(GlyphSkipReason::BitmapPending));
    }

    #[cfg(feature = "png")]
    #[test]
    fn png_decoder_is_used_when_image_is_unavailable() {
        let (font, glyph) = sbix_font_and_glyph();
        let mut resources = TestResources::default();

        let result = try_draw_test_glyph(
            &font,
            glyph,
            false,
            Style::Fill,
            &mut resources,
            Some(&|_: &BitmapGlyphRequest<'_>| BitmapGlyphImage::Unavailable),
        );

        assert_eq!(result, Ok(()));
        assert_eq!(resources.renderer.painted_pixmaps.len(), 1);
    }

    // `sbix` places images from their bottom-left corner, and `CBDT` from their top-left one.
    #[cfg(feature = "png")]
    #[test]
    fn provided_image_is_placed_like_a_decoded_one() {
        let cbdt_font = FontData::new(Blob::new(Arc::new(NOTO_CBTF_FONT)), 0);
        let cbdt_glyph = Glyph {
            id: cbdt_font.as_skrifa().charmap().map('✅').unwrap().to_u32(),
            x: 0.0,
            y: 0.0,
        };
        let provider = |request: &BitmapGlyphRequest<'_>| {
            let pixmap = Pixmap::from_png(std::io::Cursor::new(request.png_data)).unwrap();
            BitmapGlyphImage::Ready(Arc::new(pixmap))
        };

        for (font, glyph) in [sbix_font_and_glyph(), (cbdt_font, cbdt_glyph)] {
            let mut resources = TestResources::default();

            draw_test_glyph(&font, glyph, false, Style::Fill, &mut resources);
            let result = try_draw_test_glyph(
                &font,
                glyph,
                false,
                Style::Fill,
                &mut resources,
                Some(&provider),
            );

            assert_eq!(result, Ok(()));
            let [decoded, provided] = resources.renderer.filled_rects[..] else {
                panic!("expected one filled rectangle per draw");
            };
            assert_eq!(provided, decoded);
        }
    }

    #[test]
    fn glyph_without_supported_representation_is_reported() {
        let font = FontData::new(Blob::new(Arc::new(ROBOTO_FONT)), 0);
        let glyph = Glyph {
            id: u32::MAX,
            x: 0.0,
            y: 0.0,
        };
        let mut resources = TestResources::default();
        let mut run = GlyphRun {
            font,
            font_size: 20.0,
            font_embolden: FontEmbolden::default(),
            transform: Affine::IDENTITY,
            paint: PaintRef::default(),
            glyph_transform: None,
            normalized_coords: &[],
            hint: false,
            bitmap_provider: None,
        }
        .build(
            core::iter::once(glyph),
            resources.prep_cache.as_mut(),
            AtlasCacher::Disabled,
        );

        assert_eq!(
            run.fill_glyphs(&mut resources.renderer),
            Err(GlyphRenderError {
                first_skipped: SkippedGlyph {
                    index: 0,
                    glyph,
                    reason: GlyphSkipReason::NoRenderableRepresentation,
                },
                skipped_count: 1,
            })
        );
    }

    #[test]
    fn embolden_does_not_depend_on_scale_folding() {
        let embolden = FontEmbolden::new(Diagonal2::new(1.0, 0.5));
        let run_size = 22.0;
        let upem = 2048.0;
        // Embolden amount and tolerance in device pixels, for a run drawn at 2x.
        let device = |draw_size: f32, hinted: bool, transform_scale: f64| {
            let props = GlyphScaleProperties::new(draw_size, upem, hinted, Style::Fill);
            let embolden = props.embolden_in_cache_units(embolden, run_size);
            let scale = props.draw_scale * transform_scale;
            [
                embolden.amount.xx * scale,
                embolden.amount.yy * scale,
                embolden.tolerance * scale,
            ]
        };

        let expected = [2.0, 1.0, 0.2];
        for actual in [
            // Uniform scale folded into the font size.
            device(44.0, false, 1.0),
            // Hinted, with the scale folded into the font size.
            device(44.0, true, 1.0),
            // Not folded (e.g. rotation or non-uniform scale): the transform scales the outline.
            device(22.0, false, 2.0),
        ] {
            for (actual, expected) in actual.into_iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
            }
        }
    }

    #[test]
    fn unhinted_embolden_cache_units_ignore_folded_scale() {
        // While zooming, the folded draw size changes every frame. The units the outline is
        // cached in must not, so that emboldened outlines stay cached.
        let embolden = FontEmbolden::new(Diagonal2::new(0.2, 0.25));
        let cached = |draw_size: f32| {
            let props = GlyphScaleProperties::new(draw_size, 2048.0, false, Style::Fill);
            let embolden = props.embolden_in_cache_units(embolden, 16.0);
            (
                props.cache_size.to_bits(),
                f32_bits(embolden.amount.xx),
                f32_bits(embolden.amount.yy),
                f32_bits(embolden.tolerance),
            )
        };
        assert_eq!(cached(16.0), cached(16.48));
    }

    #[test]
    fn hint_cache_keeps_every_size_of_a_frame() {
        let font = test_font(TestGlyphKind::Outline);
        let font_ref = font.as_skrifa();
        let outlines = font_ref.outline_glyphs();
        let key = |size: f32| HintKey {
            font_id: font.data.id(),
            font_index: font.index,
            outlines: &outlines,
            size,
            coords: &[],
        };
        let sizes = (0..32_u8).map(|i| 6.0 + 3.0 * f32::from(i));

        let mut cache = HintCache::with_config(HintCacheConfig { max_instances: 32 });
        for _ in 0..2 {
            for size in sizes.clone() {
                assert_eq!(cache.get(&key(size)).unwrap().size(), Size::new(size));
            }
        }

        assert_eq!(cache.glyf_entries.len(), 32);
        for size in sizes {
            assert!(
                matches!(
                    find_hint_entry(
                        &mut cache.glyf_entries,
                        &key(size),
                        cache.config.max_instances
                    ),
                    Some((_, true))
                ),
                "hinting instance for {size}px was evicted"
            );
        }
    }

    #[test]
    fn hint_cache_respects_max_instances() {
        let font = test_font(TestGlyphKind::Outline);
        let font_ref = font.as_skrifa();
        let outlines = font_ref.outline_glyphs();
        let key = |size: f32| HintKey {
            font_id: font.data.id(),
            font_index: font.index,
            outlines: &outlines,
            size,
            coords: &[],
        };

        let mut cache = HintCache::with_config(HintCacheConfig { max_instances: 4 });
        for size in 10..18_u8 {
            let size = f32::from(size);
            assert_eq!(cache.get(&key(size)).unwrap().size(), Size::new(size));
        }
        assert_eq!(cache.glyf_entries.len(), 4);

        let mut cache = HintCache::with_config(HintCacheConfig { max_instances: 0 });
        assert_eq!(cache.config().max_instances, 1);
        assert_eq!(cache.get(&key(12.0)).unwrap().size(), Size::new(12.0));
    }
}
