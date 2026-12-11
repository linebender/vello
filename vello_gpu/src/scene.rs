// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Basic render operations.

#[cfg(feature = "text")]
use crate::Resources;
#[cfg(feature = "text")]
use crate::text::GlyphRunBuilder;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::ops::Range;
#[cfg(feature = "text")]
use glifo::HintCacheConfig;
use vello_common::blurred_rounded_rect::painted_rect;
use vello_common::clip::{ClipRef, ClipShape};
use vello_common::draw::{BlurredRoundedRectDraw, Clip, DrawShape, FillDraw, Layer, StrokeDraw};
use vello_common::encode::{EncodeExt, EncodedPaint};
use vello_common::fearless_simd::Level;
use vello_common::filter::FilterData;
use vello_common::geometry::{RectU16, SizeU16};
use vello_common::kurbo::{Affine, BezPath, Rect, Shape, Stroke};
use vello_common::multi_atlas::AtlasConfig;
use vello_common::paint::{BrushRef, PaintHandle, PaintRef, PremulColor};
#[cfg(feature = "text")]
use vello_common::peniko::FontData;
use vello_common::peniko::{BlendMode, Fill, GradientKind};
use vello_common::record::{CommandRecorder, Drawable, LayerProps};
use vello_common::reset::ResetOptions;
use vello_common::strip::Strip;
use vello_common::strip_generator::{
    CoverageTransfer, GenerationMode, StripGenerator, StripStorage,
};
use vello_common::util::{RectExt, into_fast_path_rect, strip_bbox};
use vello_common::viewport::ViewportState;

/// Default tolerance for curve flattening
pub(crate) const DEFAULT_TOLERANCE: f64 = 0.1;

/// Path or rectangle draw retained by the scene recorder.
#[derive(Debug)]
pub(crate) enum RecordedDraw {
    /// Path represented by generated strips.
    Path(RecordedPath),
    /// Rectangle retained for the direct GPU rectangle path.
    Rect(RecordedRect),
}

/// Recorded path strips and their paint.
#[derive(Debug)]
pub(crate) struct RecordedPath {
    /// Range selecting the path's strips from scene strip storage.
    pub(crate) strips: Range<usize>,
    /// Paint applied to the path.
    pub(crate) paint: PaintHandle,
}

/// Recorded rectangle and its paint.
#[derive(Debug)]
pub(crate) struct RecordedRect {
    /// Rectangle in scene coordinates.
    pub(crate) rect: Rect,
    /// Paint applied to the rectangle.
    pub(crate) paint: PaintHandle,
}

impl RecordedDraw {
    fn new_path(strips: Range<usize>, paint: PaintHandle) -> Self {
        Self::Path(RecordedPath { strips, paint })
    }

    fn new_rect(rect: Rect, paint: PaintHandle) -> Self {
        Self::Rect(RecordedRect { rect, paint })
    }
}

impl Drawable for RecordedDraw {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "recorded fast rectangles are clipped to the u16 viewport"
    )]
    fn bbox(&self, strips: &[Strip]) -> Option<RectU16> {
        match self {
            // TODO: The bbox trait should take a reference to _all_ strips, and then we select
            // the correct strips here. Otherwise, callers of this method always have to make sure
            // to slice the strips correctly themselves.
            // TODO: We also should just compute the bbox during strip generation instead of
            // recomputing it here.
            Self::Path(_) => strip_bbox(strips),
            Self::Rect(rect) => {
                let rect = rect.rect;

                (!rect.is_zero_area()).then(|| {
                    RectU16::new(
                        rect.x0.floor() as u16,
                        rect.y0.floor() as u16,
                        rect.x1.ceil() as u16,
                        rect.y1.ceil() as u16,
                    )
                    .snap_to_tile_coordinates()
                })
            }
        }
    }

    fn blend_mode(&self) -> Option<&BlendMode> {
        None
    }
}

/// Settings to apply to the render context.
#[derive(Clone, Debug)]
pub struct RenderSettings {
    pub(crate) level: Level,
    pub(crate) memory_settings: MemorySettings,
    #[cfg(feature = "text")]
    pub(crate) hint_cache_config: HintCacheConfig,
    #[cfg(feature = "wgpu")]
    pub(crate) pipeline_cache: Option<wgpu::PipelineCache>,
}

impl RenderSettings {
    /// Sets the SIMD level used for rendering operations.
    ///
    /// By default, the level is detected at runtime, falling back to [`Level::baseline`].
    #[must_use]
    pub fn with_level(mut self, level: Level) -> Self {
        self.level = level;
        self
    }

    /// Returns the SIMD level used for rendering operations.
    pub fn level(&self) -> Level {
        self.level
    }

    /// Sets the configuration for GPU memory used while rendering.
    #[must_use]
    pub fn with_memory_settings(mut self, memory_settings: MemorySettings) -> Self {
        self.memory_settings = memory_settings;
        self
    }

    /// Sets how many glyph hinting instances the renderer's resources cache.
    ///
    /// See [`HintCacheConfig::max_instances`] for how to choose the limit.
    #[cfg(feature = "text")]
    #[must_use]
    pub fn with_hint_cache_config(mut self, config: HintCacheConfig) -> Self {
        self.hint_cache_config = config;
        self
    }

    /// Sets the cache used when creating the wgpu render pipelines.
    ///
    /// A cache can substantially reduce startup times, especially on low-tier devices.
    /// Requires [`wgpu::Features::PIPELINE_CACHE`] on the device.
    /// By default, no cache is used.
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub fn with_pipeline_cache(mut self, pipeline_cache: wgpu::PipelineCache) -> Self {
        self.pipeline_cache = Some(pipeline_cache);
        self
    }
}

/// Settings controlling usage of GPU memory.
#[derive(Copy, Clone, Debug, Default)]
pub struct MemorySettings {
    /// Configuration for the atlas holding cached glyphs.
    pub glyph_atlas_config: AtlasConfig,
    /// Configuration for intermediate layer and scratch textures.
    pub layers_config: LayersConfig,
}

/// Configuration for temporary textures used to render layers and effects.
///
/// Layers, blend modes, and filters need temporary GPU textures before their results can be
/// composited into the main scene. This configuration allows you to specify some limits to prevent
/// excessive allocations for complex or adversarial scenes.
///
/// In general, Vello GPU has the following priorities in that specific order:
/// - Render as many scenes as possible successfully.
/// - Use as little memory as possible.
/// - Be as performant as possible.
///
/// Vello GPU will by default prefer minimizing memory usage, even if at the cost of worse
/// performance. However, since the exact tradeoff is very application-dependent,
/// this configuration still allows you to tune the exact parameters such that better performance
/// is accepted at the cost of larger memory consumption.
#[derive(Copy, Clone, Debug)]
pub struct LayersConfig {
    /// Maximum number of intermediate textures that may be allocated.
    ///
    /// `None` permits growth up to device limits. A finite value allows you to impose a hard limit,
    /// but might result in certain scenes being rejected. The exact texture requirements for
    /// different types of scenes are considered an implementation detail, but in general:
    ///
    /// - `0` for scenes without layers, including layers introduced by COLR glyphs.
    /// - `1` for scenes with only single-child layers and no blend modes / filters.
    /// - `4` for scenes with only single-child layers with potentially blend modes
    ///   or simple filters.
    ///
    /// Any other type of scene with complex layer nesting might need more intermediate textures,
    /// depending on the exact contents.
    pub max_textures: Option<usize>,
    /// Minimum width and height of each allocated intermediate texture.
    ///
    /// By default, textures only grow to fit the largest required layer,
    /// up to [`Self::max_texture_size`], and do not currently shrink between frames. By increasing
    /// the minimum texture size, you can force Vello GPU to more aggressively batch layer draws,
    /// at the cost of larger memory consumption.
    ///
    /// Desktop GPUs may benefit from a larger minimum when rendering scenes with many layers. On
    /// mobile GPUs, experiments have shown that keeping intermediate textures smaller is
    /// more important for both memory usage and performance, even if it requires more render passes.
    /// Therefore, you should in general avoid making this value too large. The default of
    /// 512 by 512 is intended as a conservative starting point. Setting this to 1024 by 1024 is a
    /// reasonable choice, too. Higher values are only recommended if benchmarks have proven
    /// that your target workload profits from this and you don't plan on targeting mobile devices.
    pub min_texture_size: SizeU16,
    /// Maximum width and height of each allocated intermediate texture.
    ///
    /// This should be at least the size of the main scene (and potentially more to account for
    /// padding of large filters), unless you explicitly want to reject too large layers to limit
    /// peak memory consumption.
    ///
    /// Regardless of what this value is set to, device limits will always be respected.
    pub max_texture_size: SizeU16,
}

impl Default for LayersConfig {
    fn default() -> Self {
        Self {
            max_textures: None,
            min_texture_size: SizeU16::new(512),
            max_texture_size: SizeU16::new(4096),
        }
    }
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            level: Level::try_detect().unwrap_or(Level::baseline()),
            memory_settings: MemorySettings::default(),
            #[cfg(feature = "text")]
            hint_cache_config: HintCacheConfig::default(),
            #[cfg(feature = "wgpu")]
            pipeline_cache: None,
        }
    }
}

/// A render context for GPU rendering.
///
/// This context records drawing commands and prepares them for rendering on the GPU.
#[derive(Debug)]
pub struct Scene {
    /// Width of the rendering surface in pixels.
    pub(crate) width: u16,
    /// Height of the rendering surface in pixels.
    pub(crate) height: u16,
    /// Viewport-dependent path and clip generation state.
    viewport_state: ViewportState,
    /// Storage for encoded non-solid paint data.
    pub(crate) encoded_paints: Vec<EncodedPaint>,
    /// Storage for generated strips and alpha values.
    pub(crate) strip_storage: RefCell<StripStorage>,
    /// The command recorder.
    pub(crate) recorder: CommandRecorder<RecordedDraw>,
    /// SIMD level used for strip generation.
    level: Level,
}

impl Scene {
    /// Create a new render context with the given width and height in pixels.
    pub fn new(width: u16, height: u16) -> Self {
        Self::new_with(
            width,
            height,
            Level::try_detect().unwrap_or(Level::baseline()),
        )
    }

    /// Create a new render context with a specific SIMD level.
    pub fn new_with(width: u16, height: u16, level: Level) -> Self {
        Self {
            width,
            height,
            viewport_state: ViewportState::new(width, height, level),
            encoded_paints: vec![],
            strip_storage: RefCell::new(StripStorage::new(GenerationMode::Append)),
            recorder: CommandRecorder::new(width, height),
            level,
        }
    }

    fn active_rect(&self) -> Rect {
        Rect::new(
            0.0,
            0.0,
            f64::from(self.viewport_state.width()),
            f64::from(self.viewport_state.height()),
        )
    }

    fn path_transform(&self, transform: Affine) -> Affine {
        self.viewport_state.root_transform() * transform
    }

    /// Encode `paint` into an `PaintHandle` that can be used for rendering.
    ///
    /// For solid colors, this is a simple conversion. For gradients and images,
    /// this encodes the paint data into the `encoded_paints` buffer and returns
    /// an `PaintHandle` that references that data. The combined transform (geometry + paint)
    /// is applied during encoding.
    fn encode_paint(&mut self, paint: PaintRef<'_>, path_transform: Affine) -> Option<PaintHandle> {
        // Note: In vello_cpu, during fine rasterization we apply a 0.5 offset to the location
        // to account for the fact that we want to sample the pixel center instead of the top-left
        // corner. For vello_gpu, we don't need this, because the GPU itself already applies
        // this shift automatically.
        let transform = path_transform * paint.transform;
        match paint.brush {
            BrushRef::Solid(s) => Some(PaintHandle::Solid(PremulColor::from_alpha_color(s))),
            BrushRef::Gradient(g) => g.encode_into(&mut self.encoded_paints, transform, None),
            BrushRef::Image(i) => i
                .image
                .encode_into(&mut self.encoded_paints, transform, i.tint),
        }
    }

    /// Fill a shape.
    ///
    /// # Panics
    ///
    /// Panics if the draw has a mask, or if the paint uses a destructive blend mode or requires a
    /// disabled feature.
    #[track_caller]
    pub fn fill(&mut self, draw: FillDraw<'_>) {
        assert!(draw.mask.is_none(), "Vello GPU doesn't support masks");
        match draw.shape {
            DrawShape::Rect(rect) => self.fill_rect(
                &rect,
                draw.paint,
                draw.transform,
                draw.aliasing_threshold,
                draw.coverage_transfer,
            ),
            DrawShape::Path(path) => self.fill_path(
                path,
                draw.fill_rule,
                draw.paint,
                draw.transform,
                draw.aliasing_threshold,
                draw.coverage_transfer,
            ),
        }
    }

    /// Stroke a shape.
    ///
    /// # Panics
    ///
    /// Panics if the draw has a mask, or if the paint uses a destructive blend mode or requires a
    /// disabled feature.
    #[track_caller]
    pub fn stroke(&mut self, draw: StrokeDraw<'_>) {
        assert!(draw.mask.is_none(), "Vello GPU doesn't support masks");
        match draw.shape {
            DrawShape::Rect(rect) => self.stroke_path(
                &rect.to_path(DEFAULT_TOLERANCE),
                draw.stroke,
                draw.paint,
                draw.transform,
                draw.aliasing_threshold,
            ),
            DrawShape::Path(path) => self.stroke_path(
                path,
                draw.stroke,
                draw.paint,
                draw.transform,
                draw.aliasing_threshold,
            ),
        }
    }

    #[track_caller]
    fn fill_path(
        &mut self,
        path: &BezPath,
        fill: Fill,
        paint: PaintRef<'_>,
        transform: Affine,
        aliasing_threshold: Option<u8>,
        coverage_transfer: CoverageTransfer,
    ) {
        assert_paint_supported(paint.brush);
        let transform = self.path_transform(transform);
        let Some(encoded) = self.encode_paint(paint, transform) else {
            return;
        };

        self.with_optional_blend_layer(paint.blend_mode, |ctx| {
            ctx.fill_path_with(
                path,
                transform,
                fill,
                encoded,
                aliasing_threshold,
                coverage_transfer,
            );
        });
    }

    /// Build strips for a filled path with the given properties and record the draw.
    fn fill_path_with(
        &mut self,
        path: &BezPath,
        transform: Affine,
        fill_rule: Fill,
        paint: PaintHandle,
        aliasing_threshold: Option<u8>,
        coverage_transfer: CoverageTransfer,
    ) {
        self.record_generated_path(paint, |strip_generator, strip_storage, clip_path| {
            strip_generator.generate_filled_path(
                path,
                fill_rule,
                transform,
                aliasing_threshold,
                coverage_transfer,
                strip_storage,
                clip_path.map(|clip| clip.path),
            );
        });
    }

    /// Push a new clip shape to the clip stack.
    ///
    /// See the explanation in the [clipping](https://github.com/linebender/vello/tree/main/vello_cpu/examples)
    /// example for how this method differs from clip layers.
    ///
    /// A rectangle that stays axis-aligned under `transform` and has no aliasing threshold is
    /// intersected exactly, so clipping twice at the same fractional edge keeps that edge's
    /// coverage. Other clips multiply their coverage.
    pub fn push_clip<'a>(&mut self, clip: impl Into<Clip<'a>>, transform: Affine) {
        let clip = clip.into();
        match clip.shape {
            DrawShape::Rect(rect) => {
                if let Some(rect) = into_fast_path_rect(rect, &transform, clip.aliasing_threshold) {
                    self.viewport_state.push_clip_rect(&rect);
                } else {
                    let path = rect.to_path(DEFAULT_TOLERANCE);
                    self.viewport_state.push_clip_path(
                        &path,
                        clip.fill_rule,
                        transform,
                        clip.aliasing_threshold,
                    );
                }
            }
            DrawShape::Path(path) => {
                self.viewport_state.push_clip_path(
                    path,
                    clip.fill_rule,
                    transform,
                    clip.aliasing_threshold,
                );
            }
        }
    }

    /// Pop the most recently pushed clip path or clip rectangle from the clip stack.
    ///
    /// Note that unlike layers, it is permissible to have pending pushed clips before
    /// finishing the rendering operation.
    ///
    /// # Panics
    ///
    /// Panics if the clip was pushed outside the current layer.
    pub fn pop_clip(&mut self) {
        self.viewport_state.pop_clip();
    }

    #[track_caller]
    fn stroke_path(
        &mut self,
        path: &BezPath,
        stroke: &Stroke,
        paint: PaintRef<'_>,
        transform: Affine,
        aliasing_threshold: Option<u8>,
    ) {
        assert_paint_supported(paint.brush);
        let transform = self.path_transform(transform);
        let Some(encoded) = self.encode_paint(paint, transform) else {
            return;
        };

        self.with_optional_blend_layer(paint.blend_mode, |ctx| {
            ctx.record_generated_path(encoded, |strip_generator, strip_storage, clip_path| {
                strip_generator.generate_stroked_path(
                    path,
                    stroke,
                    transform,
                    aliasing_threshold,
                    strip_storage,
                    clip_path.map(|clip| clip.path),
                );
            });
        });
    }

    #[track_caller]
    fn fill_rect(
        &mut self,
        rect: &Rect,
        paint: PaintRef<'_>,
        transform: Affine,
        aliasing_threshold: Option<u8>,
        coverage_transfer: CoverageTransfer,
    ) {
        assert_paint_supported(paint.brush);
        let transform = self.path_transform(transform);
        if rect.is_zero_area() {
            return;
        }

        let Some(encoded) = self.encode_paint(paint, transform) else {
            return;
        };

        // Only path rendering transfers coverage.
        let fast_path = coverage_transfer == CoverageTransfer::IDENTITY;
        self.with_optional_blend_layer(paint.blend_mode, |ctx| {
            if fast_path
                && let Some(bounds) = ctx.fast_rect_bounds(rect, transform, aliasing_threshold)
            {
                ctx.recorder
                    .push_draw(RecordedDraw::new_rect(bounds, encoded), &[]);

                return;
            }

            if fast_path
                && let Some(transformed_rect) =
                    into_fast_path_rect(*rect, &transform, aliasing_threshold)
            {
                ctx.record_generated_path(encoded, |strip_generator, strip_storage, clip_path| {
                    strip_generator.generate_filled_rect_fast(
                        &transformed_rect,
                        strip_storage,
                        clip_path,
                    );
                });
            } else {
                // TODO: Use a temporary storage for rect paths, like in `vello_cpu`.
                ctx.fill_path_with(
                    &rect.to_path(DEFAULT_TOLERANCE),
                    transform,
                    Fill::NonZero,
                    encoded,
                    aliasing_threshold,
                    coverage_transfer,
                );
            }
        });
    }

    fn record_generated_path<F>(&mut self, paint: PaintHandle, generate: F)
    where
        F: FnOnce(&mut StripGenerator, &mut StripStorage, Option<ClipRef<'_>>),
    {
        let strips = {
            let mut strip_storage = self.strip_storage.borrow_mut();
            let strip_start = strip_storage.strips.len();
            self.viewport_state
                .with_generator_and_clip(|strip_generator, clip_path| {
                    generate(strip_generator, &mut strip_storage, clip_path);
                });
            strip_start..strip_storage.strips.len()
        };

        if strips.is_empty() {
            return;
        }

        let draw = RecordedDraw::new_path(strips.clone(), paint);
        let strip_storage = self.strip_storage.borrow();
        self.recorder.push_draw(draw, &strip_storage.strips[strips]);
    }

    fn fast_rect_bounds(
        &self,
        rect: &Rect,
        transform: Affine,
        aliasing_threshold: Option<u8>,
    ) -> Option<Rect> {
        // We can't handle skewed rectangles.
        // TODO: Maybe support rotated rectangles (https://github.com/linebender/vello/pull/1482#discussion_r2881223621)

        let mut transformed_rect = into_fast_path_rect(*rect, &transform, aliasing_threshold)?
            .intersect(self.active_rect());

        if let Some(clip) = self.viewport_state.clip() {
            let ClipShape::AxisAlignedRect(clip_rect) = clip.shape else {
                return None;
            };
            transformed_rect = transformed_rect.intersect(clip_rect);
        }

        // Can't handle mirrored or zero-sized rectangles.
        if transformed_rect.is_zero_area() {
            return None;
        }

        Some(transformed_rect)
    }

    /// Fill a blurred rounded rectangle.
    ///
    /// # Panics
    ///
    /// Panics if the `blurred_rounded_rect` feature is disabled, the blend mode is destructive or
    /// a mask is set.
    #[track_caller]
    pub fn fill_blurred_rounded_rect(&mut self, draw: BlurredRoundedRectDraw<'_>) {
        if !cfg!(feature = "blurred_rounded_rect") {
            panic!("blurred rounded rectangles require the `blurred_rounded_rect` feature");
        }
        assert!(draw.mask.is_none(), "Vello GPU doesn't support masks");

        let shape = &draw.shape;
        let transform = self.path_transform(draw.transform);
        let Some(encoded) = shape.encode_into(&mut self.encoded_paints, transform, draw.inverted)
        else {
            return;
        };

        self.with_optional_blend_layer(draw.blend_mode, |ctx| {
            if let Some(path) = draw.path {
                ctx.fill_path_with(
                    path,
                    transform,
                    draw.fill_rule,
                    encoded,
                    None,
                    CoverageTransfer::IDENTITY,
                );
                return;
            }

            let inflated_rect = painted_rect(shape.rect, shape.std_dev);

            if let Some(bounds) = ctx.fast_rect_bounds(&inflated_rect, transform, None) {
                ctx.recorder
                    .push_draw(RecordedDraw::new_rect(bounds, encoded), &[]);
                return;
            }

            if let Some(transformed_rect) = into_fast_path_rect(inflated_rect, &transform, None) {
                ctx.record_generated_path(encoded, |strip_generator, strip_storage, clip_path| {
                    strip_generator.generate_filled_rect_fast(
                        &transformed_rect,
                        strip_storage,
                        clip_path,
                    );
                });
            } else {
                ctx.fill_path_with(
                    &inflated_rect.to_path(DEFAULT_TOLERANCE),
                    transform,
                    Fill::NonZero,
                    encoded,
                    None,
                    CoverageTransfer::IDENTITY,
                );
            }
        });
    }

    /// Creates a builder for drawing a run of glyphs that have the same attributes.
    ///
    /// # Panics
    ///
    /// Panics if the paint uses a destructive blend mode or requires a disabled feature.
    #[cfg(feature = "text")]
    #[track_caller]
    pub fn glyph_run<'a>(
        &'a mut self,
        resources: &'a mut Resources,
        font: &FontData,
        paint: impl Into<PaintRef<'a>>,
        transform: Affine,
    ) -> GlyphRunBuilder<'a> {
        let paint = paint.into();
        assert_paint_supported(paint.brush);
        glifo::GlyphRunBuilder::new(
            font.clone(),
            transform,
            paint,
            crate::text::GpuGlyphRunBackend {
                scene: self,
                resources,
                atlas_cache_enabled: false,
            },
        )
    }

    /// Push a new layer with the given transform.
    ///
    /// The transform applies to both the clip and the filter of the layer.
    ///
    /// # Panics
    ///
    /// Panics if the layer has a mask.
    pub fn push_layer(&mut self, layer: Layer<'_>, transform: Affine) {
        assert!(layer.mask.is_none(), "Vello GPU doesn't support masks");
        let layer_transform = self.path_transform(transform);
        let filter_data = layer
            .filter
            .map(|filter| FilterData::new(filter, layer_transform));
        let rect_path;
        let clip = match layer.clip {
            Some(Clip {
                shape: DrawShape::Rect(rect),
                fill_rule,
                aliasing_threshold,
            }) => {
                // TODO: Retain the rect directly.
                rect_path = rect.to_path(DEFAULT_TOLERANCE);
                Some((&rect_path, fill_rule, layer_transform, aliasing_threshold))
            }
            Some(Clip {
                shape: DrawShape::Path(path),
                fill_rule,
                aliasing_threshold,
            }) => Some((path, fill_rule, layer_transform, aliasing_threshold)),
            None => None,
        };
        let clip_path = self.viewport_state.push_layer(
            clip,
            layer.blend_mode,
            filter_data.as_ref(),
            &mut self.strip_storage.borrow_mut(),
        );

        self.recorder.push_layer(
            LayerProps {
                blend_mode: layer.blend_mode,
                opacity: layer.opacity,
                mask: None,
                clip_path,
            },
            filter_data,
        );
    }

    /// Pop the last pushed layer.
    ///
    /// # Panics
    ///
    /// Panics if clips pushed inside the layer have not been popped.
    pub fn pop_layer(&mut self) {
        self.viewport_state.pop_layer(self.recorder.pop_layer());
    }

    #[track_caller]
    fn with_optional_blend_layer<F, T>(&mut self, blend_mode: BlendMode, f: F) -> T
    where
        F: FnOnce(&mut Self) -> T,
    {
        if blend_mode == BlendMode::default() {
            return f(self);
        }

        assert!(
            !blend_mode.is_destructive(),
            "destructive blend modes are currently not supported"
        );
        let layer = Layer::default().with_blend_mode(blend_mode);
        self.push_layer(layer, Affine::IDENTITY);
        let result = f(self);
        self.pop_layer();
        result
    }

    /// Reset scene to default values.
    pub fn reset(&mut self) {
        self.viewport_state.reset(self.width, self.height);
        {
            let mut ss = self.strip_storage.borrow_mut();
            ss.clear();
        }
        self.encoded_paints.clear();

        self.recorder.reset(self.width, self.height);
    }

    /// Reset the scene according to `options`.
    pub fn reset_with(&mut self, options: ResetOptions) {
        let (width, height) = options.size.unwrap_or((self.width, self.height));
        if options.shrink {
            *self = Self::new_with(width, height, self.level);
        } else {
            self.width = width;
            self.height = height;
            self.reset();
        }
    }

    /// Get the width of the render context.
    pub fn width(&self) -> u16 {
        self.width
    }

    /// Get the height of the render context.
    pub fn height(&self) -> u16 {
        self.height
    }
}

#[cfg(feature = "probe")]
impl vello_common::probe::ProbeRenderer for Scene {
    fn fill(&mut self, draw: FillDraw<'_>) {
        Self::fill(self, draw);
    }

    fn fill_blurred_rounded_rect(&mut self, draw: BlurredRoundedRectDraw<'_>) {
        Self::fill_blurred_rounded_rect(self, draw);
    }

    fn push_layer(&mut self, layer: Layer<'_>) {
        Self::push_layer(self, layer, Affine::IDENTITY);
    }

    fn pop_layer(&mut self) {
        Self::pop_layer(self);
    }
}

#[track_caller]
fn assert_paint_supported(paint: BrushRef<'_>) {
    match paint {
        BrushRef::Solid(_) => {}
        BrushRef::Gradient(gradient) => assert!(
            cfg!(feature = "gradient_sweep") || !matches!(gradient.kind, GradientKind::Sweep(_)),
            "sweep gradients require the `gradient_sweep` feature"
        ),
        BrushRef::Image(image) => assert!(
            cfg!(feature = "full_image_support")
                || crate::paint::supports_native_image(
                    &image.image.image,
                    &image.image.sampler,
                    image.tint,
                ),
            "extended image sampling requires the `full_image_support` feature"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::{DrawShape, FillDraw, Layer, RecordedDraw, ResetOptions, Scene};
    use crate::CoverageTransfer;
    #[cfg(all(feature = "text", feature = "full_image_support"))]
    use crate::resources::Resources;
    #[cfg(all(feature = "text", feature = "full_image_support"))]
    use alloc::sync::Arc;
    #[cfg(all(feature = "text", feature = "full_image_support"))]
    use glifo::Glyph;
    use vello_common::TextureId;
    use vello_common::geometry::RectU16;
    use vello_common::kurbo::{Affine, BezPath, Circle, Rect, Shape};
    use vello_common::paint::{Image, ImageSource, PaintHandle, PremulColor, TextureRegion};
    use vello_common::peniko::ImageSampler;
    use vello_common::peniko::color::palette::css::{BLACK, BLUE};
    #[cfg(all(feature = "text", feature = "full_image_support"))]
    use vello_common::peniko::{Blob, FontData};
    use vello_common::record::Drawable;

    #[test]
    #[should_panic(
        expected = "a clip pushed outside the current layer must not be popped inside it"
    )]
    fn pop_clip_pushed_outside_layer_panics() {
        let mut scene = Scene::new(10, 10);
        scene.push_clip(Rect::new(0.0, 0.0, 5.0, 5.0), Affine::IDENTITY);
        scene.push_layer(Layer::default().with_opacity(0.5), Affine::IDENTITY);
        scene.pop_clip();
    }

    #[test]
    #[should_panic(expected = "clips pushed inside a layer must be popped before the layer")]
    fn pop_layer_with_active_inner_clip_panics() {
        let mut scene = Scene::new(10, 10);
        scene.push_layer(Layer::default().with_opacity(0.5), Affine::IDENTITY);
        scene.push_clip(Rect::new(0.0, 0.0, 5.0, 5.0), Affine::IDENTITY);
        scene.pop_layer();
    }

    #[test]
    fn recorded_rect_bbox_rounds_fractional_outward() {
        let draw = RecordedDraw::new_rect(
            Rect::new(0.0, 0.0, 4.5, 4.5),
            PaintHandle::Solid(PremulColor::from_alpha_color(BLUE)),
        );

        assert_eq!(draw.bbox(&[]), Some(RectU16::new(0, 0, 8, 8)));
    }

    #[test]
    fn rectangular_clip_keeps_direct_rect_draw_path() {
        let mut scene = Scene::new(100, 100);
        scene.push_clip(Rect::new(10.25, 5.5, 80.75, 90.0), Affine::IDENTITY);
        scene.push_clip(Rect::new(20.5, 0.0, 70.25, 60.75), Affine::IDENTITY);

        scene.fill(FillDraw::new(Rect::new(0.0, 20.25, 50.5, 80.0), BLACK));

        let RecordedDraw::Rect(rect) = &scene.recorder.draws[0] else {
            panic!("expected a directly recorded rectangle");
        };
        assert_eq!(rect.rect, Rect::new(20.5, 20.25, 50.5, 60.75));
        assert!(scene.strip_storage.borrow().strips.is_empty());
    }

    fn fill_in_clip(
        shape: DrawShape<'_>,
        clip: Option<DrawShape<'_>>,
        coverage_transfer: CoverageTransfer,
    ) -> Scene {
        let mut scene = Scene::new(100, 100);
        if let Some(clip) = clip {
            scene.push_clip(clip, Affine::IDENTITY);
        }
        scene.fill(FillDraw::new(shape, BLACK).with_coverage_transfer(coverage_transfer));
        scene
    }

    #[test]
    fn rect_with_coverage_transfer_is_filled_as_path() {
        let rect = Rect::new(10.3, 20.6, 70.7, 69.2);
        let path = rect.to_path(0.1);
        let circle = Circle::new((45.0, 45.0), 38.0).to_path(0.1);
        let transfer = CoverageTransfer::new(0.0, 1.5);

        // Without a transfer, the rectangle is recorded as a quad without a clip and inside an
        // axis-aligned clip, and gets its strips from `generate_filled_rect_fast` inside a path
        // clip.
        for (clip, quad_without_transfer) in [
            (None, true),
            (
                Some(DrawShape::Rect(Rect::new(0.0, 0.0, 50.5, 100.0))),
                true,
            ),
            (Some(DrawShape::Path(&circle)), false),
        ] {
            let untransferred = fill_in_clip(rect.into(), clip, CoverageTransfer::IDENTITY);
            assert_eq!(
                matches!(
                    untransferred.recorder.draws.as_slice(),
                    [RecordedDraw::Rect(_)]
                ),
                quad_without_transfer
            );

            let filled_rect = fill_in_clip(rect.into(), clip, transfer);
            let filled_path = fill_in_clip((&path).into(), clip, transfer);
            assert!(matches!(
                filled_rect.recorder.draws.as_slice(),
                [RecordedDraw::Path(_)]
            ));
            assert_eq!(
                *filled_rect.strip_storage.borrow(),
                *filled_path.strip_storage.borrow()
            );
            assert_ne!(
                filled_rect.strip_storage.borrow().alphas,
                fill_in_clip((&path).into(), clip, CoverageTransfer::IDENTITY)
                    .strip_storage
                    .borrow()
                    .alphas
            );
        }
    }

    #[test]
    fn reset_with_size_updates_scene_size() {
        for shrink in [false, true] {
            let mut scene = Scene::new(8, 4);

            scene.reset_with(ResetOptions {
                size: Some((4, 8)),
                shrink,
            });
            assert_eq!(scene.width(), 4);
            assert_eq!(scene.height(), 8);
            assert_eq!(scene.recorder.scene_size.width(), 4);
            assert_eq!(scene.recorder.scene_size.height(), 8);

            scene.fill(FillDraw::new(Rect::new(0.0, 0.0, 8.0, 8.0), BLUE));

            let RecordedDraw::Rect(rect) = &scene.recorder.draws[0] else {
                panic!("expected a recorded rectangle");
            };
            assert_eq!(rect.rect, Rect::new(0.0, 0.0, 4.0, 8.0));
        }
    }

    #[test]
    fn empty_generated_path_is_not_recorded() {
        let mut scene = Scene::new(100, 100);

        scene.fill(FillDraw::new(&BezPath::new(), BLACK));

        assert!(scene.strip_storage.borrow().strips.is_empty());
        assert!(scene.recorder.draws.is_empty());
        assert!(scene.recorder.nodes.is_empty());
    }

    #[test]
    fn zero_area_external_texture_rect_is_a_noop() {
        let mut scene = Scene::new(100, 100);
        let image = Image {
            image: ImageSource::external_texture(TextureId(7), TextureRegion::Full, false),
            sampler: ImageSampler::default(),
        };

        scene.fill(FillDraw::new(Rect::new(10.0, 10.0, 10.0, 20.0), &image));

        assert!(scene.encoded_paints.is_empty());
        assert!(scene.strip_storage.borrow().strips.is_empty());
        assert!(scene.recorder.draws.is_empty());
        assert!(scene.recorder.nodes.is_empty());
    }

    #[cfg(all(feature = "text", feature = "full_image_support"))]
    #[test]
    fn glyph_atlas_resources_are_lazy() {
        const ROBOTO_FONT: &[u8] = include_bytes!("../../assets/roboto/Roboto-Regular.ttf");

        let font = FontData::new(Blob::new(Arc::new(ROBOTO_FONT)), 0);
        let glyphs = [Glyph {
            id: 1,
            x: 0.0,
            y: 0.0,
        }];

        let mut scene = Scene::new(200, 200);
        let mut resources = Resources::new(
            vello_common::multi_atlas::AtlasConfig::default(),
            crate::HintCacheConfig::default(),
        );
        let mut triangle = BezPath::new();
        triangle.move_to((10.0, 10.0));
        triangle.line_to((90.0, 50.0));
        triangle.line_to((10.0, 90.0));
        triangle.close_path();

        scene.fill(FillDraw::new(Rect::new(10.0, 10.0, 50.0, 50.0), BLACK));
        scene.fill(FillDraw::new(&triangle, BLACK));
        scene
            .glyph_run(&mut resources, &font, BLACK, Affine::IDENTITY)
            .fill_glyphs(glyphs.into_iter())
            .unwrap();

        assert!(resources.glyph_resources.is_none());

        scene
            .glyph_run(&mut resources, &font, BLACK, Affine::IDENTITY)
            .atlas_cache(true)
            .fill_glyphs(glyphs.into_iter())
            .unwrap();

        assert!(resources.glyph_resources.is_some());
    }

    #[cfg(not(feature = "full_image_support"))]
    mod without_full_image_support {
        use crate::Scene;
        use alloc::sync::Arc;
        use vello_common::draw::FillDraw;
        use vello_common::kurbo::Rect;
        use vello_common::paint::{Image, ImageBrush, ImageSource, Paint, Tint, TintMode};
        use vello_common::peniko::{Color, Extend, ImageQuality, ImageSampler};
        use vello_common::pixmap::Pixmap;

        fn pixmap_paint(extend: Extend, tint: Option<Tint>) -> Paint {
            Paint::new_image(ImageBrush {
                image: Image {
                    image: ImageSource::Pixmap(Arc::new(Pixmap::new(4, 4))),
                    sampler: ImageSampler {
                        x_extend: extend,
                        y_extend: extend,
                        quality: ImageQuality::Medium,
                        alpha: 0.5,
                    },
                },
                tint,
            })
        }

        fn fill(paint: Paint) -> Scene {
            let mut scene = Scene::new(10, 10);
            scene.fill(FillDraw::new(Rect::new(0.0, 0.0, 8.0, 8.0), &paint));
            scene
        }

        #[test]
        fn pad_extended_pixmaps_with_opacity_are_supported() {
            let scene = fill(pixmap_paint(
                Extend::Pad,
                Some(Tint {
                    color: Color::WHITE.with_alpha(0.5),
                    mode: TintMode::Multiply,
                }),
            ));

            assert_eq!(scene.encoded_paints.len(), 1);
        }

        #[test]
        #[should_panic(
            expected = "extended image sampling requires the `full_image_support` feature"
        )]
        fn repeated_pixmaps_require_full_image_support() {
            fill(pixmap_paint(Extend::Repeat, None));
        }

        #[test]
        #[should_panic(
            expected = "extended image sampling requires the `full_image_support` feature"
        )]
        fn alpha_mask_tinted_pixmaps_require_full_image_support() {
            fill(pixmap_paint(
                Extend::Pad,
                Some(Tint {
                    color: Color::BLACK,
                    mode: TintMode::AlphaMask,
                }),
            ));
        }
    }
}
