// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Basic render operations.

use crate::RenderMode;
use crate::dispatch::Dispatcher;
#[cfg(feature = "multithreading")]
use crate::dispatch::multi_threaded::MultiThreadedDispatcher;
#[cfg(feature = "text")]
use crate::text::{GlyphAtlasResources, GlyphRunBuilder};
#[cfg(feature = "text")]
use glifo::{AtlasConfig, GlyphMaintenance, GlyphPrepCache, HintCacheConfig};

use crate::dispatch::single_threaded::SingleThreadedDispatcher;
use crate::kurbo::{PathEl, Point};
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use vello_common::blurred_rounded_rect::painted_rect;
use vello_common::color::{AlphaColor, Srgb};
use vello_common::draw::{BlurredRoundedRectDraw, Clip, DrawShape, FillDraw, Layer, StrokeDraw};
use vello_common::encode::{EncodeExt, EncodedPaint};
use vello_common::fearless_simd::Level;
use vello_common::filter::FilterData;
use vello_common::image_cache::ImageCache;
use vello_common::kurbo::{Affine, BezPath, Rect};
use vello_common::mask::OwnedMask;
use vello_common::paint::{BrushRef, ImageId, ImageResolver, PaintHandle, PaintRef};
use vello_common::peniko::Fill;
use vello_common::pixmap::{Pixmap, PixmapMut};
use vello_common::reset::ResetOptions;
use vello_common::util::into_fast_path_rect;

/// Persistent resources required by Vello CPU for rendering.
///
/// You should create one such instance per renderer.
#[derive(Debug, Default)]
pub struct Resources {
    #[cfg(feature = "text")]
    pub(crate) glyph_prep_cache: GlyphPrepCache,
    // Will be initialized lazily on first use.
    #[cfg(feature = "text")]
    pub(crate) glyph_resources: Option<GlyphAtlasResources>,
    #[cfg(feature = "text")]
    pub(crate) memory_settings: MemorySettings,
    #[cfg(feature = "text")]
    pub(crate) glyph_maintenance: GlyphMaintenance,
    /// Whether a render happened since the last glyph cache maintenance pass.
    #[cfg(feature = "text")]
    pub(crate) rendered_since_glyph_maintenance: bool,
}

/// Settings controlling how much memory the [`Resources`] use.
#[cfg(feature = "text")]
#[derive(Copy, Clone, Debug, Default)]
pub struct MemorySettings {
    /// Configuration for the atlas holding cached glyphs.
    ///
    /// Each page is a [`Pixmap`] of `atlas_size`, allocated when the first glyph is stored in it.
    pub glyph_atlas_config: AtlasConfig,
}

impl Resources {
    /// Create a new set of renderer resources.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a new set of renderer resources whose glyph hinting cache uses `config`.
    #[cfg(feature = "text")]
    pub fn with_hint_cache_config(config: HintCacheConfig) -> Self {
        Self {
            glyph_prep_cache: GlyphPrepCache::with_hint_cache_config(config),
            ..Self::default()
        }
    }

    /// Set how much memory the resources use.
    ///
    /// The glyph atlas reads these settings when it is created, the first time a glyph run is
    /// drawn with atlas caching; later calls don't change it. A zero atlas dimension is raised to
    /// one, and `initial_atlas_count` is capped at `max_atlases`.
    #[cfg(feature = "text")]
    #[must_use]
    pub fn with_memory_settings(mut self, mut memory_settings: MemorySettings) -> Self {
        let glyph_atlas_config = &mut memory_settings.glyph_atlas_config;
        let (width, height) = glyph_atlas_config.atlas_size;
        glyph_atlas_config.atlas_size = (width.max(1), height.max(1));
        glyph_atlas_config.initial_atlas_count = glyph_atlas_config
            .initial_atlas_count
            .min(glyph_atlas_config.max_atlases);
        self.memory_settings = memory_settings;
        self
    }

    /// Set when these resources run glyph cache maintenance. The default is
    /// [`GlyphMaintenance::PerRender`]; with [`GlyphMaintenance::Explicit`], call
    /// [`Resources::maintain_glyphs`] once per frame.
    #[cfg(feature = "text")]
    #[must_use]
    pub fn with_glyph_maintenance(mut self, glyph_maintenance: GlyphMaintenance) -> Self {
        self.glyph_maintenance = glyph_maintenance;
        self
    }

    pub(crate) fn before_render(
        &mut self,
        render_mode: RenderMode,
        encoded_paints: &[EncodedPaint],
    ) {
        #[cfg(feature = "text")]
        self.prepare_glyph_cache(render_mode, encoded_paints);

        #[cfg(not(feature = "text"))]
        let _ = (render_mode, encoded_paints);
    }

    pub(crate) fn after_render(&mut self) {
        #[cfg(feature = "text")]
        self.after_glyph_render();
    }

    /// The images that the `ImageSource::Atlas` paints of scenes rendered with these resources
    /// name.
    pub(crate) fn image_registry(&self) -> ImageRegistry<'_> {
        #[cfg(feature = "text")]
        if let Some(glyph_resources) = &self.glyph_resources {
            return ImageRegistry {
                glyph_atlas: Some(GlyphAtlasImages {
                    image_cache: &glyph_resources.image_cache,
                    pages: &glyph_resources.pixmaps,
                    evicted_entry: &glyph_resources.evicted_entry,
                }),
            };
        }

        ImageRegistry::default()
    }
}

/// How the destination pixmap is initialized before rendering.
pub type TargetInit = vello_common::TargetInit<AlphaColor<Srgb>>;

/// The pixel format to assume for the destination pixmap.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum PixelFormat {
    /// Premultiplied RGBA8.
    #[default]
    Rgba8,
}

/// Settings used when rasterizing a scene into a pixmap.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RasterizerSettings {
    /// Whether to prioritize speed or quality when rendering.
    ///
    /// For most cases (especially for real-time rendering), it is highly recommended to set
    /// this to [`RenderMode::OptimizeSpeed`]. If color accuracy is a more significant concern,
    /// then you can set this to [`RenderMode::OptimizeQuality`].
    ///
    /// Currently, the only difference this makes is that when choosing [`RenderMode::OptimizeSpeed`],
    /// rasterization will happen using u8/u16,
    /// while [`RenderMode::OptimizeQuality`] will use a f32-based pipeline.
    pub render_mode: RenderMode,
    /// How the destination is initialized before drawing.
    pub target_init: TargetInit,
    /// Pixel format of the destination.
    pub pixel_format: PixelFormat,
    /// Offset in destination pixels where the render context origin is placed.
    ///
    /// See [`RenderContext::render_with`] for more information.
    pub offset: (i32, i32),
}

impl Default for RasterizerSettings {
    fn default() -> Self {
        Self {
            render_mode: RenderMode::OptimizeSpeed,
            target_init: TargetInit::Clear(AlphaColor::TRANSPARENT),
            pixel_format: PixelFormat::Rgba8,
            offset: (0, 0),
        }
    }
}

/// A render context for CPU-based 2D graphics rendering.
///
/// This is the main entry point for drawing operations.
#[derive(Debug)]
pub struct RenderContext {
    /// Width of the render target in pixels.
    pub(crate) width: u16,
    /// Height of the render target in pixels.
    pub(crate) height: u16,
    /// Temporary path buffer to avoid repeated allocations.
    pub(crate) temp_path: BezPath,
    pub(crate) encoded_paints: Vec<EncodedPaint>,
    pub(crate) render_settings: RenderSettings,
    dispatcher: Box<dyn Dispatcher>,
}

/// Settings to apply to the render context.
#[derive(Copy, Clone, Debug)]
pub struct RenderSettings {
    /// The SIMD level that should be used for rendering operations.
    pub level: Level,
    /// The number of worker threads that should be used for rendering. Only has an effect
    /// if the `multithreading` feature is active.
    pub num_threads: u16,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            level: Level::try_detect().unwrap_or(Level::baseline()),
            #[cfg(feature = "multithreading")]
            num_threads: (std::thread::available_parallelism()
                .unwrap()
                .get()
                .saturating_sub(1) as u16)
                .min(8),
            #[cfg(not(feature = "multithreading"))]
            num_threads: 0,
        }
    }
}

impl RenderContext {
    /// Create a new render context with the given width and height in pixels.
    pub fn new(width: u16, height: u16) -> Self {
        Self::new_with(width, height, RenderSettings::default())
    }

    /// Create a new render context with specific settings.
    pub fn new_with(width: u16, height: u16, settings: RenderSettings) -> Self {
        #[cfg(feature = "multithreading")]
        let dispatcher: Box<dyn Dispatcher> = if settings.num_threads == 0 {
            Box::new(SingleThreadedDispatcher::new(width, height, settings.level))
        } else {
            Box::new(MultiThreadedDispatcher::new(
                width,
                height,
                settings.num_threads,
                settings.level,
            ))
        };

        #[cfg(not(feature = "multithreading"))]
        let dispatcher: Box<dyn Dispatcher> =
            { Box::new(SingleThreadedDispatcher::new(width, height, settings.level)) };

        Self {
            width,
            height,
            dispatcher,
            render_settings: settings,
            temp_path: BezPath::new(),
            encoded_paints: vec![],
        }
    }

    fn path_transform(&self, transform: Affine) -> Affine {
        self.dispatcher.root_transform() * transform
    }

    fn encode_paint(&mut self, paint: PaintRef<'_>, path_transform: Affine) -> Option<PaintHandle> {
        let transform = path_transform * paint.transform;
        match paint.brush {
            BrushRef::Solid(s) => Some(s.into()),
            BrushRef::Gradient(g) => {
                // TODO: Add caching?
                g.encode_into(&mut self.encoded_paints, transform, None)
            }
            BrushRef::Image(i) => i
                .image
                .encode_into(&mut self.encoded_paints, transform, i.tint),
        }
    }

    /// Fill a shape.
    pub fn fill(&mut self, draw: FillDraw<'_>) {
        let transform = self.path_transform(draw.transform);
        let Some(encoded) = self.encode_paint(draw.paint, transform) else {
            return;
        };
        let blend_mode = draw.paint.blend_mode;
        let mask = draw.mask.map(OwnedMask::from);

        match draw.shape {
            DrawShape::Rect(rect) => {
                // Fast path: Use optimized rect filling if we have no skew in the path transform
                // and anti-aliasing is enabled.
                // TODO: Maybe also support no anti-aliasing in the fast path
                if let Some(transformed_rect) =
                    into_fast_path_rect(rect, &transform, draw.aliasing_threshold)
                {
                    self.dispatcher
                        .fill_rect_fast(&transformed_rect, encoded, blend_mode, mask);
                } else {
                    // Fall back to path-based rendering for rotated/skewed transforms.
                    self.rect_to_temp_path(&rect);
                    self.dispatcher.fill_path(
                        &self.temp_path,
                        draw.fill_rule,
                        transform,
                        encoded,
                        blend_mode,
                        draw.aliasing_threshold,
                        mask,
                    );
                }
            }
            DrawShape::Path(path) => {
                self.dispatcher.fill_path(
                    path,
                    draw.fill_rule,
                    transform,
                    encoded,
                    blend_mode,
                    draw.aliasing_threshold,
                    mask,
                );
            }
        }
    }

    /// Stroke a shape.
    pub fn stroke(&mut self, draw: StrokeDraw<'_>) {
        let transform = self.path_transform(draw.transform);
        let Some(encoded) = self.encode_paint(draw.paint, transform) else {
            return;
        };
        let path = match draw.shape {
            DrawShape::Rect(rect) => {
                self.rect_to_temp_path(&rect);
                &self.temp_path
            }
            DrawShape::Path(path) => path,
        };
        self.dispatcher.stroke_path(
            path,
            draw.stroke,
            transform,
            encoded,
            draw.paint.blend_mode,
            draw.aliasing_threshold,
            draw.mask.map(OwnedMask::from),
        );
    }

    fn rect_to_temp_path(&mut self, rect: &Rect) {
        self.temp_path.truncate(0);
        self.temp_path
            .push(PathEl::MoveTo(Point::new(rect.x0, rect.y0)));
        self.temp_path
            .push(PathEl::LineTo(Point::new(rect.x1, rect.y0)));
        self.temp_path
            .push(PathEl::LineTo(Point::new(rect.x1, rect.y1)));
        self.temp_path
            .push(PathEl::LineTo(Point::new(rect.x0, rect.y1)));
        self.temp_path.push(PathEl::ClosePath);
    }

    /// Fill a blurred rounded rectangle.
    pub fn fill_blurred_rounded_rect(&mut self, draw: BlurredRoundedRectDraw<'_>) {
        let shape = &draw.shape;
        let transform = self.path_transform(draw.transform);
        let Some(encoded) = shape.encode_into(&mut self.encoded_paints, transform, draw.inverted)
        else {
            return;
        };

        let path = match draw.path {
            Some(path) => path,
            None => {
                let inflated_rect = painted_rect(shape.rect, shape.std_dev);
                self.rect_to_temp_path(&inflated_rect);
                &self.temp_path
            }
        };
        self.dispatcher.fill_path(
            path,
            draw.fill_rule,
            transform,
            encoded,
            draw.blend_mode,
            None,
            draw.mask.map(OwnedMask::from),
        );
    }

    /// Creates a builder for drawing a run of glyphs that have the same attributes.
    #[cfg(feature = "text")]
    pub fn glyph_run<'a>(
        &'a mut self,
        resources: &'a mut Resources,
        font: &crate::peniko::FontData,
        paint: impl Into<PaintRef<'a>>,
        transform: Affine,
        mask: Option<vello_common::draw::MaskRef<'_>>,
    ) -> GlyphRunBuilder<'a> {
        glifo::GlyphRunBuilder::new(
            font.clone(),
            transform,
            paint.into(),
            crate::text::CpuGlyphRunBackend {
                ctx: self,
                resources,
                atlas_cache_enabled: false,
                mask: mask.map(OwnedMask::from),
            },
        )
    }

    /// Push a new layer with the given transform.
    ///
    /// The transform applies to both the clip and the filter of the layer, but not to its mask.
    ///
    /// # Panics
    ///
    /// Panics if the layer has a filter and this context uses multi-threaded rendering.
    pub fn push_layer(&mut self, layer: Layer<'_>, transform: Affine) {
        let mask = layer.mask.map(OwnedMask::from);
        let opacity = layer.opacity.clamp(0.0, 1.0);
        let layer_transform = self.path_transform(transform);
        let filter_data = layer
            .filter
            .map(|filter| FilterData::new(filter, layer_transform));

        let clip_path = match layer.clip.map(|clip| clip.shape) {
            Some(DrawShape::Rect(rect)) => {
                // TODO: Retain the rect directly.
                self.rect_to_temp_path(&rect);
                Some(&self.temp_path)
            }
            Some(DrawShape::Path(path)) => Some(path),
            None => None,
        };
        self.dispatcher.push_layer(
            clip_path,
            layer.clip.map_or(Fill::NonZero, |clip| clip.fill_rule),
            layer_transform,
            layer.blend_mode,
            opacity,
            layer.clip.and_then(|clip| clip.aliasing_threshold),
            mask,
            filter_data,
        );
    }

    /// Pop the last-pushed layer.
    ///
    /// # Panics
    ///
    /// Panics if clips pushed inside the layer have not been popped.
    pub fn pop_layer(&mut self) {
        self.dispatcher.pop_layer();
    }

    /// Reset the render context.
    pub fn reset(&mut self) {
        self.dispatcher.reset(self.width, self.height);
        self.encoded_paints.clear();
    }

    /// Reset the render context according to `options`.
    pub fn reset_with(&mut self, options: ResetOptions) {
        let (width, height) = options.size.unwrap_or((self.width, self.height));
        if options.shrink {
            *self = Self::new_with(width, height, self.render_settings);
        } else {
            self.width = width;
            self.height = height;
            self.reset();
        }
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
                    self.dispatcher.push_clip_rect(&rect);
                } else {
                    self.rect_to_temp_path(&rect);
                    self.dispatcher.push_clip_path(
                        &self.temp_path,
                        clip.fill_rule,
                        transform,
                        clip.aliasing_threshold,
                    );
                }
            }
            DrawShape::Path(path) => {
                self.dispatcher.push_clip_path(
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
        self.dispatcher.pop_clip();
    }

    /// Flush any pending operations.
    ///
    /// This is a no-op when using the single-threaded render mode, and can be ignored.
    /// For multi-threaded rendering, you _have_ to call this before rasterizing, otherwise
    /// the program will panic.
    pub fn flush(&mut self) {
        self.dispatcher.flush();
    }

    /// Render the current context into a target using default rasterizer settings.
    ///
    /// See the documentation of [`RenderContext::render_with`] for more information.
    pub fn render<'a>(&self, target: impl Into<PixmapMut<'a>>, resources: &mut Resources) {
        self.render_with(target, resources, RasterizerSettings::default());
    }

    /// Render the current context into a target using custom rasterizer settings.
    ///
    /// See the documentation of [`RasterizerSettings`] to understand the tunable parameters for
    /// rasterization.
    ///
    /// There is an important note to make about render sizes. [`RenderContext`] can be configured with
    /// a specific width/height, but so can [`Pixmap`]. In the vast majority of cases, you will simply
    /// want to configure them both to have the same size. However, it _is_ very much possible for them
    /// to have different sizes, which can be useful in certain situations. In principle, the size
    /// that you specify when creating a [`RenderContext`] defines the bound of the scene itself. Any
    /// content that is to the top/left of (0, 0) and to the right/bottom of (width/height) will be
    /// removed. However, the offset in [`RasterizerSettings`] as well as the width/height of
    /// the [`PixmapMut`] define at which location the scene will be rasterized into, and allows
    /// for further clipping certain parts of the scene away. The semantics are defined as follows:
    ///
    /// 1. [`RasterizerSettings::offset`] defines the where the top-left corner will be positioned
    ///    on the pixmap, assuming a y-down coordinate system. In most cases (0, 0) will be the
    ///    appropriate choice, but other values are certainly sensible. For example, if you want to
    ///    implement a custom glyph-atlas, you can construct the scene assuming (0, 0) as the origin
    ///    and then position the glyphs at rasterization time using this feature.
    ///
    /// 2. In case the pixmap width/height is larger than the offset plus the width/height of the
    ///    [`RenderContext`], any remaining rows/columns are simply treated as padding (**however**,
    ///    when using [`TargetInit::Clear`], then the _whole_ destination pixmap will
    ///    be cleared to the requested color, not just the area covered by the scene). One potential reason for doing this
    ///    is that certain platforms, for example macOS, require a specific byte stride for buffers.
    ///    For example, let's say that a byte stride of 128 is imposed by the platform, but the actual
    ///    size of the scene you are drawing is only 20x20. In this case, you can create a pixmap
    ///    of size 32x20, and the last 12 columns are essentially treated as padding.
    ///
    /// 3. In case the width/height of the pixmap is _smaller_ than the offset + width/height of the
    ///    scene, then anything that exceeds the pixmap boundaries is simply cut off. This can be useful
    ///    if for some reason you only want to rasterize a small cut-out of the original scene.
    ///    Negative offsets cut off the top/left in the same way.
    ///
    /// Rendering keeps the cached glyphs that the context draws in the glyph atlas of `resources`,
    /// as encoding them does. Glyphs that no context has drawn for a number of glyph cache
    /// maintenance passes (one per render by default) are evicted; a context that draws evicted
    /// glyphs draws nothing, or parts of other glyphs, in their place until it is encoded again.
    pub fn render_with<'a>(
        &self,
        target: impl Into<PixmapMut<'a>>,
        resources: &mut Resources,
        settings: RasterizerSettings,
    ) {
        // TODO: Maybe we should move those checks into the dispatcher.
        assert!(
            !self.dispatcher.has_layers(),
            "some layers haven't been popped yet"
        );

        resources.before_render(settings.render_mode, &self.encoded_paints);
        let mut target = target.into();
        let target_fully_covered = settings.offset == (0, 0)
            && self.width >= target.width()
            && self.height >= target.height();
        // If the scene covers the whole pixmap than packing will take care
        // of clearing everything anyway, so no reason to clear it explicitly
        // here.
        if let TargetInit::Clear(color) = settings.target_init
            && !target_fully_covered
        {
            let color = color.premultiply().to_rgba8().to_u32();
            let data = target.data_mut();
            if color == 0 {
                data.fill(0);
            } else {
                // TODO: Optimize with SIMD? Unfortunately we can't just cast to u32 and use
                // `fill` because the user-provided slice might not have the correct alignment.
                let color = color.to_ne_bytes();
                for pixel in data.as_chunks_mut::<4>().0 {
                    pixel.copy_from_slice(&color);
                }
            }
        }

        // The background is always isolated, so we don't need to worry about destructive
        // blend modes.
        match settings.target_init {
            TargetInit::Clear(color) => {
                target.set_may_have_transparency(color.components[3] != 1.0);
            }
            // Whatever is the current hint can be preserved.
            TargetInit::SrcOver => {}
        }

        self.dispatcher.rasterize(
            target,
            self.width,
            self.height,
            settings,
            &self.encoded_paints,
            &resources.image_registry(),
        );
        resources.after_render();
    }

    /// Return the width of the scene.
    pub fn width(&self) -> u16 {
        self.width
    }

    /// Return the height of the scene.
    pub fn height(&self) -> u16 {
        self.height
    }

    /// Return the render settings used by the `RenderContext`.
    pub fn render_settings(&self) -> &RenderSettings {
        &self.render_settings
    }

    /// Whether rendering is currently configured to run in multi-threaded mode.
    pub fn is_multi_threaded(&self) -> bool {
        self.dispatcher.is_multi_threaded()
    }
}

/// Registry that maps opaque [`ImageId`]s to [`Pixmap`] data.
///
/// Used by [`RenderContext`] to resolve `ImageSource::Atlas` at rasterization time. Such a paint
/// names the glyph atlas entry of a cached glyph, which resolves to the atlas page it is in.
#[derive(Debug, Default)]
pub(crate) struct ImageRegistry<'a> {
    /// `None` before the first glyph is cached.
    glyph_atlas: Option<GlyphAtlasImages<'a>>,
}

/// The images of the glyph atlas.
#[derive(Clone, Copy, Debug)]
struct GlyphAtlasImages<'a> {
    /// Maps an atlas entry to its page.
    image_cache: &'a ImageCache,
    pages: &'a [Arc<Pixmap>],
    /// Drawn for an entry that is no longer in the atlas.
    evicted_entry: &'a Arc<Pixmap>,
}

impl ImageResolver for ImageRegistry<'_> {
    fn resolve(&self, id: ImageId) -> Option<Arc<Pixmap>> {
        let glyph_atlas = self.glyph_atlas?;
        let page = match glyph_atlas.image_cache.get(id) {
            Some(entry) => glyph_atlas.pages.get(entry.atlas_id.as_u32() as usize)?,
            None => glyph_atlas.evicted_entry,
        };
        Some(Arc::clone(page))
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "text")]
    use crate::peniko::{Blob, FontData};
    use crate::{
        FillDraw, Layer, RasterizerSettings, RenderContext, ResetOptions, Resources, TargetInit,
    };
    #[cfg(feature = "text")]
    use alloc::sync::Arc;
    use alloc::vec;
    #[cfg(feature = "text")]
    use glifo::Glyph;
    #[cfg(feature = "text")]
    use glifo::GlyphMaintenance;
    use vello_common::color::PremulRgba8;
    use vello_common::color::palette::css::{BLACK, BLUE, RED};
    use vello_common::kurbo::{Affine, Rect, Shape};
    use vello_common::peniko::ImageAlphaType;
    use vello_common::pixmap::{PixelMetadata, Pixmap, PixmapMut};
    use vello_common::tile::Tile;

    const GRAY: PremulRgba8 = PremulRgba8 {
        r: 9,
        g: 10,
        b: 11,
        a: 255,
    };

    fn red_pixel() -> PremulRgba8 {
        RED.premultiply().to_rgba8()
    }

    fn blue_pixel() -> PremulRgba8 {
        BLUE.premultiply().to_rgba8()
    }

    fn transparent_pixel() -> PremulRgba8 {
        PremulRgba8::from_u32(0)
    }

    fn solid_pixmap(width: u16, height: u16, color: PremulRgba8) -> Pixmap {
        Pixmap::from_parts(
            bytemuck::cast_vec(vec![color; usize::from(width) * usize::from(height)]),
            width,
            height,
            PixelMetadata::new(ImageAlphaType::AlphaPremultiplied, color.a != 255),
        )
    }

    fn red_rect_context(width: u16, height: u16, rect: Rect) -> RenderContext {
        let mut ctx = RenderContext::new(width, height);
        ctx.fill(FillDraw::new(rect, RED));
        ctx.flush();
        ctx
    }

    #[test]
    fn clip_overflow() {
        let mut ctx = RenderContext::new(100, 100);

        for _ in 0..(usize::from(u16::MAX) + 1).div_ceil(usize::from(Tile::HEIGHT * Tile::WIDTH)) {
            ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 1.0, 1.0), BLACK));
        }

        let clip = Rect::new(20.0, 20.0, 180.0, 180.0).to_path(0.1);
        let layer = Layer::default().with_clip(&clip);
        ctx.push_layer(layer, Affine::IDENTITY);
        ctx.pop_layer();
        ctx.flush();
    }

    fn pop_outer_clip_inside_layer(num_threads: u16) {
        let mut ctx = RenderContext::new_with(
            10,
            10,
            crate::RenderSettings {
                num_threads,
                ..Default::default()
            },
        );
        ctx.push_clip(Rect::new(0.0, 0.0, 5.0, 5.0), Affine::IDENTITY);
        ctx.push_layer(Layer::default().with_opacity(0.5), Affine::IDENTITY);
        ctx.pop_clip();
    }

    fn pop_layer_with_inner_clip(num_threads: u16) {
        let mut ctx = RenderContext::new_with(
            10,
            10,
            crate::RenderSettings {
                num_threads,
                ..Default::default()
            },
        );
        ctx.push_layer(Layer::default().with_opacity(0.5), Affine::IDENTITY);
        ctx.push_clip(Rect::new(0.0, 0.0, 5.0, 5.0), Affine::IDENTITY);
        ctx.pop_layer();
    }

    #[test]
    #[should_panic(
        expected = "a clip pushed outside the current layer must not be popped inside it"
    )]
    fn pop_clip_pushed_outside_layer_panics() {
        pop_outer_clip_inside_layer(0);
    }

    #[test]
    #[should_panic(expected = "clips pushed inside a layer must be popped before the layer")]
    fn pop_layer_with_active_inner_clip_panics() {
        pop_layer_with_inner_clip(0);
    }

    #[cfg(feature = "multithreading")]
    #[test]
    #[should_panic(
        expected = "a clip pushed outside the current layer must not be popped inside it"
    )]
    fn multithreaded_pop_clip_pushed_outside_layer_panics() {
        pop_outer_clip_inside_layer(1);
    }

    #[cfg(feature = "multithreading")]
    #[test]
    #[should_panic(expected = "clips pushed inside a layer must be popped before the layer")]
    fn multithreaded_pop_layer_with_active_inner_clip_panics() {
        pop_layer_with_inner_clip(1);
    }

    #[test]
    fn render_with_offset_clears_pixels_outside_scene() {
        let ctx = red_rect_context(2, 2, Rect::new(0.0, 0.0, 2.0, 2.0));
        let mut resources = Resources::new();
        let mut pixmap = solid_pixmap(4, 3, GRAY);

        ctx.render_with(
            &mut pixmap,
            &mut resources,
            RasterizerSettings {
                offset: (1, 1),
                ..Default::default()
            },
        );

        for y in 0..3 {
            for x in 0..4 {
                let expected = if (1..=2).contains(&x) && (1..=2).contains(&y) {
                    red_pixel()
                } else {
                    transparent_pixel()
                };

                assert_eq!(pixmap.sample(x, y), expected, "pixel at ({x}, {y})");
            }
        }
    }

    #[test]
    fn render_clips_scene_to_target_bounds() {
        let ctx = red_rect_context(3, 3, Rect::new(0.0, 0.0, 3.0, 3.0));
        let mut resources = Resources::new();
        let mut pixmap = solid_pixmap(4, 4, GRAY);

        ctx.render_with(
            &mut pixmap,
            &mut resources,
            RasterizerSettings {
                offset: (2, 1),
                ..Default::default()
            },
        );

        for y in 0..4 {
            for x in 0..4 {
                let expected = if (2..=3).contains(&x) && (1..=3).contains(&y) {
                    red_pixel()
                } else {
                    transparent_pixel()
                };
                assert_eq!(pixmap.sample(x, y), expected, "pixel at ({x}, {y})");
            }
        }
    }

    #[test]
    fn render_into_padded_pixmap() {
        let ctx = red_rect_context(2, 2, Rect::new(0.0, 0.0, 2.0, 2.0));
        let mut resources = Resources::new();
        let mut pixmap = solid_pixmap(4, 2, GRAY);

        ctx.render(&mut pixmap, &mut resources);

        for y in 0..2 {
            for x in 0..4 {
                let expected = if x < 2 {
                    red_pixel()
                } else {
                    transparent_pixel()
                };
                assert_eq!(pixmap.sample(x, y), expected, "pixel at ({x}, {y})");
            }
        }
    }

    #[test]
    fn reset_with_size_updates_scene_size() {
        for shrink in [false, true] {
            let mut ctx = RenderContext::new(8, 4);
            let mut resources = Resources::new();
            let mut pixmap = Pixmap::new(4, 8);

            ctx.reset_with(ResetOptions {
                size: Some((4, 8)),
                shrink,
            });
            assert_eq!(ctx.width(), 4);
            assert_eq!(ctx.height(), 8);

            ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 4.0, 8.0), BLUE));
            ctx.flush();
            ctx.render(&mut pixmap, &mut resources);

            for y in 0..8 {
                for x in 0..4 {
                    assert_eq!(pixmap.sample(x, y), blue_pixel(), "pixel at ({x}, {y})");
                }
            }
        }
    }

    #[test]
    fn render_into_raw_buffer() {
        let ctx = red_rect_context(2, 1, Rect::new(0.0, 0.0, 2.0, 1.0));
        let mut resources = Resources::new();
        let mut buffer = vec![0; 3 * 2 * 4];
        for pixel in buffer.as_chunks_mut::<4>().0 {
            pixel.copy_from_slice(&[GRAY.r, GRAY.g, GRAY.b, GRAY.a]);
        }

        {
            let pixmap = PixmapMut::new(3, 2, &mut buffer).unwrap();
            ctx.render_with(
                pixmap,
                &mut resources,
                RasterizerSettings {
                    offset: (1, 1),
                    ..Default::default()
                },
            );
        }

        let expected = [
            transparent_pixel(),
            transparent_pixel(),
            transparent_pixel(),
            transparent_pixel(),
            red_pixel(),
            red_pixel(),
        ];
        for (&pixel, expected) in buffer.as_chunks::<4>().0.iter().zip(expected) {
            assert_eq!(pixel, [expected.r, expected.g, expected.b, expected.a]);
        }
    }

    #[test]
    fn pixmap_mut_validates_buffer_length() {
        let mut short_buffer = vec![0; 3 * 2 * 4 - 1];
        assert!(PixmapMut::new(3, 2, &mut short_buffer).is_none());

        let mut exact_buffer = vec![0; 3 * 2 * 4];
        assert!(PixmapMut::new(3, 2, &mut exact_buffer).is_some());
    }

    #[test]
    fn render_preserves_target_under_opaque_draw() {
        let ctx = red_rect_context(2, 1, Rect::new(0.0, 0.0, 1.0, 1.0));
        let mut resources = Resources::new();
        let mut pixmap = solid_pixmap(2, 1, blue_pixel());

        ctx.render_with(
            &mut pixmap,
            &mut resources,
            RasterizerSettings {
                target_init: TargetInit::SrcOver,
                ..Default::default()
            },
        );

        assert_eq!(pixmap.sample(0, 0), red_pixel());
        assert_eq!(pixmap.sample(1, 0), blue_pixel());
    }

    #[test]
    fn render_preserves_target_under_translucent_draw() {
        let mut ctx = RenderContext::new(1, 1);
        ctx.fill(FillDraw::new(
            Rect::new(0.0, 0.0, 1.0, 1.0),
            RED.with_alpha(0.5),
        ));
        ctx.flush();

        let mut resources = Resources::new();
        let mut pixmap = solid_pixmap(1, 1, blue_pixel());

        ctx.render_with(
            &mut pixmap,
            &mut resources,
            RasterizerSettings {
                target_init: TargetInit::SrcOver,
                ..Default::default()
            },
        );

        assert_eq!(
            pixmap.sample(0, 0),
            PremulRgba8 {
                r: 128,
                g: 0,
                b: 127,
                a: 255,
            }
        );
    }

    #[test]
    fn opaque_clear_updates_target_transparency_hint() {
        let mut ctx = RenderContext::new(1, 1);
        ctx.flush();
        let mut resources = Resources::new();
        let mut pixmap = Pixmap::new(1, 1);

        ctx.render_with(
            &mut pixmap,
            &mut resources,
            RasterizerSettings {
                target_init: TargetInit::Clear(BLUE),
                ..Default::default()
            },
        );

        assert!(!pixmap.may_have_transparency());
        assert_eq!(pixmap.sample(0, 0), blue_pixel());
    }

    #[test]
    fn translucent_clear_updates_target_transparency_hint() {
        let mut ctx = RenderContext::new(1, 1);
        ctx.flush();
        let mut resources = Resources::new();
        let mut pixmap = solid_pixmap(1, 1, blue_pixel());
        let clear_color = RED.with_alpha(0.5);

        ctx.render_with(
            &mut pixmap,
            &mut resources,
            RasterizerSettings {
                target_init: TargetInit::Clear(clear_color),
                ..Default::default()
            },
        );

        assert!(pixmap.may_have_transparency());
        assert_eq!(pixmap.sample(0, 0), clear_color.premultiply().to_rgba8());
    }

    #[cfg(feature = "multithreading")]
    #[test]
    fn multithreaded_crash_after_reset() {
        use crate::{Level, RasterizerSettings, RenderMode, RenderSettings};

        let mut pixmap = Pixmap::new(200, 200);
        let settings = RenderSettings {
            level: Level::try_detect().unwrap_or(Level::baseline()),
            num_threads: 1,
        };
        let rasterizer_settings = RasterizerSettings {
            render_mode: RenderMode::OptimizeQuality,
            ..Default::default()
        };

        let mut resources = Resources::new();
        let mut ctx = RenderContext::new_with(200, 200, settings);
        ctx.reset();
        ctx.fill(FillDraw::new(
            &Rect::new(0.0, 0.0, 100.0, 100.0).to_path(0.1),
            BLACK,
        ));
        ctx.flush();
        ctx.render_with(&mut pixmap, &mut resources, rasterizer_settings);
        ctx.flush();
        ctx.render_with(&mut pixmap, &mut resources, rasterizer_settings);
    }

    #[cfg(feature = "multithreading")]
    #[test]
    fn multithreaded_render_empty_frame_after_reset() {
        use crate::RenderSettings;

        let mut ctx = RenderContext::new_with(
            100,
            100,
            RenderSettings {
                num_threads: 4,
                ..Default::default()
            },
        );
        let mut resources = Resources::new();
        let mut pixmap = Pixmap::new(100, 100);

        ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 100.0, 100.0), BLACK));
        ctx.flush();
        ctx.render(&mut pixmap, &mut resources);

        ctx.reset();
        ctx.flush();
        ctx.render(&mut pixmap, &mut resources);
    }

    #[cfg(feature = "multithreading")]
    #[test]
    fn multithreaded_push_clip_before_draw() {
        use crate::RenderSettings;

        let mut ctx = RenderContext::new_with(
            100,
            100,
            RenderSettings {
                num_threads: 1,
                ..Default::default()
            },
        );
        let clip = Rect::new(0.0, 0.0, 50.0, 50.0).to_path(0.1);

        // Just make sure we don't panic.
        ctx.push_clip(&clip, Affine::IDENTITY);
        ctx.flush();
        ctx.pop_clip();
        ctx.flush();
    }

    #[cfg(feature = "multithreading")]
    #[test]
    fn multithreaded_reset_with_pending_tasks() {
        use crate::RenderSettings;

        let mut ctx = RenderContext::new_with(
            100,
            100,
            RenderSettings {
                num_threads: 4,
                ..Default::default()
            },
        );

        // Note: This test only works if we draw enough rectangles
        // to trigger a batch send.
        for _ in 0..300 {
            ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 100., 100.0), BLACK));
        }

        ctx.reset();
    }

    #[cfg(feature = "multithreading")]
    #[test]
    fn multithreaded_drop_with_pending_tasks() {
        use crate::RenderSettings;

        for _ in 0..10 {
            let mut ctx = RenderContext::new_with(
                100,
                100,
                RenderSettings {
                    num_threads: 4,
                    ..Default::default()
                },
            );

            // Note: This test only works if we draw enough rectangles
            // to trigger a batch send.
            for _ in 0..300 {
                ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 100., 100.0), BLACK));
            }

            drop(ctx);
        }
    }

    #[cfg(feature = "text")]
    #[test]
    fn glyph_atlas_resources_are_lazy() {
        const ROBOTO_FONT: &[u8] = include_bytes!("../../assets/roboto/Roboto-Regular.ttf");

        let font = FontData::new(Blob::new(Arc::new(ROBOTO_FONT)), 0);
        let glyphs = [Glyph {
            id: 1,
            x: 0.0,
            y: 0.0,
        }];

        let mut resources = Resources::new();
        let mut ctx = RenderContext::new(100, 100);

        ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 10.0, 10.0), BLACK));
        ctx.fill(FillDraw::new(
            &Rect::new(10.0, 10.0, 20.0, 20.0).to_path(0.1),
            BLACK,
        ));
        ctx.glyph_run(&mut resources, &font, BLACK, Affine::IDENTITY, None)
            .fill_glyphs(glyphs.into_iter())
            .unwrap();

        assert!(resources.glyph_resources.is_none());

        ctx.glyph_run(&mut resources, &font, BLACK, Affine::IDENTITY, None)
            .atlas_cache(true)
            .fill_glyphs(glyphs.into_iter())
            .unwrap();

        assert!(resources.glyph_resources.is_some());
    }

    #[cfg(feature = "text")]
    #[test]
    fn glyph_atlas_renderer_is_created_when_a_glyph_is_drawn_into_the_atlas() {
        const ROBOTO_FONT: &[u8] = include_bytes!("../../assets/roboto/Roboto-Regular.ttf");

        let font = FontData::new(Blob::new(Arc::new(ROBOTO_FONT)), 0);
        let glyphs = [Glyph {
            id: 40,
            x: 20.0,
            y: 50.0,
        }];

        let mut resources = Resources::new();
        let mut ctx = RenderContext::new(100, 100);
        ctx.glyph_run(&mut resources, &font, BLACK, Affine::IDENTITY, None)
            .font_size(40.0)
            .atlas_cache(true)
            .fill_glyphs(glyphs.into_iter())
            .unwrap();

        let glyph_resources = resources.glyph_resources.as_ref().unwrap();
        assert!(glyph_resources.glyph_renderer.is_none());

        ctx.flush();
        let mut pixmap = Pixmap::new(100, 100);
        ctx.render(&mut pixmap, &mut resources);

        let glyph_resources = resources.glyph_resources.as_ref().unwrap();
        assert!(glyph_resources.glyph_renderer.is_some());
    }

    #[cfg(feature = "text")]
    #[test]
    fn cached_glyphs_evicted_after_encoding_draw_nothing() {
        use crate::RenderSettings;

        const ROBOTO_FONT: &[u8] = include_bytes!("../../assets/roboto/Roboto-Regular.ttf");

        let font = FontData::new(Blob::new(Arc::new(ROBOTO_FONT)), 0);
        let glyphs = [Glyph {
            id: 44,
            x: 10.0,
            y: 60.0,
        }];

        // The thread count only has an effect with the `multithreading` feature.
        for num_threads in [0, 2] {
            let settings = RenderSettings {
                num_threads,
                ..RenderSettings::default()
            };
            let mut resources = Resources::new();
            let mut stale = RenderContext::new_with(100, 100, settings);
            stale
                .glyph_run(&mut resources, &font, BLACK, Affine::IDENTITY, None)
                .font_size(50.0)
                .atlas_cache(true)
                .fill_glyphs(glyphs.into_iter())
                .unwrap();
            stale.flush();

            // Renders of another context age the glyph out of the atlas.
            let mut empty = RenderContext::new_with(100, 100, settings);
            empty.flush();
            let mut target = Pixmap::new(100, 100);
            for _ in 0..256 {
                empty.render(&mut target, &mut resources);
            }

            stale.render(&mut target, &mut resources);
            assert!(target.data_as_u8_slice().iter().all(|&byte| byte == 0));
        }
    }

    #[cfg(feature = "text")]
    #[test]
    fn memory_settings_set_glyph_atlas_page_size() {
        use crate::{AtlasConfig, HintCacheConfig, MemorySettings};

        const ROBOTO_FONT: &[u8] = include_bytes!("../../assets/roboto/Roboto-Regular.ttf");

        let font = FontData::new(Blob::new(Arc::new(ROBOTO_FONT)), 0);
        let glyphs = [Glyph {
            id: 40,
            x: 20.0,
            y: 50.0,
        }];
        let glyph_atlas_config = AtlasConfig {
            atlas_size: (512, 256),
            ..AtlasConfig::default()
        };

        let mut resources = Resources::with_hint_cache_config(HintCacheConfig::default())
            .with_memory_settings(MemorySettings { glyph_atlas_config });
        let mut ctx = RenderContext::new(100, 100);
        ctx.glyph_run(&mut resources, &font, BLACK, Affine::IDENTITY, None)
            .font_size(40.0)
            .atlas_cache(true)
            .fill_glyphs(glyphs.into_iter())
            .unwrap();
        ctx.flush();
        let mut pixmap = Pixmap::new(100, 100);
        ctx.render(&mut pixmap, &mut resources);

        let glyph_resources = resources.glyph_resources.as_ref().unwrap();
        assert_eq!(glyph_resources.pixmaps.len(), 1);
        assert_eq!(
            (
                glyph_resources.pixmaps[0].width(),
                glyph_resources.pixmaps[0].height()
            ),
            (512, 256)
        );
    }

    #[cfg(feature = "text")]
    #[test]
    fn memory_settings_are_normalized() {
        use crate::{AtlasConfig, MemorySettings};

        let resources = Resources::new().with_memory_settings(MemorySettings {
            glyph_atlas_config: AtlasConfig {
                atlas_size: (0, 64),
                initial_atlas_count: 4,
                max_atlases: 2,
                ..AtlasConfig::default()
            },
        });

        let config = resources.memory_settings.glyph_atlas_config;
        assert_eq!(config.atlas_size, (1, 64));
        assert_eq!(config.initial_atlas_count, 2);
    }

    #[cfg(all(feature = "text", not(feature = "png")))]
    const SBIX_FONT: &[u8] = include_bytes!("../../assets/sbix/sbix.ttf");

    /// Returns a solid red image with the size of the PNG image.
    #[cfg(all(feature = "text", not(feature = "png")))]
    fn red_image_for_png(png_data: &[u8]) -> Arc<Pixmap> {
        // The width and height are big-endian `u32`s at offsets 16 and 20 of the `IHDR` chunk.
        let read_u16 = |offset: usize| u16::from_be_bytes([png_data[offset], png_data[offset + 1]]);
        Arc::new(solid_pixmap(read_u16(18), read_u16(22), red_pixel()))
    }

    /// Draws the `sbix` glyph for "A", whose outline encloses no area, and returns the rendered
    /// pixels that aren't transparent.
    #[cfg(all(feature = "text", not(feature = "png")))]
    fn painted_sbix_pixels(
        font: &FontData,
        resources: &mut Resources,
        atlas_cache: bool,
        provider: &dyn glifo::BitmapGlyphProvider,
    ) -> vec::Vec<PremulRgba8> {
        let glyphs = [Glyph {
            id: 2,
            x: 20.0,
            y: 80.0,
        }];
        let mut ctx = RenderContext::new(100, 100);
        ctx.glyph_run(resources, font, BLACK, Affine::IDENTITY, None)
            .font_size(64.0)
            .hint(false)
            .atlas_cache(atlas_cache)
            .bitmap_provider(provider)
            .fill_glyphs(glyphs.into_iter())
            .unwrap();
        ctx.flush();
        let mut pixmap = Pixmap::new(100, 100);
        ctx.render(&mut pixmap, resources);
        pixmap
            .data()
            .iter()
            .copied()
            .filter(|pixel| pixel.a != 0)
            .collect()
    }

    #[cfg(all(feature = "text", not(feature = "png")))]
    #[test]
    fn png_bitmap_glyph_is_drawn_from_provided_image_without_png_support() {
        let font = FontData::new(Blob::new(Arc::new(SBIX_FONT)), 0);
        let no_image = |_: &glifo::BitmapGlyphRequest<'_>| glifo::BitmapGlyphImage::Unavailable;
        let red_image = |request: &glifo::BitmapGlyphRequest<'_>| {
            glifo::BitmapGlyphImage::Ready(red_image_for_png(request.png_data))
        };

        for atlas_cache in [false, true] {
            let painted = painted_sbix_pixels(&font, &mut Resources::new(), atlas_cache, &no_image);
            assert!(painted.is_empty(), "atlas cache {atlas_cache}");

            let painted =
                painted_sbix_pixels(&font, &mut Resources::new(), atlas_cache, &red_image);
            assert!(!painted.is_empty(), "atlas cache {atlas_cache}");
            assert!(
                painted.iter().all(|pixel| pixel.g == 0 && pixel.b == 0),
                "atlas cache {atlas_cache}"
            );
        }
    }

    #[cfg(all(feature = "text", not(feature = "png")))]
    #[test]
    fn png_bitmap_glyph_is_drawn_once_its_image_is_provided_without_png_support() {
        let font = FontData::new(Blob::new(Arc::new(SBIX_FONT)), 0);
        let mut resources = Resources::new();
        let ready = core::cell::Cell::new(false);
        let provider = |request: &glifo::BitmapGlyphRequest<'_>| {
            if ready.get() {
                glifo::BitmapGlyphImage::Ready(red_image_for_png(request.png_data))
            } else {
                glifo::BitmapGlyphImage::Pending
            }
        };

        assert!(painted_sbix_pixels(&font, &mut resources, true, &provider).is_empty());
        ready.set(true);
        assert!(!painted_sbix_pixels(&font, &mut resources, true, &provider).is_empty());
    }

    #[cfg(feature = "text")]
    #[test]
    fn explicit_glyph_maintenance() {
        const ROBOTO_FONT: &[u8] = include_bytes!("../../assets/roboto/Roboto-Regular.ttf");

        let font = FontData::new(Blob::new(Arc::new(ROBOTO_FONT)), 0);
        let glyphs = [Glyph {
            id: 44,
            x: 10.0,
            y: 60.0,
        }];
        let draw_glyphs = |resources: &mut Resources| {
            let mut ctx = RenderContext::new(100, 100);
            ctx.glyph_run(resources, &font, BLACK, Affine::IDENTITY, None)
                .font_size(50.0)
                .atlas_cache(true)
                .fill_glyphs(glyphs.into_iter())
                .unwrap();
            ctx.flush();
            ctx
        };
        let cached_glyphs = |resources: &Resources| {
            resources
                .glyph_resources
                .as_ref()
                .unwrap()
                .glyph_atlas
                .len()
        };

        let mut expected = Pixmap::new(100, 100);
        let mut reference_resources = Resources::new();
        draw_glyphs(&mut reference_resources).render(&mut expected, &mut reference_resources);
        assert!(expected.data_as_u8_slice().iter().any(|&byte| byte != 0));

        let mut resources = Resources::new().with_glyph_maintenance(GlyphMaintenance::Explicit);
        let ctx = draw_glyphs(&mut resources);
        let mut empty = RenderContext::new(100, 100);
        empty.flush();

        // The scene is rendered for the first time after many renders of another one.
        let mut target = Pixmap::new(100, 100);
        for _ in 0..200 {
            empty.render(&mut target, &mut resources);
        }
        ctx.render(&mut target, &mut resources);
        assert_eq!(target.data_as_u8_slice(), expected.data_as_u8_slice());

        // Only the first pass follows a render.
        for _ in 0..200 {
            resources.maintain_glyphs();
        }
        assert_eq!(cached_glyphs(&resources), 1);

        for _ in 0..128 {
            empty.render(&mut target, &mut resources);
            resources.maintain_glyphs();
        }
        assert_eq!(cached_glyphs(&resources), 0);
    }
}
