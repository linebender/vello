// Copyright 2025 the Vello Authors and the Parley Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Vello CPU glyph rendering backend.
//!
//! Provides [`GlyphAtlas`] (atlas backed by per-page [`Pixmap`]s) and the
//! [`GlyphRenderer`](glifo::GlyphRenderer) implementation that rasterises glyphs
//! into CPU-accessible pixel buffers.
//!
//! The key difference from the GPU backend is that atlas pages are owned as
//! [`Arc<Pixmap>`]s here, so the CPU renderer can read pixels directly without
//! any GPU upload step.

use crate::{
    Clip, FillDraw, ImageSource, Layer, MaskRef, Pixmap, RasterizerSettings, RenderContext,
    RenderMode, RenderSettings, Resources, StrokeDraw, TargetInit, kurbo, peniko,
};
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt::Debug;
use core::ops::RangeInclusive;
use glifo::atlas::{
    AtlasConfig, AtlasSlot, GlyphAtlas, GlyphCacheConfig, ImageCache, PendingClearRect,
};
use glifo::{AtlasCacher, DrawSink, GlyphMaintenance, GlyphRunBackend};
use glifo::{Glyph, renderer};
use kurbo::{Affine, Stroke};
use peniko::BlendMode;
use vello_common::encode::EncodedPaint;
use vello_common::fearless_simd::Level;
use vello_common::mask::OwnedMask;

#[derive(Debug)]
pub(crate) struct GlyphAtlasResources {
    pub(crate) glyph_atlas: GlyphAtlas,
    pub(crate) image_cache: ImageCache,
    /// Draws glyphs into the atlas pages; created when the first glyph is drawn.
    pub(crate) glyph_renderer: Option<Box<RenderContext>>,
    /// One `Pixmap` per atlas page, grown on demand.
    // It's a bit annoying to have this in an `Arc`, but it needs to be this way. During fine
    // rasterization, we need to be able to easily clone the atlas page so that it can be shared
    // across multiple threads. However, we also need to be able to mutate the pixmap to
    // sync new glyphs. The way this is achieved is by calling `Arc::get_mut` when syncing
    // (at this point, the pixmap isn't shared anywhere else). During fine rasterization, the
    // image registry borrows the pages and hands out clones of them, which are dropped before
    // rasterization returns, so that the pages are uniquely owned again for the next sync.
    pub(crate) pixmaps: Vec<Arc<Pixmap>>,
    /// Drawn for cached glyph paints whose atlas entry was evicted since the scene was encoded: a
    /// transparent pixel, so that such glyphs draw nothing.
    pub(crate) evicted_entry: Arc<Pixmap>,
    /// Width of each atlas page in pixels.
    page_width: u16,
    /// Height of each atlas page in pixels.
    page_height: u16,
    level: Level,
}

impl GlyphAtlasResources {
    pub(crate) fn with_config(
        atlas_config: AtlasConfig,
        level: Level,
        eviction_config: GlyphCacheConfig,
    ) -> Self {
        let (page_width, page_height) = atlas_config.atlas_size;
        Self {
            glyph_atlas: GlyphAtlas::with_config(eviction_config),
            image_cache: ImageCache::new_with_config(atlas_config),
            glyph_renderer: None,
            pixmaps: Vec::new(),
            evicted_entry: Arc::new(Pixmap::new(1, 1)),
            page_width,
            page_height,
            level,
        }
    }

    pub(crate) fn maintain(&mut self) {
        self.glyph_atlas.maintain(&mut self.image_cache);
    }
}

/// Ensure a pixmap exists for the given page, creating it if needed.
fn ensure_page(
    pixmaps: &mut Vec<Arc<Pixmap>>,
    page_width: u16,
    page_height: u16,
    page_index: usize,
) {
    while pixmaps.len() <= page_index {
        pixmaps.push(Arc::new(Pixmap::new(page_width, page_height)));
    }
}

impl Resources {
    pub(crate) fn prepare_glyph_cache(
        &mut self,
        render_mode: RenderMode,
        encoded_paints: &[EncodedPaint],
    ) {
        let Some(glyph_resources) = self.glyph_resources.as_mut() else {
            return;
        };
        // Keep the glyphs that the scene draws cached, however long ago it was encoded.
        for paint in encoded_paints {
            if let EncodedPaint::Image(image) = paint
                && let ImageSource::Atlas(image_id) = image.source
            {
                glyph_resources.glyph_atlas.mark_used(image_id);
            }
        }
        self.sync_glyph_cache(render_mode);
    }

    pub(crate) fn after_glyph_render(&mut self) {
        self.rendered_since_glyph_maintenance = true;
        if self.glyph_maintenance == GlyphMaintenance::PerRender {
            self.maintain_glyphs();
        }
    }

    /// Run one glyph cache maintenance pass; see [`GlyphMaintenance`].
    ///
    /// A pass without a render since the previous pass does nothing. With
    /// [`GlyphMaintenance::PerRender`], every render runs its own pass, so calling this is not
    /// needed.
    pub fn maintain_glyphs(&mut self) {
        // Every render writes the glyphs encoded before it into the atlas, so a pass never evicts
        // a glyph whose atlas writes are still pending (as long as `max_entry_age` is at least 1;
        // the renderers use 64).
        if !core::mem::take(&mut self.rendered_since_glyph_maintenance) {
            return;
        }

        self.glyph_prep_cache.maintain();
        if let Some(glyph_resources) = self.glyph_resources.as_mut() {
            glyph_resources.maintain();
            self.clear_evicted_glyph_atlas_regions();
        }
    }

    fn ensure_glyph_resources(&mut self, level: Level) {
        if self.glyph_resources.is_none() {
            self.glyph_resources = Some(GlyphAtlasResources::with_config(
                self.memory_settings.glyph_atlas_config,
                level,
                GlyphCacheConfig::default(),
            ));
        }
    }

    /// Upload all pending bitmaps, rasterize pending outline/COLR glyphs, etc.
    fn sync_glyph_cache(&mut self, render_mode: RenderMode) {
        let glyph_resources = self
            .glyph_resources
            .as_mut()
            .expect("glyph atlas resources must exist before syncing");

        // Upload all pending bitmap glyphs to the image atlas.
        for upload in glyph_resources.glyph_atlas.drain_pending_uploads() {
            let page_index = upload.atlas_slot.page_index as usize;
            ensure_page(
                &mut glyph_resources.pixmaps,
                glyph_resources.page_width,
                glyph_resources.page_height,
                page_index,
            );
            let pixmap = Arc::get_mut(&mut glyph_resources.pixmaps[page_index])
                .expect("atlas pixmap should be uniquely owned during bitmap upload");
            copy_pixmap_to_atlas(
                &upload.pixmap,
                pixmap,
                upload.atlas_slot.x,
                upload.atlas_slot.y,
                upload.atlas_slot.width,
                upload.atlas_slot.height,
            );
        }

        // Draw all new COLR/outline glyphs into the render context, and then composite them into the
        // existing atlas page.
        glyph_resources
            .glyph_atlas
            .replay_pending_atlas_commands(|recorder| {
                let page_index = recorder.page_index as usize;
                ensure_page(
                    &mut glyph_resources.pixmaps,
                    glyph_resources.page_width,
                    glyph_resources.page_height,
                    page_index,
                );
                let page = Arc::get_mut(&mut glyph_resources.pixmaps[page_index])
                    .expect("atlas page pixmap must be uniquely owned during replay");
                let glyph_renderer = glyph_resources
                    .glyph_renderer
                    .get_or_insert_with(|| {
                        Box::new(RenderContext::new_with(
                            glyph_resources.page_width,
                            glyph_resources.page_height,
                            RenderSettings {
                                level: glyph_resources.level,
                                num_threads: 0,
                            },
                        ))
                    })
                    .as_mut();

                glyph_renderer.reset();
                renderer::replay_atlas_commands(
                    &mut recorder.commands,
                    &mut GlyphTarget {
                        ctx: glyph_renderer,
                        mask: None,
                    },
                );
                glyph_renderer.flush();
                glyph_renderer.render_with(
                    page,
                    &mut Self::default(),
                    RasterizerSettings {
                        render_mode,
                        target_init: TargetInit::SrcOver,
                        ..Default::default()
                    },
                );

                Ok::<(), core::convert::Infallible>(())
            })
            .unwrap_or_else(|error| match error {});
    }

    fn clear_evicted_glyph_atlas_regions(&mut self) {
        let glyph_resources = self
            .glyph_resources
            .as_mut()
            .expect("glyph atlas resources must exist before clearing");
        for clear in glyph_resources.glyph_atlas.drain_pending_clear_rects() {
            let pixmap = Arc::get_mut(&mut glyph_resources.pixmaps[clear.page_index as usize])
                .expect("atlas pixmap should be uniquely owned during region clearing");
            clear_pixmap_region(pixmap, clear);
        }
    }
}

#[doc(hidden)]
#[derive(Debug)]
pub struct CpuGlyphRunBackend<'a> {
    pub ctx: &'a mut RenderContext,
    pub resources: &'a mut Resources,
    pub atlas_cache_enabled: bool,
    pub mask: Option<OwnedMask>,
}

impl<'a> CpuGlyphRunBackend<'a> {
    fn render_glyphs<Glyphs, R>(
        self,
        run: glifo::GlyphRun<'a>,
        glyphs: Glyphs,
        render: impl FnOnce(&mut glifo::GlyphRunRenderer<'a, 'a, Glyphs>, &mut GlyphTarget<'_>) -> R,
    ) -> R
    where
        Glyphs: Iterator<Item = Glyph> + Clone,
    {
        let atlas_cacher = if self.atlas_cache_enabled {
            self.resources
                .ensure_glyph_resources(self.ctx.render_settings.level);
            let glyph_resources = self
                .resources
                .glyph_resources
                .as_mut()
                .expect("glyph atlas resources must exist after initialization");
            AtlasCacher::Enabled(
                &mut glyph_resources.glyph_atlas,
                &mut glyph_resources.image_cache,
            )
        } else {
            AtlasCacher::Disabled
        };

        let mut glyph_run = run.build(
            glyphs,
            self.resources.glyph_prep_cache.as_mut(),
            atlas_cacher,
        );
        render(
            &mut glyph_run,
            &mut GlyphTarget {
                ctx: self.ctx,
                mask: self.mask,
            },
        )
    }
}

impl<'a> GlyphRunBackend<'a> for CpuGlyphRunBackend<'a> {
    fn atlas_cache(mut self, enabled: bool) -> Self {
        self.atlas_cache_enabled = enabled;
        self
    }

    fn fill_glyphs<Glyphs>(
        self,
        run: glifo::GlyphRun<'a>,
        glyphs: Glyphs,
    ) -> Result<(), glifo::GlyphRenderError>
    where
        Glyphs: Iterator<Item = Glyph> + Clone,
    {
        self.render_glyphs(run, glyphs, |glyph_run, target| {
            glyph_run.fill_glyphs(target)
        })
    }

    fn stroke_glyphs<Glyphs>(
        self,
        run: glifo::GlyphRun<'a>,
        stroke: &Stroke,
        glyphs: Glyphs,
    ) -> Result<(), glifo::GlyphRenderError>
    where
        Glyphs: Iterator<Item = Glyph> + Clone,
    {
        self.render_glyphs(run, glyphs, |glyph_run, target| {
            glyph_run.stroke_glyphs(stroke, target)
        })
    }

    fn render_decoration<Glyphs>(
        self,
        run: glifo::GlyphRun<'a>,
        glyphs: Glyphs,
        x_range: RangeInclusive<f32>,
        baseline_y: f32,
        offset: f32,
        size: f32,
        buffer: f32,
    ) where
        Glyphs: Iterator<Item = Glyph> + Clone,
    {
        self.render_glyphs(run, glyphs, |glyph_run, target| {
            glyph_run.render_decoration(x_range, baseline_y, offset, size, buffer, target);
        });
    }
}

/// A glyph run builder.
pub type GlyphRunBuilder<'a> = glifo::GlyphRunBuilder<'a, CpuGlyphRunBackend<'a>>;

/// Zero out a rectangular region in the atlas pixmap.
///
/// Necessary because atlas rendering uses `SrcOver` blending,
/// so stale pixels from evicted glyphs would bleed through if not cleared.
fn clear_pixmap_region(dst: &mut Pixmap, rect: PendingClearRect) {
    let dst_stride = dst.width() as usize;
    let dst_data = dst.data_as_u8_slice_mut();
    let clear_width = rect.width as usize;
    let clear_height = rect.height as usize;

    for y in 0..clear_height {
        let row_start = ((rect.y as usize + y) * dst_stride + rect.x as usize) * 4;
        let row_end = row_start + clear_width * 4;
        dst_data[row_start..row_end].fill(0);
    }
}

/// Copy bitmap glyph pixels into a rectangular region of an atlas page.
fn copy_pixmap_to_atlas(
    src: &Pixmap,
    dst: &mut Pixmap,
    dst_x: u16,
    dst_y: u16,
    width: u16,
    height: u16,
) {
    let copy_width = width as usize;
    let copy_height = height as usize;
    let src_stride = src.width() as usize;
    let dst_stride = dst.width() as usize;

    let src_data = src.data_as_u8_slice();
    let dst_data = dst.data_as_u8_slice_mut();

    for y in 0..copy_height {
        let src_row_start = y * src_stride * 4;
        let src_row_end = src_row_start + copy_width * 4;
        let dst_row_start = ((dst_y as usize + y) * dst_stride + dst_x as usize) * 4;
        let dst_row_end = dst_row_start + copy_width * 4;

        dst_data[dst_row_start..dst_row_end].copy_from_slice(&src_data[src_row_start..src_row_end]);
    }
}

#[derive(Debug)]
pub(crate) struct GlyphTarget<'a> {
    ctx: &'a mut RenderContext,
    mask: Option<OwnedMask>,
}

impl DrawSink for GlyphTarget<'_> {
    #[inline]
    fn fill(&mut self, draw: FillDraw<'_>) {
        self.ctx.fill(FillDraw {
            mask: self.mask.as_ref().map(MaskRef::from),
            ..draw
        });
    }

    #[inline]
    fn push_clip_layer(&mut self, clip: Clip<'_>, transform: Affine) {
        let layer = Layer::default().with_clip(clip);
        self.ctx.push_layer(layer, transform);
    }

    #[inline]
    fn push_clip(&mut self, clip: Clip<'_>, transform: Affine) {
        self.ctx.push_clip(clip, transform);
    }

    #[inline]
    fn push_blend_layer(&mut self, blend_mode: BlendMode) {
        let layer = Layer::default().with_blend_mode(blend_mode);
        self.ctx.push_layer(layer, Affine::IDENTITY);
    }

    #[inline]
    fn pop_layer(&mut self) {
        self.ctx.pop_layer();
    }

    #[inline]
    fn pop_clip(&mut self) {
        self.ctx.pop_clip();
    }

    #[inline]
    fn width(&self) -> u16 {
        self.ctx.width()
    }

    #[inline]
    fn height(&self) -> u16 {
        self.ctx.height()
    }
}

impl glifo::GlyphRenderer for GlyphTarget<'_> {
    #[inline]
    fn stroke(&mut self, draw: StrokeDraw<'_>) {
        self.ctx.stroke(StrokeDraw {
            mask: self.mask.as_ref().map(MaskRef::from),
            ..draw
        });
    }

    #[inline]
    fn atlas_image_source(&self, atlas_slot: &AtlasSlot) -> ImageSource {
        ImageSource::Atlas(atlas_slot.image_id)
    }

    #[inline]
    fn atlas_paint_transform(&self, atlas_slot: &AtlasSlot) -> Affine {
        Affine::translate((-(atlas_slot.x as f64), -(atlas_slot.y as f64)))
    }
}

/// Debug utilities for visualizing glyph bounds during rasterization.
#[cfg(debug_assertions)]
#[allow(
    dead_code,
    unreachable_pub,
    clippy::trivially_copy_pass_by_ref,
    reason = "debug-only utilities called manually during development"
)]
mod debug {
    use core::sync::atomic::{AtomicUsize, Ordering};

    use crate::kurbo::Rect;
    use crate::peniko;
    use crate::{FillDraw, RenderContext};
    use glifo::atlas::RasterMetrics;

    static COLOR_INDEX: AtomicUsize = AtomicUsize::new(0);

    /// Twelve semi-transparent rotating colours for distinguishing adjacent
    /// glyph bounds. Each call to [`fill_glyph_bounds`] advances the index.
    const COLORS: [peniko::Color; 12] = [
        peniko::Color::new([1.0, 0.0, 0.0, 0.5]), // Red
        peniko::Color::new([0.0, 1.0, 0.0, 0.5]), // Green
        peniko::Color::new([0.0, 0.0, 1.0, 0.5]), // Blue
        peniko::Color::new([1.0, 1.0, 0.0, 0.5]), // Yellow
        peniko::Color::new([1.0, 0.0, 1.0, 0.5]), // Magenta
        peniko::Color::new([0.0, 1.0, 1.0, 0.5]), // Cyan
        peniko::Color::new([1.0, 0.5, 0.0, 0.5]), // Orange
        peniko::Color::new([0.5, 0.0, 1.0, 0.5]), // Purple
        peniko::Color::new([0.0, 1.0, 0.5, 0.5]), // Mint
        peniko::Color::new([1.0, 0.5, 0.5, 0.5]), // Pink
        peniko::Color::new([0.5, 1.0, 0.5, 0.5]), // Light green
        peniko::Color::new([0.5, 0.5, 1.0, 0.5]), // Light blue
    ];

    /// Fill the glyph's pixel bounds with the next rotating debug colour.
    /// Call before rendering the actual glyph content to visualise the extent.
    pub fn fill_glyph_bounds(renderer: &mut RenderContext, raster_metrics: &RasterMetrics) {
        let idx = COLOR_INDEX.fetch_add(1, Ordering::Relaxed) % COLORS.len();
        renderer.fill(FillDraw::new(
            Rect::new(
                0.0,
                0.0,
                raster_metrics.width as f64,
                raster_metrics.height as f64,
            ),
            COLORS[idx],
        ));
    }
}
