// Copyright 2026 the Vello Authors and the Parley Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Vello GPU glyph rendering backend.
//!
//! Provides [`GlyphAtlas`] and the [`GlyphRenderer`](glifo::GlyphRenderer)
//! implementation that draws glyphs into a [`Scene`].
//!
//! Unlike the CPU backend, no local `Pixmap` storage is allocated here — the
//! GPU renderer owns atlas textures and receives pixel data through the
//! pending-upload queue.

use core::ops::RangeInclusive;

use crate::{Clip, FillDraw, Layer, Resources, Scene, StrokeDraw};
use glifo::atlas::{PendingBitmapUpload, PendingClearRect};
use glifo::renderer::replay_atlas_commands;
use glifo::{
    AtlasCacher, AtlasSlot, DrawSink, GLYPH_PADDING, Glyph, GlyphAtlas, GlyphCacheConfig,
    GlyphMaintenance, GlyphRunBackend, ImageCache,
};
use peniko::BlendMode;
use vello_common::kurbo::{Affine, Stroke};
use vello_common::multi_atlas::{AtlasConfig, AtlasId};
use vello_common::paint::ImageSource;
use vello_common::peniko;

/// Glyph atlas cache for the GPU renderer.
#[derive(Debug)]
pub(crate) struct GlyphAtlasResources {
    pub(crate) glyph_atlas: GlyphAtlas,
    /// Draws glyphs into the atlas; created when the first glyph is drawn.
    glyph_renderer: Option<Scene>,
    /// Size of the atlas pages, which is also the size of `glyph_renderer`.
    atlas_size: (u16, u16),
}

impl GlyphAtlasResources {
    pub(crate) fn with_config(
        atlas_width: u16,
        atlas_height: u16,
        eviction_config: GlyphCacheConfig,
    ) -> Self {
        Self {
            glyph_atlas: GlyphAtlas::with_config(eviction_config),
            glyph_renderer: None,
            atlas_size: (atlas_width, atlas_height),
        }
    }

    pub(crate) fn maintain(&mut self, image_cache: &mut ImageCache) {
        self.glyph_atlas.maintain(image_cache);
    }
}

impl Resources {
    fn ensure_glyph_resources(&mut self) {
        if self.glyph_resources.is_none() {
            let (atlas_width, atlas_height) = self.image_cache.atlas_manager().config().atlas_size;
            // TODO: Use a config optionally provided by the user!
            self.glyph_resources = Some(GlyphAtlasResources::with_config(
                atlas_width,
                atlas_height,
                GlyphCacheConfig::default(),
            ));
        }
    }

    fn atlas_config(&self) -> AtlasConfig {
        *self.image_cache.atlas_manager().config()
    }

    fn atlas_count(&self) -> u32 {
        u32::try_from(self.image_cache.atlas_count()).unwrap()
    }

    fn replay_pending_atlas_commands<E>(
        &mut self,
        mut f: impl FnMut(&Scene, AtlasId) -> Result<(), E>,
    ) -> Result<(), E> {
        if let Some(glyph_resources) = self.glyph_resources.as_mut() {
            glyph_resources
                .glyph_atlas
                .replay_pending_atlas_commands(|recorder| {
                    let (width, height) = glyph_resources.atlas_size;
                    let glyph_renderer = glyph_resources
                        .glyph_renderer
                        .get_or_insert_with(|| Scene::new(width, height));
                    glyph_renderer.reset();
                    replay_atlas_commands(
                        &mut recorder.commands,
                        &mut GlyphTarget {
                            scene: glyph_renderer,
                        },
                    );
                    f(glyph_renderer, AtlasId::new(recorder.page_index))
                })?;
        }

        Ok(())
    }

    pub(crate) fn before_render<T, E>(
        &mut self,
        backend: &mut T,
        mut render_to_atlas: impl FnMut(&mut T, &Scene, u32, AtlasConfig, AtlasId) -> Result<(), E>,
        mut upload_to_atlas: impl FnMut(
            &mut T,
            &ImageCache,
            &PendingBitmapUpload,
            u16,
            u16,
        ) -> Result<(), E>,
    ) -> Result<(), E> {
        let atlas_count = self.atlas_count();
        let atlas_config = self.atlas_config();
        self.replay_pending_atlas_commands(|glyph_renderer, atlas_id| {
            render_to_atlas(backend, glyph_renderer, atlas_count, atlas_config, atlas_id)
        })?;

        const PADDING: u16 = GLYPH_PADDING;

        if let Some(glyph_resources) = self.glyph_resources.as_mut() {
            // TODO: An upload error drops all remaining pending uploads.
            for upload in glyph_resources.glyph_atlas.drain_pending_uploads() {
                let resource = self.image_cache.get(upload.image_id).unwrap();
                let dst_x = resource.offset[0] + PADDING;
                let dst_y = resource.offset[1] + PADDING;
                upload_to_atlas(backend, &self.image_cache, &upload, dst_x, dst_y)?;
            }
        }

        Ok(())
    }

    pub(crate) fn after_render(&mut self) {
        self.rendered_since_glyph_maintenance = true;
        if self.glyph_maintenance == GlyphMaintenance::PerRender {
            self.maintain_glyphs();
        }
    }

    /// Run one glyph cache maintenance pass; see [`GlyphMaintenance`].
    ///
    /// A pass without a render since the previous pass does nothing. With
    /// [`GlyphMaintenance::PerRender`], every render runs its own pass, so calling this is not
    /// needed. The atlas regions of evicted glyphs are cleared by the next render.
    pub fn maintain_glyphs(&mut self) {
        // A render that reaches the end has written every pending atlas write, and one that fails
        // before that doesn't count, so a pass never evicts a glyph whose writes are still pending
        // (as long as `max_entry_age` is at least 1; the renderers use 64).
        if !core::mem::take(&mut self.rendered_since_glyph_maintenance) {
            return;
        }

        self.glyph_prep_cache.maintain();
        if let Some(glyph_resources) = self.glyph_resources.as_mut() {
            glyph_resources.maintain(&mut self.image_cache);
        }
    }

    /// Drain the atlas regions of the glyphs evicted since the previous call.
    ///
    /// The regions are already free, so they must be cleared before anything else is written to
    /// the atlas.
    pub(crate) fn drain_evicted_glyph_regions(
        &mut self,
    ) -> impl Iterator<Item = PendingClearRect> + '_ {
        self.glyph_resources
            .iter_mut()
            .flat_map(|glyph_resources| glyph_resources.glyph_atlas.drain_pending_clear_rects())
    }
}

#[doc(hidden)]
#[derive(Debug)]
pub struct GpuGlyphRunBackend<'a> {
    pub(crate) scene: &'a mut Scene,
    pub(crate) resources: &'a mut Resources,
    pub(crate) atlas_cache_enabled: bool,
}

impl<'a> GpuGlyphRunBackend<'a> {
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
            self.resources.ensure_glyph_resources();
            let glyph_resources = self
                .resources
                .glyph_resources
                .as_mut()
                .expect("glyph atlas resources must exist after initialization");
            AtlasCacher::Enabled(
                &mut glyph_resources.glyph_atlas,
                &mut self.resources.image_cache,
            )
        } else {
            AtlasCacher::Disabled
        };

        let mut glyph_run = run.build(
            glyphs,
            self.resources.glyph_prep_cache.as_mut(),
            atlas_cacher,
        );
        render(&mut glyph_run, &mut GlyphTarget { scene: self.scene })
    }
}

impl<'a> GlyphRunBackend<'a> for GpuGlyphRunBackend<'a> {
    fn atlas_cache(mut self, enabled: bool) -> Self {
        assert!(
            !enabled || cfg!(feature = "full_image_support"),
            "glyph atlas caching requires the `full_image_support` feature"
        );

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
        self.render_glyphs(run, glyphs, |glyph_run, scene| glyph_run.fill_glyphs(scene))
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
        self.render_glyphs(run, glyphs, |glyph_run, scene| {
            glyph_run.stroke_glyphs(stroke, scene)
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
        self.render_glyphs(run, glyphs, |glyph_run, scene| {
            glyph_run.render_decoration(x_range, baseline_y, offset, size, buffer, scene);
        });
    }
}

/// A glyph run builder.
pub type GlyphRunBuilder<'a> = glifo::GlyphRunBuilder<'a, GpuGlyphRunBackend<'a>>;

#[derive(Debug)]
pub(crate) struct GlyphTarget<'a> {
    scene: &'a mut Scene,
}

impl DrawSink for GlyphTarget<'_> {
    #[inline]
    fn fill(&mut self, draw: FillDraw<'_>) {
        self.scene.fill(draw);
    }

    #[inline]
    fn push_clip_layer(&mut self, clip: Clip<'_>, transform: Affine) {
        let layer = Layer::default().with_clip(clip);
        self.scene.push_layer(layer, transform);
    }

    #[inline]
    fn push_clip(&mut self, clip: Clip<'_>, transform: Affine) {
        self.scene.push_clip(clip, transform);
    }

    #[inline]
    fn push_blend_layer(&mut self, blend_mode: BlendMode) {
        let layer = Layer::default().with_blend_mode(blend_mode);
        self.scene.push_layer(layer, Affine::IDENTITY);
    }

    #[inline]
    fn pop_layer(&mut self) {
        self.scene.pop_layer();
    }

    #[inline]
    fn pop_clip(&mut self) {
        self.scene.pop_clip();
    }

    #[inline]
    fn width(&self) -> u16 {
        self.scene.width()
    }

    #[inline]
    fn height(&self) -> u16 {
        self.scene.height()
    }
}

impl glifo::GlyphRenderer for GlyphTarget<'_> {
    #[inline]
    fn stroke(&mut self, draw: StrokeDraw<'_>) {
        self.scene.stroke(draw);
    }

    #[inline]
    fn atlas_image_source(&self, atlas_slot: &AtlasSlot) -> ImageSource {
        ImageSource::Atlas(atlas_slot.image_id)
    }

    #[inline]
    fn atlas_paint_transform(&self, _atlas_slot: &AtlasSlot) -> Affine {
        let padding = GLYPH_PADDING as f64;
        Affine::translate((-padding, -padding))
    }
}
