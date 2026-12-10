// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests for the image atlas of the GPU renderers, which cached glyphs and pixmaps share, with an
//! atlas of a single small page and renders that fail, which `#[vello_test]` can't set up.

use std::sync::Arc;

use vello_common::color::palette::css::{BLUE, RED};
use vello_common::kurbo::{Affine, Rect};
use vello_common::paint::{Image, ImageSource, TextureRegion};
use vello_common::peniko::ImageSampler;
use vello_common::pixmap::Pixmap;
use vello_gpu::{
    AtlasConfig, MemorySettings, RenderError, RenderSettings, Resources, Scene, TextureId,
};

use crate::util::layout_glyphs_roboto;

/// The size of the scenes and of the atlas's only page.
const SIZE: u16 = 64;

/// A renderer whose image atlas is a single page of `SIZE`×`SIZE` pixels, with its resources.
trait AtlasRenderer {
    fn resources(&mut self) -> &mut Resources;

    /// Render `scene` and read the result back.
    fn render(&mut self, scene: &Scene) -> Result<Vec<u8>, RenderError>;
}

fn settings() -> RenderSettings {
    RenderSettings::default().with_memory_settings(MemorySettings {
        glyph_atlas_config: AtlasConfig {
            atlas_size: (SIZE, SIZE),
            max_atlases: 1,
            ..AtlasConfig::default()
        },
        ..MemorySettings::default()
    })
}

/// Draw a cached "H" at `font_size`. At 60 pixels, it takes 37×48 pixels of the atlas page.
fn draw_glyph(scene: &mut Scene, resources: &mut Resources, font_size: f32) {
    let (font, glyphs) = layout_glyphs_roboto("H", font_size);
    scene.set_paint(BLUE);
    scene.set_transform(Affine::translate((0.0, f64::from(font_size))));
    scene
        .glyph_run(resources, &font)
        .font_size(font_size)
        .atlas_cache(true)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
    scene.set_transform(Affine::IDENTITY);
}

fn draw_image(scene: &mut Scene, image: ImageSource) {
    scene.set_paint(Image {
        image,
        sampler: ImageSampler::default(),
    });
    scene.fill_rect(&Rect::new(0.0, 0.0, 30.0, 30.0));
}

fn draw_pixmap(scene: &mut Scene, pixmap: &Arc<Pixmap>) {
    draw_image(scene, ImageSource::Pixmap(Arc::clone(pixmap)));
}

/// A red pixmap of 30×30 pixels, which takes 32×32 pixels of the atlas page: it doesn't fit beside
/// a glyph drawn at 60 pixels.
fn red_pixmap() -> Arc<Pixmap> {
    let mut pixmap = Pixmap::new(30, 30);
    pixmap.data_mut().fill(RED.premultiply().to_rgba8());
    Arc::new(pixmap)
}

/// A scene that draws a pixmap wider than the atlas page, which fails when the pixmap is uploaded.
fn pixmap_larger_than_the_atlas() -> Scene {
    let mut scene = Scene::new(SIZE, SIZE);
    draw_pixmap(&mut scene, &Arc::new(Pixmap::new(SIZE + 1, 8)));
    scene
}

/// A scene that draws a texture that isn't bound, which fails after the pixmaps are uploaded.
fn unbound_texture() -> Scene {
    let mut scene = Scene::new(SIZE, SIZE);
    draw_image(
        &mut scene,
        ImageSource::external_texture(TextureId(0), TextureRegion::Full, false),
    );
    scene
}

/// A render that fails after the glyphs are in the atlas still ages the glyph cache, so that the
/// glyphs of a scene that no render draws any more are evicted.
fn renders_that_fail_age_the_glyph_cache(mut ctx: impl AtlasRenderer, failing: &Scene) {
    let mut glyph = Scene::new(SIZE, SIZE);
    draw_glyph(&mut glyph, ctx.resources(), 10.0);
    ctx.render(&glyph).unwrap();

    // Twice as many renders as a glyph that no scene uses stays cached for.
    let config = glifo::GlyphCacheConfig::default();
    for _ in 0..2 * (config.max_entry_age + config.eviction_frequency) {
        assert!(
            ctx.render(failing).is_err(),
            "the scene should fail to render"
        );
    }

    let error = ctx.render(&glyph).err();
    assert!(
        matches!(error, Some(RenderError::MissingAtlasEntry(_))),
        "the glyph should have been evicted, got {error:?}"
    );
}

/// A pixmap takes the atlas space of a cached glyph that the scene doesn't draw. The glyph's
/// region is cleared: a glyph cached into it later draws as on an empty atlas.
fn pixmap_takes_the_atlas_space_of_a_glyph_the_scene_does_not_draw(
    mut ctx: impl AtlasRenderer,
    mut fresh: impl AtlasRenderer,
) {
    let mut large_glyph = Scene::new(SIZE, SIZE);
    draw_glyph(&mut large_glyph, ctx.resources(), 60.0);
    ctx.render(&large_glyph).unwrap();

    let pixmap = red_pixmap();
    let mut pixmap_only = Scene::new(SIZE, SIZE);
    draw_pixmap(&mut pixmap_only, &pixmap);
    ctx.render(&pixmap_only).unwrap();

    // The small glyph is cached beside the pixmap, in what was the large glyph's region.
    let small_glyph_and_pixmap = |resources: &mut Resources| {
        let mut scene = Scene::new(SIZE, SIZE);
        draw_pixmap(&mut scene, &pixmap);
        draw_glyph(&mut scene, resources, 10.0);
        scene
    };
    let scene = small_glyph_and_pixmap(ctx.resources());
    let fresh_scene = small_glyph_and_pixmap(fresh.resources());
    assert!(
        ctx.render(&scene).unwrap() == fresh.render(&fresh_scene).unwrap(),
        "the small glyph draws differently than on fresh resources"
    );
}

/// A render that fails still ages the glyph cache, so that a later render can evict the glyphs
/// that the failed render cached.
fn render_that_failed_does_not_keep_its_glyphs_cached(mut ctx: impl AtlasRenderer) {
    let pixmap = red_pixmap();
    let mut glyph_and_pixmap = Scene::new(SIZE, SIZE);
    draw_glyph(&mut glyph_and_pixmap, ctx.resources(), 60.0);
    draw_pixmap(&mut glyph_and_pixmap, &pixmap);
    let result = ctx.render(&glyph_and_pixmap);
    assert!(
        matches!(result, Err(RenderError::PixmapAtlasAllocation(_))),
        "the glyph and the pixmap don't fit into the atlas together, got {result:?}"
    );

    let mut pixmap_only = Scene::new(SIZE, SIZE);
    draw_pixmap(&mut pixmap_only, &pixmap);
    ctx.render(&pixmap_only).unwrap();
}

#[cfg(not(target_arch = "wasm32"))]
mod wgpu_renderer {
    use vello_gpu::{
        RenderError, RenderOptions, RenderTarget, RenderTargetConfig, Renderer, Resources, Scene,
        TextureBindings,
    };

    use super::{AtlasRenderer, SIZE, settings};
    use crate::renderer::{lock_wgpu_tests, shared_wgpu_device_queue};

    struct WgpuAtlasRenderer {
        device: wgpu::Device,
        queue: wgpu::Queue,
        renderer: Renderer,
        resources: Resources,
        target: wgpu::Texture,
    }

    impl WgpuAtlasRenderer {
        fn new() -> Self {
            let (device, queue) = shared_wgpu_device_queue();
            let format = wgpu::TextureFormat::Rgba8Unorm;
            let config = RenderTargetConfig {
                format,
                width: SIZE,
                height: SIZE,
            };
            let (renderer, resources) = Renderer::new_with(&device, &queue, &config, settings());
            let target = device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: SIZE.into(),
                    height: SIZE.into(),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            Self {
                device,
                queue,
                renderer,
                resources,
                target,
            }
        }
    }

    impl AtlasRenderer for WgpuAtlasRenderer {
        fn resources(&mut self) -> &mut Resources {
            &mut self.resources
        }

        fn render(&mut self, scene: &Scene) -> Result<Vec<u8>, RenderError> {
            let bytes_per_row = u32::from(SIZE) * 4;
            let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: u64::from(bytes_per_row) * u64::from(SIZE),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let view = self
                .target
                .create_view(&wgpu::TextureViewDescriptor::default());
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let result = self.renderer.render(
                scene,
                &mut self.resources,
                &mut encoder,
                RenderTarget {
                    view: &view,
                    depth_view: None,
                },
                &TextureBindings::new(),
                RenderOptions::default(),
            );
            encoder.copy_texture_to_buffer(
                self.target.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bytes_per_row),
                        rows_per_image: None,
                    },
                },
                self.target.size(),
            );
            self.queue.submit([encoder.finish()]);
            result?;

            readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, |result| result.unwrap());
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            let pixels = readback.slice(..).get_mapped_range().unwrap().to_vec();
            Ok(pixels)
        }
    }

    #[test]
    fn glyph_atlas_renders_failing_on_a_pixmap_larger_than_the_atlas_age_the_glyph_cache() {
        let _gpu_guard = lock_wgpu_tests();
        super::renders_that_fail_age_the_glyph_cache(
            WgpuAtlasRenderer::new(),
            &super::pixmap_larger_than_the_atlas(),
        );
    }

    #[test]
    fn glyph_atlas_renders_failing_on_an_unbound_texture_age_the_glyph_cache() {
        let _gpu_guard = lock_wgpu_tests();
        super::renders_that_fail_age_the_glyph_cache(
            WgpuAtlasRenderer::new(),
            &super::unbound_texture(),
        );
    }

    #[test]
    fn glyph_atlas_pixmap_takes_the_atlas_space_of_a_glyph_the_scene_does_not_draw() {
        let _gpu_guard = lock_wgpu_tests();
        super::pixmap_takes_the_atlas_space_of_a_glyph_the_scene_does_not_draw(
            WgpuAtlasRenderer::new(),
            WgpuAtlasRenderer::new(),
        );
    }

    #[test]
    fn glyph_atlas_render_that_failed_does_not_keep_its_glyphs_cached() {
        let _gpu_guard = lock_wgpu_tests();
        super::render_that_failed_does_not_keep_its_glyphs_cached(WgpuAtlasRenderer::new());
    }
}

#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
mod webgl_renderer {
    use vello_gpu::{
        RenderError, Resources, Scene, WebGlError, WebGlRenderOptions, WebGlRenderTarget,
        WebGlRenderer, WebGlTextureBindings,
    };
    use vello_tests::renderer::read_webgl_pixels;
    use wasm_bindgen::JsCast;
    use wasm_bindgen_test::wasm_bindgen_test;

    use super::{AtlasRenderer, SIZE, settings};

    struct WebGlAtlasRenderer {
        renderer: WebGlRenderer,
        resources: Resources,
    }

    impl WebGlAtlasRenderer {
        fn new() -> Self {
            let canvas: web_sys::HtmlCanvasElement = web_sys::window()
                .unwrap()
                .document()
                .unwrap()
                .create_element("canvas")
                .unwrap()
                .dyn_into()
                .unwrap();
            canvas.set_width(SIZE.into());
            canvas.set_height(SIZE.into());
            let (renderer, resources) = WebGlRenderer::new_with(&canvas, settings(), true).unwrap();
            Self {
                renderer,
                resources,
            }
        }
    }

    impl AtlasRenderer for WebGlAtlasRenderer {
        fn resources(&mut self) -> &mut Resources {
            &mut self.resources
        }

        fn render(&mut self, scene: &Scene) -> Result<Vec<u8>, RenderError> {
            let result = self.renderer.render(
                scene,
                &mut self.resources,
                WebGlRenderTarget::DrawingBuffer,
                &WebGlTextureBindings::new(),
                WebGlRenderOptions::default(),
            );
            match result {
                Ok(()) => Ok(read_webgl_pixels(
                    self.renderer.gl_context(),
                    None,
                    SIZE,
                    SIZE,
                )),
                Err(WebGlError::Render(error)) => Err(error),
                Err(error) => panic!("unexpected WebGL error: {error}"),
            }
        }
    }

    #[wasm_bindgen_test]
    fn glyph_atlas_renders_failing_on_a_pixmap_larger_than_the_atlas_age_the_glyph_cache() {
        super::renders_that_fail_age_the_glyph_cache(
            WebGlAtlasRenderer::new(),
            &super::pixmap_larger_than_the_atlas(),
        );
    }

    #[wasm_bindgen_test]
    fn glyph_atlas_renders_failing_on_an_unbound_texture_age_the_glyph_cache() {
        super::renders_that_fail_age_the_glyph_cache(
            WebGlAtlasRenderer::new(),
            &super::unbound_texture(),
        );
    }

    #[wasm_bindgen_test]
    fn glyph_atlas_pixmap_takes_the_atlas_space_of_a_glyph_the_scene_does_not_draw() {
        super::pixmap_takes_the_atlas_space_of_a_glyph_the_scene_does_not_draw(
            WebGlAtlasRenderer::new(),
            WebGlAtlasRenderer::new(),
        );
    }

    #[wasm_bindgen_test]
    fn glyph_atlas_render_that_failed_does_not_keep_its_glyphs_cached() {
        super::render_that_failed_does_not_keep_its_glyphs_cached(WebGlAtlasRenderer::new());
    }
}
