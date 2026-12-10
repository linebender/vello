// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests for the image atlas of the GPU renderers, which cached glyphs and pixmaps share, with an
//! atlas of a single small page and renders that fail, which `#[vello_test]` can't set up.

use std::sync::Arc;

use glifo::Glyph;
use vello_common::color::palette::css::{BLUE, RED};
use vello_common::draw::FillDraw;
use vello_common::kurbo::{Affine, Rect};
use vello_common::paint::{Image, ImageSource, TextureRegion};
use vello_common::peniko::{FontData, ImageSampler};
use vello_common::pixmap::Pixmap;
use vello_gpu::{
    AtlasConfig, MemorySettings, RenderError, RenderSettings, Resources, Scene, TextureId,
};

use crate::util::{layout_glyphs_noto_cbtf, layout_glyphs_roboto};

/// The size of the scenes and of the atlas's only page.
const SIZE: u16 = 64;

/// The size of the scenes that draw a color bitmap glyph.
const EMOJI_SCENE_SIZE: u16 = 192;

/// The size of the atlas's only page for scenes that draw a color bitmap glyph: room for a Noto
/// Color Emoji glyph (136×128 pixels) beside a pixmap of 100×190, but not below it.
const EMOJI_PAGE_SIZE: u16 = 256;

/// A renderer whose image atlas is a single page, with its resources: `SIZE`×`SIZE` pixels, as the
/// scenes, or `EMOJI_PAGE_SIZE`×`EMOJI_PAGE_SIZE` for scenes of `EMOJI_SCENE_SIZE`.
trait AtlasRenderer {
    fn resources(&mut self) -> &mut Resources;

    /// Render `scene` and read the result back.
    fn render(&mut self, scene: &Scene) -> Result<Vec<u8>, RenderError>;
}

fn settings(page_size: u16) -> RenderSettings {
    RenderSettings::default().with_memory_settings(MemorySettings {
        glyph_atlas_config: AtlasConfig {
            atlas_size: (page_size, page_size),
            max_atlases: 1,
            ..AtlasConfig::default()
        },
        ..MemorySettings::default()
    })
}

/// Draw a cached "H" at `font_size`. At 60 pixels, it takes 37×48 pixels of the atlas page.
fn draw_glyph(scene: &mut Scene, resources: &mut Resources, font_size: f32) {
    let (font, glyphs) = layout_glyphs_roboto("H", font_size);
    let transform = Affine::translate((0.0, f64::from(font_size)));
    scene
        .glyph_run(resources, &font, BLUE, transform)
        .font_size(font_size)
        .atlas_cache(true)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

fn draw_image(scene: &mut Scene, image: ImageSource) {
    let image = Image {
        image,
        sampler: ImageSampler::default(),
    };
    scene.fill(FillDraw::new(Rect::new(0.0, 0.0, 30.0, 30.0), &image));
}

fn draw_pixmap(scene: &mut Scene, pixmap: &Arc<Pixmap>) {
    draw_image(scene, ImageSource::Pixmap(Arc::clone(pixmap)));
}

/// A red pixmap of 30×30 pixels, which takes 32×32 pixels of the atlas page: it doesn't fit beside
/// a glyph drawn at 60 pixels.
fn red_pixmap() -> Arc<Pixmap> {
    red_pixmap_of(30, 30)
}

fn red_pixmap_of(width: u16, height: u16) -> Arc<Pixmap> {
    let mut pixmap = Pixmap::new(width, height);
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

/// A Noto Color Emoji glyph that glyph atlas caching draws as a pixmap rather than from the glyph
/// atlas.
#[derive(Clone, Copy, Debug)]
enum BitmapGlyph {
    /// Upright at 150 pixels, above `max_cached_font_size`.
    Large,
    /// Rotated at 100 pixels.
    Rotated,
}

/// A laid-out [`BitmapGlyph`]. Scenes encoded with the same `Emoji` use the same font.
struct Emoji {
    font: FontData,
    glyphs: Vec<Glyph>,
    font_size: f32,
    transform: Affine,
}

impl BitmapGlyph {
    fn layout(self) -> Emoji {
        let (font_size, transform) = match self {
            Self::Large => (150.0, Affine::translate((2.0, 150.0))),
            Self::Rotated => (
                100.0,
                Affine::translate((60.0, 110.0)) * Affine::rotate(0.3),
            ),
        };
        let (font, glyphs) = layout_glyphs_noto_cbtf("✅", font_size);
        Emoji {
            font,
            glyphs,
            font_size,
            transform,
        }
    }
}

fn draw_emoji(scene: &mut Scene, resources: &mut Resources, emoji: &Emoji, atlas_cache: bool) {
    scene
        .glyph_run(resources, &emoji.font, BLUE, emoji.transform)
        .font_size(emoji.font_size)
        .atlas_cache(atlas_cache)
        .fill_glyphs(emoji.glyphs.iter().copied())
        .unwrap();
}

/// Assert that the emoji in `frame`, rendered without glyph atlas caching, covers enough pixels for
/// the comparisons with it to show that it is drawn.
fn assert_emoji_is_drawn(frame: &[u8]) {
    let red = RED.premultiply().to_rgba8().to_u8_array();
    let emoji_pixels = frame
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|pixel| pixel[3] != 0 && **pixel != red)
        .count();
    assert!(
        emoji_pixels > 5000,
        "the emoji should cover more pixels, got {emoji_pixels}"
    );
}

fn assert_renders_as(result: Result<Vec<u8>, RenderError>, expected: &[u8], scene: &str) {
    match result {
        Ok(frame) => assert!(
            frame == expected,
            "{scene} draws differently than without glyph atlas caching"
        ),
        Err(error) => panic!("{scene} failed to render: {error:?}"),
    }
}

/// A bitmap glyph that glyph atlas caching draws as a pixmap is placed with the scene's other
/// pixmaps when the scene is rendered, in their order, so it fits beside a tall pixmap drawn before
/// it, as it does without caching.
fn bitmap_glyph_drawn_as_a_pixmap_fits_beside_a_tall_pixmap<R: AtlasRenderer>(
    new: impl Fn() -> R,
    glyph: BitmapGlyph,
) {
    let emoji = glyph.layout();
    let tall_pixmap = red_pixmap_of(100, 190);
    let scene = |resources: &mut Resources, atlas_cache| {
        let mut scene = Scene::new(EMOJI_SCENE_SIZE, EMOJI_SCENE_SIZE);
        draw_pixmap(&mut scene, &tall_pixmap);
        draw_emoji(&mut scene, resources, &emoji, atlas_cache);
        scene
    };
    let mut uncached = new();
    let uncached_scene = scene(uncached.resources(), false);
    let expected = uncached.render(&uncached_scene).unwrap();
    assert_emoji_is_drawn(&expected);

    let mut ctx = new();
    let cached = scene(ctx.resources(), true);
    assert_renders_as(ctx.render(&cached), &expected, "the scene");
    assert_renders_as(ctx.render(&cached), &expected, "the scene rendered again");
    let encoded_again = scene(ctx.resources(), true);
    assert_renders_as(
        ctx.render(&encoded_again),
        &expected,
        "the scene encoded again",
    );
}

/// A retained scene keeps the bitmap glyphs that glyph atlas caching draws as pixmaps: a pixmap
/// that needs their atlas space evicts them, and rendering the scene again uploads them again.
fn retained_scene_redraws_its_bitmap_glyph_after_pixmap_pressure<R: AtlasRenderer>(
    new: impl Fn() -> R,
    glyph: BitmapGlyph,
) {
    let emoji = glyph.layout();
    let scene = |resources: &mut Resources, atlas_cache| {
        let mut scene = Scene::new(EMOJI_SCENE_SIZE, EMOJI_SCENE_SIZE);
        draw_emoji(&mut scene, resources, &emoji, atlas_cache);
        scene
    };
    let mut uncached = new();
    let uncached_scene = scene(uncached.resources(), false);
    let expected = uncached.render(&uncached_scene).unwrap();
    assert_emoji_is_drawn(&expected);

    let mut ctx = new();
    let retained = scene(ctx.resources(), true);
    assert_renders_as(ctx.render(&retained), &expected, "the scene");
    // Doesn't fit beside the glyph.
    let mut large_pixmap = Scene::new(EMOJI_SCENE_SIZE, EMOJI_SCENE_SIZE);
    draw_pixmap(&mut large_pixmap, &red_pixmap_of(200, 200));
    ctx.render(&large_pixmap).unwrap();
    assert_renders_as(
        ctx.render(&retained),
        &expected,
        "the scene rendered after the pixmap took its glyph's space",
    );
}

/// Documents a limitation: a pixmap that is in the atlas and that the scene draws is never moved,
/// even when a pixmap that the scene draws before it then doesn't fit. Bitmap glyphs that glyph
/// atlas caching draws as pixmaps keep their image, and so their atlas slot, between scenes: here
/// a large glyph rendered alone leaves no room for a tall pixmap that the next scene draws before
/// it. Without caching, the glyph would be decoded again, as a new pixmap, and fit.
fn resident_bitmap_glyph_pixmap_is_not_moved_for_a_tall_pixmap(mut ctx: impl AtlasRenderer) {
    let emoji = BitmapGlyph::Large.layout();
    let mut glyph_only = Scene::new(EMOJI_SCENE_SIZE, EMOJI_SCENE_SIZE);
    draw_emoji(&mut glyph_only, ctx.resources(), &emoji, true);
    ctx.render(&glyph_only).unwrap();

    let mut scene = Scene::new(EMOJI_SCENE_SIZE, EMOJI_SCENE_SIZE);
    draw_pixmap(&mut scene, &red_pixmap_of(100, 190));
    draw_emoji(&mut scene, ctx.resources(), &emoji, true);
    let result = ctx.render(&scene);
    assert!(
        matches!(result, Err(RenderError::PixmapAtlasAllocation(_))),
        "the tall pixmap shouldn't fit beside the glyph's pixmap, got {:?}",
        result.map(|_| "a rendered frame")
    );
}

#[cfg(not(target_arch = "wasm32"))]
mod wgpu_renderer {
    use vello_gpu::{
        RenderError, RenderOptions, RenderTarget, RenderTargetConfig, Renderer, Resources, Scene,
        TextureBindings,
    };

    use super::{AtlasRenderer, BitmapGlyph, EMOJI_PAGE_SIZE, EMOJI_SCENE_SIZE, SIZE, settings};
    use crate::renderer::{lock_wgpu_tests, shared_wgpu_device_queue};

    struct WgpuAtlasRenderer {
        device: wgpu::Device,
        queue: wgpu::Queue,
        renderer: Renderer,
        resources: Resources,
        target: wgpu::Texture,
        size: u16,
    }

    impl WgpuAtlasRenderer {
        fn new() -> Self {
            Self::with_sizes(SIZE, SIZE)
        }

        /// A renderer for scenes of `size`×`size` pixels, with an image atlas of one page of
        /// `page_size`×`page_size` pixels.
        fn with_sizes(size: u16, page_size: u16) -> Self {
            let (device, queue) = shared_wgpu_device_queue();
            let format = wgpu::TextureFormat::Rgba8Unorm;
            let config = RenderTargetConfig {
                format,
                width: size,
                height: size,
            };
            let (renderer, resources) =
                Renderer::new_with(&device, &queue, &config, settings(page_size));
            let target = device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: size.into(),
                    height: size.into(),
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
                size,
            }
        }

        fn for_emoji_scenes() -> Self {
            Self::with_sizes(EMOJI_SCENE_SIZE, EMOJI_PAGE_SIZE)
        }
    }

    impl AtlasRenderer for WgpuAtlasRenderer {
        fn resources(&mut self) -> &mut Resources {
            &mut self.resources
        }

        fn render(&mut self, scene: &Scene) -> Result<Vec<u8>, RenderError> {
            let bytes_per_row = u32::from(self.size) * 4;
            let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: u64::from(bytes_per_row) * u64::from(self.size),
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

    #[test]
    fn glyph_atlas_large_bitmap_glyph_fits_beside_a_tall_pixmap() {
        let _gpu_guard = lock_wgpu_tests();
        super::bitmap_glyph_drawn_as_a_pixmap_fits_beside_a_tall_pixmap(
            WgpuAtlasRenderer::for_emoji_scenes,
            BitmapGlyph::Large,
        );
    }

    #[test]
    fn glyph_atlas_rotated_bitmap_glyph_fits_beside_a_tall_pixmap() {
        let _gpu_guard = lock_wgpu_tests();
        super::bitmap_glyph_drawn_as_a_pixmap_fits_beside_a_tall_pixmap(
            WgpuAtlasRenderer::for_emoji_scenes,
            BitmapGlyph::Rotated,
        );
    }

    #[test]
    fn glyph_atlas_retained_scene_redraws_its_large_bitmap_glyph_after_pixmap_pressure() {
        let _gpu_guard = lock_wgpu_tests();
        super::retained_scene_redraws_its_bitmap_glyph_after_pixmap_pressure(
            WgpuAtlasRenderer::for_emoji_scenes,
            BitmapGlyph::Large,
        );
    }

    #[test]
    fn glyph_atlas_retained_scene_redraws_its_rotated_bitmap_glyph_after_pixmap_pressure() {
        let _gpu_guard = lock_wgpu_tests();
        super::retained_scene_redraws_its_bitmap_glyph_after_pixmap_pressure(
            WgpuAtlasRenderer::for_emoji_scenes,
            BitmapGlyph::Rotated,
        );
    }

    #[test]
    fn glyph_atlas_resident_bitmap_glyph_pixmap_is_not_moved_for_a_tall_pixmap() {
        let _gpu_guard = lock_wgpu_tests();
        super::resident_bitmap_glyph_pixmap_is_not_moved_for_a_tall_pixmap(
            WgpuAtlasRenderer::for_emoji_scenes(),
        );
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

    use super::{AtlasRenderer, BitmapGlyph, EMOJI_PAGE_SIZE, EMOJI_SCENE_SIZE, SIZE, settings};

    struct WebGlAtlasRenderer {
        renderer: WebGlRenderer,
        resources: Resources,
        size: u16,
    }

    impl WebGlAtlasRenderer {
        fn new() -> Self {
            Self::with_sizes(SIZE, SIZE)
        }

        fn for_emoji_scenes() -> Self {
            Self::with_sizes(EMOJI_SCENE_SIZE, EMOJI_PAGE_SIZE)
        }

        /// A renderer for scenes of `size`×`size` pixels, with an image atlas of one page of
        /// `page_size`×`page_size` pixels.
        fn with_sizes(size: u16, page_size: u16) -> Self {
            let canvas: web_sys::HtmlCanvasElement = web_sys::window()
                .unwrap()
                .document()
                .unwrap()
                .create_element("canvas")
                .unwrap()
                .dyn_into()
                .unwrap();
            canvas.set_width(size.into());
            canvas.set_height(size.into());
            let (renderer, resources) =
                WebGlRenderer::new_with(&canvas, settings(page_size), true).unwrap();
            Self {
                renderer,
                resources,
                size,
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
                    self.size,
                    self.size,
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

    #[wasm_bindgen_test]
    fn glyph_atlas_large_bitmap_glyph_fits_beside_a_tall_pixmap() {
        super::bitmap_glyph_drawn_as_a_pixmap_fits_beside_a_tall_pixmap(
            WebGlAtlasRenderer::for_emoji_scenes,
            BitmapGlyph::Large,
        );
    }

    #[wasm_bindgen_test]
    fn glyph_atlas_rotated_bitmap_glyph_fits_beside_a_tall_pixmap() {
        super::bitmap_glyph_drawn_as_a_pixmap_fits_beside_a_tall_pixmap(
            WebGlAtlasRenderer::for_emoji_scenes,
            BitmapGlyph::Rotated,
        );
    }

    #[wasm_bindgen_test]
    fn glyph_atlas_retained_scene_redraws_its_large_bitmap_glyph_after_pixmap_pressure() {
        super::retained_scene_redraws_its_bitmap_glyph_after_pixmap_pressure(
            WebGlAtlasRenderer::for_emoji_scenes,
            BitmapGlyph::Large,
        );
    }

    #[wasm_bindgen_test]
    fn glyph_atlas_retained_scene_redraws_its_rotated_bitmap_glyph_after_pixmap_pressure() {
        super::retained_scene_redraws_its_bitmap_glyph_after_pixmap_pressure(
            WebGlAtlasRenderer::for_emoji_scenes,
            BitmapGlyph::Rotated,
        );
    }

    #[wasm_bindgen_test]
    fn glyph_atlas_resident_bitmap_glyph_pixmap_is_not_moved_for_a_tall_pixmap() {
        super::resident_bitmap_glyph_pixmap_is_not_moved_for_a_tall_pixmap(
            WebGlAtlasRenderer::for_emoji_scenes(),
        );
    }
}
