// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use std::collections::HashMap;
use std::sync::Arc;

use glifo::{GlyphMaintenance, GlyphRunBackend};
use vello_common::color::{AlphaColor, Srgb};
use vello_common::draw::{BlurredRoundedRectDraw, Clip, FillDraw, MaskRef, StrokeDraw};
use vello_common::filter_effects::Filter;
use vello_common::kurbo::Affine;
use vello_common::mask::Mask;
use vello_common::paint::{BrushRef, Image, ImageSource, PaintRef, TextureRegion};
use vello_common::peniko::{BlendMode, FontData};
use vello_common::pixmap::Pixmap;
use vello_common::reset::ResetOptions;
use vello_cpu::{
    Level, RasterizerSettings, RenderContext, RenderMode, RenderSettings, Resources,
    TargetInit as CpuTargetInit,
};
use vello_gpu::{
    AtlasConfig, ClearSettings, RectU16, RenderSettings as GpuRenderSettings,
    Resources as GpuResources, Scene, TargetInit as GpuTargetInit, TextureId,
};
#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
use web_sys::WebGl2RenderingContext;

pub use vello_common::draw::Layer;

pub trait Renderer: Sized {
    type GlyphRunBackend<'a>: GlyphRunBackend<'a>
    where
        Self: 'a;

    fn new(
        width: u16,
        height: u16,
        num_threads: u16,
        level: Level,
        render_mode: RenderMode,
    ) -> Self {
        Self::new_with(width, height, num_threads, level, render_mode, true)
    }
    fn new_with(
        width: u16,
        height: u16,
        num_threads: u16,
        level: Level,
        render_mode: RenderMode,
        use_depth_buffer: bool,
    ) -> Self;
    fn fill(&mut self, draw: FillDraw<'_>);
    fn stroke(&mut self, draw: StrokeDraw<'_>);
    fn fill_blurred_rounded_rect(&mut self, draw: BlurredRoundedRectDraw<'_>);
    fn glyph_run<'a>(
        &'a mut self,
        font: &FontData,
        paint: impl Into<PaintRef<'a>>,
        transform: Affine,
    ) -> glifo::GlyphRunBuilder<'a, Self::GlyphRunBackend<'a>>;
    fn glyph_run_with_mask<'a>(
        &'a mut self,
        _font: &FontData,
        _paint: impl Into<PaintRef<'a>>,
        _transform: Affine,
        _mask: MaskRef<'_>,
    ) -> glifo::GlyphRunBuilder<'a, Self::GlyphRunBackend<'a>> {
        unimplemented!("Vello GPU doesn't support masks")
    }
    fn push_layer(&mut self, layer: Layer<'_>, transform: Affine);
    fn push_clip_layer<'a>(&mut self, clip: impl Into<Clip<'a>>, transform: Affine) {
        self.push_layer(Layer::default().with_clip(clip), transform);
    }
    fn push_blend_layer(&mut self, blend_mode: BlendMode) {
        self.push_layer(
            Layer::default().with_blend_mode(blend_mode),
            Affine::IDENTITY,
        );
    }
    fn push_opacity_layer(&mut self, opacity: f32) {
        self.push_layer(Layer::default().with_opacity(opacity), Affine::IDENTITY);
    }
    fn push_mask_layer(&mut self, mask: &Mask) {
        self.push_layer(Layer::default().with_mask(mask), Affine::IDENTITY);
    }
    fn push_filter_layer(&mut self, filter: Filter, transform: Affine) {
        self.push_layer(Layer::default().with_filter(filter), transform);
    }
    fn push_clip<'a>(&mut self, clip: impl Into<Clip<'a>>, transform: Affine);
    fn pop_layer(&mut self);
    fn pop_clip(&mut self);
    fn flush(&mut self);
    fn reset(&mut self);
    fn reset_and_shrink(&mut self);
    /// Recreate the GPU renderers with `config` for the glyph atlas and default settings otherwise.
    /// Call it before drawing. The CPU renderer keeps its default glyph atlas.
    fn set_glyph_atlas_config(&mut self, config: AtlasConfig);
    /// Recreate the renderer's resources (and the GPU renderers, with default settings otherwise)
    /// with `glyph_maintenance`. Call it before drawing.
    fn set_glyph_maintenance(&mut self, glyph_maintenance: GlyphMaintenance);
    fn maintain_glyphs(&mut self);
    fn set_target_init(&mut self, target_init: GpuTargetInit<'static>);
    fn set_offset(&mut self, offset: (i32, i32));
    fn render(&mut self);
    /// Render an empty scene with this renderer's resources, as another scene of a frame would be,
    /// and leave this renderer's scene as it is.
    fn render_empty_scene(&mut self);
    fn snapshot(&mut self) -> Pixmap;
    fn register_external_texture(&mut self, pixmap: Arc<Pixmap>) -> TextureId;
    fn get_image_source(&mut self, pixmap: Arc<Pixmap>) -> ImageSource;
}

pub struct CpuRenderer {
    ctx: RenderContext,
    resources: Resources,
    external_textures: HashMap<TextureId, Arc<Pixmap>>,
    next_external_texture_id: u64,
    render_mode: RenderMode,
    target: Pixmap,
    target_init: GpuTargetInit<'static>,
    offset: (i32, i32),
    /// The resolved external texture of the current glyph run, which its builder borrows.
    glyph_run_image: Option<Image>,
}

fn with_resolved_image<'a>(mut paint: PaintRef<'a>, resolved: &'a Option<Image>) -> PaintRef<'a> {
    if let (Some(resolved), BrushRef::Image(image)) = (resolved, &mut paint.brush) {
        image.image = resolved;
    }
    paint
}

impl CpuRenderer {
    fn resolve_external_texture(&self, paint: PaintRef<'_>) -> Option<Image> {
        let BrushRef::Image(image) = paint.brush else {
            return None;
        };
        let ImageSource::ExternalTexture {
            id, source_region, ..
        } = &image.image.image
        else {
            return None;
        };
        let pixmap = self
            .external_textures
            .get(id)
            .unwrap_or_else(|| panic!("External texture {id:?} not found in test registry"));
        let source_region = match *source_region {
            TextureRegion::Full => RectU16::new(0, 0, pixmap.width(), pixmap.height()),
            TextureRegion::Rect(rect) => rect,
        };

        let mut resolved = image.image.clone();
        if source_region == RectU16::new(0, 0, pixmap.width(), pixmap.height()) {
            resolved.image = ImageSource::Pixmap(Arc::clone(pixmap));
        } else {
            let mut cropped = Pixmap::new(source_region.width(), source_region.height());
            let width = usize::from(source_region.width());
            for (row, y) in cropped
                .data_mut()
                .chunks_exact_mut(width)
                .zip(source_region.y0..source_region.y1)
            {
                let start =
                    usize::from(y) * usize::from(pixmap.width()) + usize::from(source_region.x0);
                row.copy_from_slice(&pixmap.data()[start..start + width]);
            }
            cropped.set_may_have_transparency(pixmap.may_have_transparency());
            resolved.image = ImageSource::Pixmap(Arc::new(cropped));
        }
        Some(resolved)
    }
}

impl Renderer for CpuRenderer {
    type GlyphRunBackend<'a> = vello_cpu::CpuGlyphRunBackend<'a>;

    fn new_with(
        width: u16,
        height: u16,
        num_threads: u16,
        level: Level,
        render_mode: RenderMode,
        use_depth_buffer: bool,
    ) -> Self {
        assert!(
            use_depth_buffer,
            "Vello CPU does not support disabling the depth buffer"
        );
        let settings = RenderSettings { level, num_threads };
        Self {
            ctx: RenderContext::new_with(width, height, settings),
            resources: Resources::new(),
            external_textures: HashMap::new(),
            next_external_texture_id: 1,
            render_mode,
            target: Pixmap::new(width, height),
            target_init: GpuTargetInit::Clear(ClearSettings::default()),
            offset: (0, 0),
            glyph_run_image: None,
        }
    }

    fn fill(&mut self, draw: FillDraw<'_>) {
        let resolved = self.resolve_external_texture(draw.paint);
        self.ctx.fill(FillDraw {
            paint: with_resolved_image(draw.paint, &resolved),
            ..draw
        });
    }

    fn stroke(&mut self, draw: StrokeDraw<'_>) {
        let resolved = self.resolve_external_texture(draw.paint);
        self.ctx.stroke(StrokeDraw {
            paint: with_resolved_image(draw.paint, &resolved),
            ..draw
        });
    }

    fn fill_blurred_rounded_rect(&mut self, draw: BlurredRoundedRectDraw<'_>) {
        self.ctx.fill_blurred_rounded_rect(draw);
    }

    fn glyph_run<'a>(
        &'a mut self,
        font: &FontData,
        paint: impl Into<PaintRef<'a>>,
        transform: Affine,
    ) -> glifo::GlyphRunBuilder<'a, Self::GlyphRunBackend<'a>> {
        let paint = paint.into();
        self.glyph_run_image = self.resolve_external_texture(paint);
        let paint = with_resolved_image(paint, &self.glyph_run_image);
        self.ctx
            .glyph_run(&mut self.resources, font, paint, transform, None)
    }

    fn glyph_run_with_mask<'a>(
        &'a mut self,
        font: &FontData,
        paint: impl Into<PaintRef<'a>>,
        transform: Affine,
        mask: MaskRef<'_>,
    ) -> glifo::GlyphRunBuilder<'a, Self::GlyphRunBackend<'a>> {
        let paint = paint.into();
        self.glyph_run_image = self.resolve_external_texture(paint);
        let paint = with_resolved_image(paint, &self.glyph_run_image);
        self.ctx
            .glyph_run(&mut self.resources, font, paint, transform, Some(mask))
    }

    fn push_layer(&mut self, layer: Layer<'_>, transform: Affine) {
        self.ctx.push_layer(layer, transform);
    }

    fn push_clip<'a>(&mut self, clip: impl Into<Clip<'a>>, transform: Affine) {
        self.ctx.push_clip(clip, transform);
    }

    fn pop_layer(&mut self) {
        self.ctx.pop_layer();
    }

    fn pop_clip(&mut self) {
        self.ctx.pop_clip();
    }

    fn reset(&mut self) {
        self.ctx.reset();
    }
    fn flush(&mut self) {
        self.ctx.flush();
    }

    fn reset_and_shrink(&mut self) {
        self.ctx.reset_with(ResetOptions {
            shrink: true,
            ..Default::default()
        });
    }

    fn set_glyph_atlas_config(&mut self, _: AtlasConfig) {}

    fn set_glyph_maintenance(&mut self, glyph_maintenance: GlyphMaintenance) {
        self.resources = Resources::new().with_glyph_maintenance(glyph_maintenance);
    }

    fn maintain_glyphs(&mut self) {
        self.resources.maintain_glyphs();
    }

    fn set_target_init(&mut self, target_init: GpuTargetInit<'static>) {
        self.target_init = target_init;
    }

    fn set_offset(&mut self, offset: (i32, i32)) {
        self.offset = offset;
    }

    fn render(&mut self) {
        let target_init = match self.target_init {
            GpuTargetInit::SrcOver => CpuTargetInit::SrcOver,
            GpuTargetInit::Clear(ClearSettings::Viewport { color }) => CpuTargetInit::Clear(color),
            GpuTargetInit::Clear(ClearSettings::Rects { color, rects }) => {
                apply_rect_clear(&mut self.target, color, rects);

                CpuTargetInit::SrcOver
            }
        };

        self.ctx.render_with(
            &mut self.target,
            &mut self.resources,
            RasterizerSettings {
                render_mode: self.render_mode,
                target_init,
                offset: self.offset,
                ..Default::default()
            },
        );
    }

    fn render_empty_scene(&mut self) {
        let settings = RenderSettings {
            level: self.ctx.render_settings().level,
            num_threads: 0,
        };
        let mut empty = RenderContext::new_with(self.ctx.width(), self.ctx.height(), settings);
        empty.flush();
        empty.render(&mut self.target, &mut self.resources);
    }

    fn snapshot(&mut self) -> Pixmap {
        self.target.clone()
    }

    fn register_external_texture(&mut self, pixmap: Arc<Pixmap>) -> TextureId {
        let texture_id = TextureId(self.next_external_texture_id);
        self.next_external_texture_id += 1;
        self.external_textures.insert(texture_id, pixmap);
        texture_id
    }

    fn get_image_source(&mut self, pixmap: Arc<Pixmap>) -> ImageSource {
        ImageSource::Pixmap(pixmap)
    }
}

#[cfg(not(all(target_arch = "wasm32", feature = "webgl")))]
static WGPU_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(not(all(target_arch = "wasm32", feature = "webgl")))]
fn create_wgpu_device_queue() -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::default(),
        force_fallback_adapter: false,
        compatible_surface: None,
        ..Default::default()
    }))
    .expect("Failed to find an appropriate adapter");
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("Device"),
        // Exercises Vello's `texture_external` binding path on backends that support it.
        required_features: adapter.features() & wgpu::Features::EXTERNAL_TEXTURE,
        ..Default::default()
    }))
    .expect("Failed to create device")
}

#[cfg(not(target_arch = "wasm32"))]
static WGPU_DEVICE_QUEUE: std::sync::LazyLock<(wgpu::Device, wgpu::Queue)> =
    std::sync::LazyLock::new(create_wgpu_device_queue);

/// The device and queue shared by all GPU tests.
#[cfg(not(target_arch = "wasm32"))]
pub fn shared_wgpu_device_queue() -> (wgpu::Device, wgpu::Queue) {
    let (device, queue) = &*WGPU_DEVICE_QUEUE;
    (device.clone(), queue.clone())
}

/// Locks the mutex that makes GPU tests use the GPU one at a time.
///
/// Tests that drive wgpu directly instead of through [`GpuRenderer`] must hold the returned guard
/// for as long as they use the GPU, including when they create their own device.
#[cfg(not(all(target_arch = "wasm32", feature = "webgl")))]
pub fn lock_wgpu_tests() -> std::sync::MutexGuard<'static, ()> {
    // The mutex guards no data, so a panic in another test must not poison every later GPU test.
    WGPU_TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(not(all(target_arch = "wasm32", feature = "webgl")))]
pub struct GpuRenderer {
    scene: Scene,
    resources: GpuResources,
    device: wgpu::Device,
    queue: wgpu::Queue,
    texture: wgpu::Texture,
    texture_view: wgpu::TextureView,
    depth_texture_view: Option<wgpu::TextureView>,
    renderer: vello_gpu::Renderer,
    external_textures: HashMap<TextureId, wgpu::TextureView>,
    wgpu_external_textures: HashMap<TextureId, (wgpu::ExternalTexture, u32, u32)>,
    next_external_texture_id: u64,
    target_init: GpuTargetInit<'static>,
    offset: (i32, i32),
    gpu_test_guard: Option<std::sync::MutexGuard<'static, ()>>,
}

#[cfg(not(all(target_arch = "wasm32", feature = "webgl")))]
impl GpuRenderer {
    /// Replace the renderer and its resources with ones created with `settings`.
    fn recreate_renderer(&mut self, settings: GpuRenderSettings) {
        self.lock_gpu_test();
        let config = vello_gpu::RenderTargetConfig {
            format: self.texture.format(),
            width: self.scene.width(),
            height: self.scene.height(),
        };
        (self.renderer, self.resources) =
            vello_gpu::Renderer::new_with(&self.device, &self.queue, &config, settings);
    }

    fn new_with_settings(
        width: u16,
        height: u16,
        settings: GpuRenderSettings,
        use_depth_buffer: bool,
    ) -> Self {
        let scene = Scene::new_with(width, height, settings.level());
        #[cfg(not(target_arch = "wasm32"))]
        let (device, queue) = &*WGPU_DEVICE_QUEUE;
        #[cfg(not(target_arch = "wasm32"))]
        let device = device.clone();
        #[cfg(not(target_arch = "wasm32"))]
        let queue = queue.clone();
        #[cfg(target_arch = "wasm32")]
        let (device, queue) = create_wgpu_device_queue();

        // Create a render target texture
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Render Target"),
            size: wgpu::Extent3d {
                width: width.into(),
                height: height.into(),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        #[cfg(not(all(target_arch = "wasm32", feature = "webgl")))]
        let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Create renderer and render the scene to the texture
        let (renderer, resources) = vello_gpu::Renderer::new_with(
            &device,
            &queue,
            &vello_gpu::RenderTargetConfig {
                format: texture.format(),
                width,
                height,
            },
            settings,
        );
        let render_size = vello_gpu::RenderSize { width, height };
        let depth_texture_view =
            use_depth_buffer.then(|| renderer.create_depth_texture_view(&render_size));

        Self {
            scene,
            resources,
            device,
            queue,
            texture,
            texture_view,
            depth_texture_view,
            renderer,
            external_textures: HashMap::new(),
            wgpu_external_textures: HashMap::new(),
            next_external_texture_id: 1,
            target_init: GpuTargetInit::Clear(ClearSettings::default()),
            offset: (0, 0),
            gpu_test_guard: None,
        }
    }

    /// The renderer's device, for creating wgpu resources such as external textures.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Binds `external_texture` (of size `width` × `height`) to a new texture ID for subsequent
    /// renders.
    ///
    /// The device must have [`wgpu::Features::EXTERNAL_TEXTURE`] enabled.
    pub fn register_wgpu_external_texture(
        &mut self,
        external_texture: wgpu::ExternalTexture,
        width: u32,
        height: u32,
    ) -> TextureId {
        let texture_id = TextureId(self.next_external_texture_id);
        self.next_external_texture_id += 1;
        self.wgpu_external_textures
            .insert(texture_id, (external_texture, width, height));
        texture_id
    }

    fn lock_gpu_test(&mut self) {
        if self.gpu_test_guard.is_none() {
            self.gpu_test_guard = Some(lock_wgpu_tests());
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", feature = "webgl")))]
impl Renderer for GpuRenderer {
    type GlyphRunBackend<'a> = vello_gpu::GpuGlyphRunBackend<'a>;

    fn new_with(
        width: u16,
        height: u16,
        num_threads: u16,
        _level: Level,
        _: RenderMode,
        use_depth_buffer: bool,
    ) -> Self {
        if num_threads != 0 {
            panic!("GPU renderer doesn't support multi-threading");
        }
        // Most of the tests are 100x100 by default, and we want to make sure that some visual
        // tests have the chance to cover more complex parts of the Vello GPU scheduler
        // (for example situations where we need to spill to a new page, etc.). Therefore,
        // we make the minimum size smaller than the default.
        let settings =
            GpuRenderSettings::default().with_memory_settings(vello_gpu::MemorySettings {
                layers_config: vello_gpu::LayersConfig {
                    min_texture_size: vello_gpu::SizeU16::new(100),
                    ..vello_gpu::LayersConfig::default()
                },
                ..vello_gpu::MemorySettings::default()
            });
        Self::new_with_settings(width, height, settings, use_depth_buffer)
    }

    fn fill(&mut self, draw: FillDraw<'_>) {
        self.scene.fill(draw);
    }

    fn stroke(&mut self, draw: StrokeDraw<'_>) {
        self.scene.stroke(draw);
    }

    fn fill_blurred_rounded_rect(&mut self, draw: BlurredRoundedRectDraw<'_>) {
        self.scene.fill_blurred_rounded_rect(draw);
    }

    fn glyph_run<'a>(
        &'a mut self,
        font: &FontData,
        paint: impl Into<PaintRef<'a>>,
        transform: Affine,
    ) -> glifo::GlyphRunBuilder<'a, Self::GlyphRunBackend<'a>> {
        self.scene
            .glyph_run(&mut self.resources, font, paint, transform)
    }

    fn push_layer(&mut self, layer: Layer<'_>, transform: Affine) {
        self.scene.push_layer(layer, transform);
    }

    fn push_clip<'a>(&mut self, clip: impl Into<Clip<'a>>, transform: Affine) {
        self.scene.push_clip(clip, transform);
    }

    fn pop_layer(&mut self) {
        self.scene.pop_layer();
    }

    fn pop_clip(&mut self) {
        self.scene.pop_clip();
    }

    fn reset(&mut self) {
        self.scene.reset();
    }
    fn flush(&mut self) {}

    fn reset_and_shrink(&mut self) {
        self.lock_gpu_test();
        self.scene.reset_with(ResetOptions {
            shrink: true,
            ..Default::default()
        });
        self.renderer.reset_and_shrink(&mut self.resources);
    }

    fn set_glyph_atlas_config(&mut self, glyph_atlas_config: AtlasConfig) {
        self.recreate_renderer(GpuRenderSettings::default().with_memory_settings(
            vello_gpu::MemorySettings {
                glyph_atlas_config,
                ..vello_gpu::MemorySettings::default()
            },
        ));
    }

    fn set_glyph_maintenance(&mut self, glyph_maintenance: GlyphMaintenance) {
        self.recreate_renderer(
            GpuRenderSettings::default().with_glyph_maintenance(glyph_maintenance),
        );
    }

    fn maintain_glyphs(&mut self) {
        self.resources.maintain_glyphs();
    }

    fn set_target_init(&mut self, target_init: GpuTargetInit<'static>) {
        self.target_init = target_init;
    }

    fn set_offset(&mut self, offset: (i32, i32)) {
        self.offset = offset;
    }

    fn render(&mut self) {
        // On some platforms using `cargo test` triggers segmentation faults in wgpu when the GPU
        // tests are run in parallel (likely related to the number of device resources being
        // requested simultaneously). This is "fixed" by putting a mutex around GPU rendering and
        // readback. CI uses `cargo test`, so this intentionally trades some throughput for
        // stability by serializing the GPU portion of otherwise parallel tests.
        self.lock_gpu_test();

        let mut texture_bindings = vello_gpu::TextureBindings::new();
        for (texture_id, texture) in &self.external_textures {
            texture_bindings.insert(*texture_id, texture.clone());
        }
        for (texture_id, (texture, width, height)) in &self.wgpu_external_textures {
            texture_bindings.insert_wgpu_external_texture(
                *texture_id,
                texture.clone(),
                *width,
                *height,
            );
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Vello Render"),
            });
        let mut options = vello_gpu::RenderOptions::default();
        options.target_init = self.target_init;
        options.offset = self.offset;
        self.renderer
            .render(
                &self.scene,
                &mut self.resources,
                &mut encoder,
                vello_gpu::RenderTarget {
                    view: &self.texture_view,
                    depth_view: self.depth_texture_view.as_ref(),
                },
                &texture_bindings,
                options,
            )
            .unwrap();

        self.queue.submit([encoder.finish()]);
    }

    fn render_empty_scene(&mut self) {
        self.lock_gpu_test();

        let empty = Scene::new(self.scene.width(), self.scene.height());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        self.renderer
            .render(
                &empty,
                &mut self.resources,
                &mut encoder,
                vello_gpu::RenderTarget {
                    view: &self.texture_view,
                    depth_view: self.depth_texture_view.as_ref(),
                },
                &vello_gpu::TextureBindings::new(),
                vello_gpu::RenderOptions::default(),
            )
            .unwrap();
        self.queue.submit([encoder.finish()]);
    }

    // This method creates device resources every time it is called. This does not matter much for
    // testing, but should not be used as a basis for implementing something real. This would be a
    // very bad example for that.
    fn snapshot(&mut self) -> Pixmap {
        self.lock_gpu_test();

        let width = self.scene.width();
        let height = self.scene.height();

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Vello Readback"),
            });

        // Create a buffer to copy the texture data
        let bytes_per_row = (u32::from(width) * 4).next_multiple_of(256);
        let texture_copy_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Output Buffer"),
            size: u64::from(bytes_per_row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &texture_copy_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: width.into(),
                height: height.into(),
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit([encoder.finish()]);

        // Map the buffer for reading
        texture_copy_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                if result.is_err() {
                    panic!("Failed to map texture for reading");
                }
            });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();

        // Read back the pixel data
        let mut pixmap = Pixmap::new(width, height);
        for (row, buf) in texture_copy_buffer
            .slice(..)
            .get_mapped_range()
            .unwrap()
            .chunks_exact(bytes_per_row as usize)
            .zip(
                pixmap
                    .data_as_u8_slice_mut()
                    .chunks_exact_mut(width as usize * 4),
            )
        {
            buf.copy_from_slice(&row[0..width as usize * 4]);
        }
        texture_copy_buffer.unmap();
        drop(texture_copy_buffer);
        self.gpu_test_guard = None;
        pixmap
    }

    fn register_external_texture(&mut self, pixmap: Arc<Pixmap>) -> TextureId {
        let texture_id = TextureId(self.next_external_texture_id);
        self.next_external_texture_id += 1;

        let width = u32::from(pixmap.width());
        let height = u32::from(pixmap.height());
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Test External Texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            pixmap.data_as_u8_slice(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.external_textures.insert(texture_id, view);
        texture_id
    }

    fn get_image_source(&mut self, pixmap: Arc<Pixmap>) -> ImageSource {
        let may_have_transparency = pixmap.may_have_transparency();
        let texture_id = self.register_external_texture(pixmap);
        ImageSource::external_texture(texture_id, TextureRegion::Full, may_have_transparency)
    }
}

#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
pub struct GpuRenderer {
    scene: Scene,
    resources: GpuResources,
    renderer: vello_gpu::WebGlRenderer,
    gl: WebGl2RenderingContext,
    external_textures: vello_gpu::WebGlTextureBindings,
    next_external_texture_id: u64,
    clear_color: AlphaColor<Srgb>,
    offset: (i32, i32),
    use_depth_buffer: bool,
    texture_target: Option<TestTextureTarget>,
}

/// A `width` × `height` texture that is rendered into and read back.
#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
#[derive(Debug)]
pub struct TestTextureTarget {
    target: vello_gpu::WebGlTextureTarget,
    framebuffer: web_sys::WebGlFramebuffer,
}

#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
impl TestTextureTarget {
    /// Create a target that renders with the optional `depth` buffer.
    pub fn new(
        renderer: &vello_gpu::WebGlRenderer,
        width: u16,
        height: u16,
        depth: Option<&web_sys::WebGlRenderbuffer>,
    ) -> Self {
        let gl = renderer.gl_context();
        let texture = gl.create_texture().unwrap();
        gl.bind_texture(WebGl2RenderingContext::TEXTURE_2D, Some(&texture));
        gl.tex_storage_2d(
            WebGl2RenderingContext::TEXTURE_2D,
            1,
            WebGl2RenderingContext::RGBA8,
            width.into(),
            height.into(),
        );
        gl.bind_texture(WebGl2RenderingContext::TEXTURE_2D, None);

        let framebuffer = gl.create_framebuffer().unwrap();
        gl.bind_framebuffer(WebGl2RenderingContext::FRAMEBUFFER, Some(&framebuffer));
        gl.framebuffer_texture_2d(
            WebGl2RenderingContext::FRAMEBUFFER,
            WebGl2RenderingContext::COLOR_ATTACHMENT0,
            WebGl2RenderingContext::TEXTURE_2D,
            Some(&texture),
            0,
        );
        gl.bind_framebuffer(WebGl2RenderingContext::FRAMEBUFFER, None);

        Self {
            target: renderer
                .create_texture_target(&texture, depth, width, height)
                .unwrap(),
            framebuffer,
        }
    }

    /// The render target.
    pub fn render_target(&self) -> vello_gpu::WebGlRenderTarget<'_> {
        vello_gpu::WebGlRenderTarget::Texture(&self.target)
    }

    /// Read back the bottom-up pixels of the rendered area.
    pub fn read_pixels(&self, gl: &WebGl2RenderingContext) -> Vec<u8> {
        read_webgl_pixels(
            gl,
            Some(&self.framebuffer),
            self.target.width(),
            self.target.height(),
        )
    }
}

/// Create a `width` × `height` `DEPTH_COMPONENT24` renderbuffer for a [`TestTextureTarget`].
#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
pub fn create_webgl_depth_buffer(
    gl: &WebGl2RenderingContext,
    width: u16,
    height: u16,
) -> web_sys::WebGlRenderbuffer {
    let depth = gl.create_renderbuffer().unwrap();
    gl.bind_renderbuffer(WebGl2RenderingContext::RENDERBUFFER, Some(&depth));
    gl.renderbuffer_storage(
        WebGl2RenderingContext::RENDERBUFFER,
        WebGl2RenderingContext::DEPTH_COMPONENT24,
        width.into(),
        height.into(),
    );
    gl.bind_renderbuffer(WebGl2RenderingContext::RENDERBUFFER, None);
    depth
}

/// Read back the bottom-up pixels of `framebuffer`, or of the drawing buffer if `None`.
#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
pub fn read_webgl_pixels(
    gl: &WebGl2RenderingContext,
    framebuffer: Option<&web_sys::WebGlFramebuffer>,
    width: u16,
    height: u16,
) -> Vec<u8> {
    let mut pixels = vec![0_u8; usize::from(width) * usize::from(height) * 4];
    gl.bind_framebuffer(WebGl2RenderingContext::FRAMEBUFFER, framebuffer);
    gl.read_pixels_with_opt_u8_array(
        0,
        0,
        width.into(),
        height.into(),
        WebGl2RenderingContext::RGBA,
        WebGl2RenderingContext::UNSIGNED_BYTE,
        Some(&mut pixels),
    )
    .unwrap();
    gl.bind_framebuffer(WebGl2RenderingContext::FRAMEBUFFER, None);
    pixels
}

#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
impl GpuRenderer {
    /// Replace the renderer and its resources with ones created with `settings`.
    fn recreate_renderer(&mut self, settings: GpuRenderSettings) {
        use wasm_bindgen::JsCast;

        let canvas = self.gl.canvas().unwrap().dyn_into().unwrap();
        (self.renderer, self.resources) =
            vello_gpu::WebGlRenderer::new_with(&canvas, settings, self.use_depth_buffer).unwrap();
    }

    /// Render into a texture instead of the drawing buffer.
    pub fn use_texture_target(&mut self) {
        let (width, height) = (self.scene.width(), self.scene.height());
        let depth = self
            .use_depth_buffer
            .then(|| create_webgl_depth_buffer(&self.gl, width, height));
        self.texture_target = Some(TestTextureTarget::new(
            &self.renderer,
            width,
            height,
            depth.as_ref(),
        ));
    }
}

#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
impl Renderer for GpuRenderer {
    type GlyphRunBackend<'a> = vello_gpu::GpuGlyphRunBackend<'a>;

    fn new_with(
        width: u16,
        height: u16,
        num_threads: u16,
        _level: Level,
        _: RenderMode,
        use_depth_buffer: bool,
    ) -> Self {
        use wasm_bindgen::JsCast;
        use web_sys::HtmlCanvasElement;

        if num_threads != 0 {
            panic!("GPU renderer doesn't support multi-threading");
        }

        // See the comment above for why we change the `min_texture_size`.
        let settings =
            GpuRenderSettings::default().with_memory_settings(vello_gpu::MemorySettings {
                layers_config: vello_gpu::LayersConfig {
                    min_texture_size: vello_gpu::SizeU16::new(100),
                    ..vello_gpu::LayersConfig::default()
                },
                ..vello_gpu::MemorySettings::default()
            });
        let scene = Scene::new_with(width, height, settings.level());
        // Create an offscreen HTMLCanvasElement, render the test image to it, and finally read off
        // the pixmap for diff checking.
        let document = web_sys::window().unwrap().document().unwrap();
        let canvas = document
            .create_element("canvas")
            .unwrap()
            .dyn_into::<HtmlCanvasElement>()
            .unwrap();
        canvas.set_width(width.into());
        canvas.set_height(height.into());
        let (renderer, resources) =
            vello_gpu::WebGlRenderer::new_with(&canvas, settings, use_depth_buffer).unwrap();
        let gl = canvas
            .get_context("webgl2")
            .unwrap()
            .unwrap()
            .dyn_into::<WebGl2RenderingContext>()
            .unwrap();
        Self {
            scene,
            resources,
            renderer,
            gl,
            external_textures: vello_gpu::WebGlTextureBindings::new(),
            next_external_texture_id: 1,
            clear_color: AlphaColor::TRANSPARENT,
            offset: (0, 0),
            use_depth_buffer,
            texture_target: None,
        }
    }

    fn fill(&mut self, draw: FillDraw<'_>) {
        self.scene.fill(draw);
    }

    fn stroke(&mut self, draw: StrokeDraw<'_>) {
        self.scene.stroke(draw);
    }

    fn fill_blurred_rounded_rect(&mut self, draw: BlurredRoundedRectDraw<'_>) {
        self.scene.fill_blurred_rounded_rect(draw);
    }

    fn glyph_run<'a>(
        &'a mut self,
        font: &FontData,
        paint: impl Into<PaintRef<'a>>,
        transform: Affine,
    ) -> glifo::GlyphRunBuilder<'a, Self::GlyphRunBackend<'a>> {
        self.scene
            .glyph_run(&mut self.resources, font, paint, transform)
    }

    fn push_layer(&mut self, layer: Layer<'_>, transform: Affine) {
        self.scene.push_layer(layer, transform);
    }

    fn push_clip<'a>(&mut self, clip: impl Into<Clip<'a>>, transform: Affine) {
        self.scene.push_clip(clip, transform);
    }

    fn pop_layer(&mut self) {
        self.scene.pop_layer();
    }

    fn pop_clip(&mut self) {
        self.scene.pop_clip();
    }

    fn reset(&mut self) {
        self.scene.reset();
    }
    fn flush(&mut self) {}

    fn reset_and_shrink(&mut self) {
        self.scene.reset_with(ResetOptions {
            shrink: true,
            ..Default::default()
        });
        self.renderer.reset_and_shrink(&mut self.resources).unwrap();
    }

    fn set_glyph_atlas_config(&mut self, glyph_atlas_config: AtlasConfig) {
        self.recreate_renderer(GpuRenderSettings::default().with_memory_settings(
            vello_gpu::MemorySettings {
                glyph_atlas_config,
                ..vello_gpu::MemorySettings::default()
            },
        ));
    }

    fn set_glyph_maintenance(&mut self, glyph_maintenance: GlyphMaintenance) {
        self.recreate_renderer(
            GpuRenderSettings::default().with_glyph_maintenance(glyph_maintenance),
        );
    }

    fn maintain_glyphs(&mut self) {
        self.resources.maintain_glyphs();
    }

    fn set_target_init(&mut self, target_init: GpuTargetInit<'static>) {
        self.clear_color = match target_init {
            GpuTargetInit::Clear(ClearSettings::Viewport { color }) => color,
            GpuTargetInit::SrcOver | GpuTargetInit::Clear(ClearSettings::Rects { .. }) => {
                panic!("WebGL only supports clearing the complete viewport")
            }
        };
    }

    fn set_offset(&mut self, offset: (i32, i32)) {
        self.offset = offset;
    }

    fn render(&mut self) {
        let target = match &self.texture_target {
            Some(texture_target) => texture_target.render_target(),
            None => vello_gpu::WebGlRenderTarget::DrawingBuffer,
        };
        let mut options = vello_gpu::WebGlRenderOptions::default();
        options.clear_color = self.clear_color;
        options.offset = self.offset;
        self.renderer
            .render(
                &self.scene,
                &mut self.resources,
                target,
                &self.external_textures,
                options,
            )
            .unwrap();
    }

    fn render_empty_scene(&mut self) {
        let target = match &self.texture_target {
            Some(texture_target) => texture_target.render_target(),
            None => vello_gpu::WebGlRenderTarget::DrawingBuffer,
        };
        let empty = Scene::new(self.scene.width(), self.scene.height());
        self.renderer
            .render(
                &empty,
                &mut self.resources,
                target,
                &vello_gpu::WebGlTextureBindings::new(),
                vello_gpu::WebGlRenderOptions::default(),
            )
            .unwrap();
    }

    fn snapshot(&mut self) -> Pixmap {
        use vello_common::peniko::ImageAlphaType;
        use vello_common::pixmap::PixelMetadata;

        let width = self.scene.width();
        let height = self.scene.height();
        let mut pixels = match &self.texture_target {
            Some(texture_target) => texture_target.read_pixels(&self.gl),
            None => read_webgl_pixels(&self.gl, None, width, height),
        };

        // WebGL framebuffers are y-up, so we need to invert the rows.
        let row_bytes = usize::from(width) * 4;
        let height_usize = usize::from(height);
        for y in 0..height_usize / 2 {
            let (a, b) = pixels.split_at_mut((height_usize - 1 - y) * row_bytes);
            a[y * row_bytes..(y + 1) * row_bytes].swap_with_slice(&mut b[..row_bytes]);
        }

        Pixmap::from_parts(
            pixels,
            width,
            height,
            PixelMetadata::new(ImageAlphaType::AlphaPremultiplied, true),
        )
    }

    fn register_external_texture(&mut self, pixmap: Arc<Pixmap>) -> TextureId {
        let texture_id = TextureId(self.next_external_texture_id);
        self.next_external_texture_id += 1;

        let texture = self.gl.create_texture().unwrap();
        self.gl
            .bind_texture(WebGl2RenderingContext::TEXTURE_2D, Some(&texture));
        self.gl
            .tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_u8_array(
                WebGl2RenderingContext::TEXTURE_2D,
                0,
                WebGl2RenderingContext::RGBA8 as i32,
                pixmap.width().into(),
                pixmap.height().into(),
                0,
                WebGl2RenderingContext::RGBA,
                WebGl2RenderingContext::UNSIGNED_BYTE,
                Some(pixmap.data_as_u8_slice()),
            )
            .unwrap();
        // `texelFetch` requires a complete texture, which a texture without mipmaps only is once
        // its minification filter no longer samples mipmaps.
        for (param, value) in [
            (
                WebGl2RenderingContext::TEXTURE_MIN_FILTER,
                WebGl2RenderingContext::NEAREST,
            ),
            (
                WebGl2RenderingContext::TEXTURE_MAG_FILTER,
                WebGl2RenderingContext::NEAREST,
            ),
            (
                WebGl2RenderingContext::TEXTURE_WRAP_S,
                WebGl2RenderingContext::CLAMP_TO_EDGE,
            ),
            (
                WebGl2RenderingContext::TEXTURE_WRAP_T,
                WebGl2RenderingContext::CLAMP_TO_EDGE,
            ),
        ] {
            self.gl
                .tex_parameteri(WebGl2RenderingContext::TEXTURE_2D, param, value as i32);
        }
        self.gl
            .bind_texture(WebGl2RenderingContext::TEXTURE_2D, None);

        self.external_textures
            .insert(texture_id, texture, pixmap.width(), pixmap.height());
        texture_id
    }

    fn get_image_source(&mut self, pixmap: Arc<Pixmap>) -> ImageSource {
        let may_have_transparency = pixmap.may_have_transparency();
        let texture_id = self.register_external_texture(pixmap);
        ImageSource::external_texture(texture_id, TextureRegion::Full, may_have_transparency)
    }
}

// Vello CPU does not expose rectangle clears (because it would be pretty inefficient),
// so we simulate them here for the snapshot tests.
fn apply_rect_clear(pixmap: &mut Pixmap, color: AlphaColor<Srgb>, rects: &[RectU16]) {
    let color = color.premultiply().to_rgba8();
    let width = usize::from(pixmap.width());
    let bounds = RectU16::new(0, 0, pixmap.width(), pixmap.height());
    let data = pixmap.data_mut();

    for rect in rects
        .iter()
        .map(|rect| rect.intersect(bounds))
        .filter(|rect| !rect.is_empty())
    {
        for y in usize::from(rect.y0)..usize::from(rect.y1) {
            let start = y * width + usize::from(rect.x0);
            let end = y * width + usize::from(rect.x1);
            data[start..end].fill(color);
        }
    }

    if color.a != 255 {
        pixmap.set_may_have_transparency(true);
    }
}
