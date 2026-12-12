// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests for rendering after the texture bindings change.
//!
//! The renderer keeps the bind groups of external textures across renders. Each render must still
//! sample the textures that its bindings hold at the time.

use vello_common::draw::FillDraw;
use vello_common::kurbo::Rect;
use vello_common::paint::{Image, ImageSource, TextureRegion};
use vello_common::peniko::ImageSampler;
use vello_common::probe;
use vello_cpu::{Level, RenderMode};
use vello_gpu::{
    RenderOptions, RenderTarget, RenderTargetConfig, Resources, Scene, TextureBindings, TextureId,
    WgpuProbeStatus,
};

use crate::renderer::{GpuRenderer, Renderer};

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const ONE_PIXEL: wgpu::Extent3d = wgpu::Extent3d {
    width: 1,
    height: 1,
    depth_or_array_layers: 1,
};
const TEXTURE_ID: TextureId = TextureId(0);

#[test]
fn each_render_samples_the_current_texture_bindings() {
    let mut fixture = Fixture::new();
    let [red, green, blue] = [RED, GREEN, BLUE].map(|color| fixture.solid_texture(color));

    let mut bindings = TextureBindings::new();
    bindings.insert(TEXTURE_ID, red.clone());
    assert_eq!(fixture.render(&bindings), RED);
    assert_eq!(
        fixture.render(&bindings),
        RED,
        "rendering again with the same bindings"
    );

    bindings.insert(TEXTURE_ID, green.clone());
    assert_eq!(
        fixture.render(&bindings),
        GREEN,
        "a binding replaced under the same ID"
    );

    // A clone that has since changed, and its source, used in turns.
    let mut changed_clone = bindings.clone();
    changed_clone.insert(TEXTURE_ID, blue.clone());
    assert_eq!(fixture.render(&changed_clone), BLUE, "a changed clone");
    assert_eq!(fixture.render(&bindings), GREEN, "the clone's source");
    assert_eq!(
        fixture.render(&changed_clone),
        BLUE,
        "the changed clone again"
    );

    // Two clones of one map, each changed once.
    let mut first_sibling = bindings.clone();
    let mut second_sibling = bindings.clone();
    first_sibling.insert(TEXTURE_ID, red.clone());
    second_sibling.insert(TEXTURE_ID, blue.clone());
    assert_eq!(fixture.render(&first_sibling), RED, "the first sibling");
    assert_eq!(fixture.render(&second_sibling), BLUE, "the second sibling");

    // Two maps made apart, each with one insertion, under the same ID.
    let mut red_map = TextureBindings::new();
    red_map.insert(TEXTURE_ID, red.clone());
    let mut green_map = TextureBindings::new();
    green_map.insert(TEXTURE_ID, green.clone());
    assert_eq!(fixture.render(&red_map), RED, "a map made on its own");
    assert_eq!(
        fixture.render(&green_map),
        GREEN,
        "another map made on its own"
    );

    bindings.remove(TEXTURE_ID);
    bindings.insert(TEXTURE_ID, red);
    assert_eq!(
        fixture.render(&bindings),
        RED,
        "a binding removed and inserted again"
    );
}

#[test]
fn each_render_samples_the_current_wgpu_external_texture() {
    let mut fixture = Fixture::new();
    if !fixture
        .ctx
        .device()
        .features()
        .contains(wgpu::Features::EXTERNAL_TEXTURE)
    {
        return;
    }
    let red = fixture.solid_external_texture(RED);
    let green = fixture.solid_external_texture(GREEN);
    let mut bindings = TextureBindings::new();
    bindings.insert_wgpu_external_texture(TEXTURE_ID, red, 1, 1);
    assert_eq!(fixture.render(&bindings), RED);
    bindings.insert_wgpu_external_texture(TEXTURE_ID, green, 1, 1);
    assert_eq!(
        fixture.render(&bindings),
        GREEN,
        "an external texture replaced under the same ID"
    );
}

/// `Renderer::probe` binds its own image under `TextureId(0)`: a bind group kept for the caller's
/// texture under that ID must not stand in for it.
#[test]
fn a_probe_after_a_render_samples_its_own_image() {
    let mut fixture = Fixture::new();
    let red = fixture.solid_texture(RED);
    let mut bindings = TextureBindings::new();
    bindings.insert(TextureId(0), red);
    assert_eq!(fixture.render(&bindings), RED);
    let mut pending = fixture
        .renderer
        .probe(probe::ALL_PROBE_ELEMENTS, false)
        .unwrap_or_else(|error| panic!("Renderer::probe() failed to render: {error:?}"));
    loop {
        fixture
            .ctx
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        match pending.try_finish() {
            Ok(WgpuProbeStatus::Complete(result)) => {
                assert!(result.is_success(), "the probe drew the caller's texture");
                return;
            }
            Ok(WgpuProbeStatus::Pending(next)) => pending = next,
            Err(error) => panic!("Renderer::probe() readback failed: {error:?}"),
        }
    }
}

/// A renderer with a one-pixel target and a scene that fills it from [`TEXTURE_ID`].
struct Fixture {
    ctx: GpuRenderer,
    renderer: vello_gpu::Renderer,
    resources: Resources,
    scene: Scene,
    target: wgpu::Texture,
    target_view: wgpu::TextureView,
    readback: wgpu::Buffer,
}

impl Fixture {
    fn new() -> Self {
        let ctx = GpuRenderer::new(1, 1, 0, Level::baseline(), RenderMode::OptimizeSpeed);
        let device = ctx.device();
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: ONE_PIXEL,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let (renderer, resources) = vello_gpu::Renderer::new(
            device,
            ctx.queue(),
            &RenderTargetConfig {
                format: FORMAT,
                width: 1,
                height: 1,
            },
        );
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut scene = Scene::new(1, 1);
        let image = Image {
            image: ImageSource::external_texture(TEXTURE_ID, TextureRegion::Full, false),
            sampler: ImageSampler::default(),
        };
        scene.fill(FillDraw::new(Rect::new(0.0, 0.0, 1.0, 1.0), &image));
        Self {
            ctx,
            renderer,
            resources,
            scene,
            target,
            target_view,
            readback,
        }
    }

    /// Renders the scene with `bindings` and returns the target's pixel.
    fn render(&mut self, bindings: &TextureBindings) -> [u8; 4] {
        let device = self.ctx.device();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        self.renderer
            .render(
                &self.scene,
                &mut self.resources,
                &mut encoder,
                RenderTarget {
                    view: &self.target_view,
                    depth_view: None,
                },
                bindings,
                RenderOptions::default(),
            )
            .unwrap();
        encoder.copy_texture_to_buffer(
            self.target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                    rows_per_image: None,
                },
            },
            ONE_PIXEL,
        );
        self.ctx.queue().submit([encoder.finish()]);
        self.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| {
                result.expect("failed to map the readback buffer");
            });
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let pixel = self.readback.slice(..).get_mapped_range().unwrap()[..4]
            .try_into()
            .unwrap();
        self.readback.unmap();
        pixel
    }

    /// A 1x1 texture of `color` that image paints can sample.
    fn solid_texture(&self, color: [u8; 4]) -> wgpu::TextureView {
        let texture = self.ctx.device().create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: ONE_PIXEL,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.ctx.queue().write_texture(
            texture.as_image_copy(),
            &color,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: None,
            },
            ONE_PIXEL,
        );
        texture.create_view(&wgpu::TextureViewDescriptor::default())
    }

    /// A 1x1 RGBA [`wgpu::ExternalTexture`] of `color`.
    fn solid_external_texture(&self, color: [u8; 4]) -> wgpu::ExternalTexture {
        let view = self.solid_texture(color);
        #[rustfmt::skip]
        let identity_3x3 = [
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        ];
        #[rustfmt::skip]
        let identity_4x4 = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        self.ctx.device().create_external_texture(
            &wgpu::ExternalTextureDescriptor {
                label: None,
                width: 1,
                height: 1,
                format: wgpu::ExternalTextureFormat::Rgba,
                yuv_conversion_matrix: identity_4x4,
                gamut_conversion_matrix: identity_3x3,
                src_transfer_function: wgpu::ExternalTextureTransferFunction::default(),
                dst_transfer_function: wgpu::ExternalTextureTransferFunction::default(),
                sample_transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                load_transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            },
            &[&view],
        )
    }
}
