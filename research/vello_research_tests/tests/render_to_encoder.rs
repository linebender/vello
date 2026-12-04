// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests for [`Renderer::render_to_encoder`].

use std::num::NonZeroUsize;

use vello::kurbo::{Affine, Circle, Point, Rect};
use vello::peniko::color::palette;
use vello::peniko::{Color, Gradient};
use vello::util::block_on_wgpu;
use vello::wgpu::{self, CommandEncoder, Device, Texture};
use vello::{AaConfig, RenderParams, Renderer, RendererOptions, Scene};
use vello_research_tests::device_and_queue;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 64;

/// Scenes with the same structure, so their buffers have the same sizes and are drawn from the
/// same pool entries.
fn scene(center: Point, color: Color, gradient_end: Color) -> Scene {
    let mut scene = Scene::new();
    scene.fill(
        vello::peniko::Fill::NonZero,
        Affine::IDENTITY,
        color,
        None,
        &Circle::new(center, 12.0),
    );
    // A gradient, so the render also frees a texture (the gradient ramps).
    let gradient = Gradient::new_linear((0.0, 48.0), (64.0, 64.0))
        .with_stops([palette::css::WHITE, gradient_end].as_slice());
    scene.fill(
        vello::peniko::Fill::NonZero,
        Affine::IDENTITY,
        &gradient,
        None,
        &Rect::new(0.0, 48.0, 64.0, 64.0),
    );
    scene
}

fn renderer(device: &Device, use_cpu: bool) -> Renderer {
    Renderer::new(
        device,
        RendererOptions {
            use_cpu,
            num_init_threads: NonZeroUsize::new(1),
            antialiasing_support: std::iter::once(AaConfig::Area).collect(),
            pipeline_cache: None,
        },
    )
    .unwrap()
}

fn params() -> RenderParams {
    RenderParams {
        base_color: palette::css::BLACK,
        width: WIDTH,
        height: HEIGHT,
        antialiasing_method: AaConfig::Area,
    }
}

fn target(device: &Device) -> Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("target"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// Record a copy of `texture` into a new buffer, to be read with [`read`] after submission.
fn copy_out(device: &Device, encoder: &mut CommandEncoder, texture: &Texture) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: u64::from(WIDTH * 4 * HEIGHT),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                // A multiple of 256, so there is no row padding.
                bytes_per_row: Some(WIDTH * 4),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    buffer
}

fn read(device: &Device, buffer: &wgpu::Buffer) -> Vec<u8> {
    let slice = buffer.slice(..);
    let (sender, receiver) = futures_intrusive::channel::shared::oneshot_channel();
    slice.map_async(wgpu::MapMode::Read, move |v| sender.send(v).unwrap());
    block_on_wgpu(device, receiver.receive()).unwrap().unwrap();
    slice.get_mapped_range().unwrap().to_vec()
}

/// Render each scene with `render_to_texture`, submitting after each.
fn reference(scenes: &[Scene], use_cpu: bool) -> Vec<Vec<u8>> {
    let (device, queue) = device_and_queue();
    let mut renderer = renderer(device, use_cpu);
    scenes
        .iter()
        .map(|scene| {
            let texture = target(device);
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            renderer
                .render_to_texture(device, queue, scene, &view, &params())
                .unwrap();
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let buffer = copy_out(device, &mut encoder, &texture);
            queue.submit([encoder.finish()]);
            read(device, &buffer)
        })
        .collect()
}

/// Renders recorded into the caller's encoder, each submitted before the next render, match
/// `render_to_texture`. Each render reuses buffers that the previous one freed.
fn matches_render_to_texture(use_cpu: bool) {
    let scenes = [
        scene(
            Point::new(16.0, 16.0),
            palette::css::RED,
            palette::css::BLUE,
        ),
        scene(
            Point::new(48.0, 24.0),
            palette::css::LIME,
            palette::css::YELLOW,
        ),
        scene(
            Point::new(32.0, 32.0),
            palette::css::FUCHSIA,
            palette::css::AQUA,
        ),
    ];
    let expected = reference(&scenes, use_cpu);
    assert_ne!(expected[0], expected[1], "the scenes should differ");

    let (device, queue) = device_and_queue();
    let mut renderer = renderer(device, use_cpu);
    for frame in 0..2 {
        let buffers: Vec<_> = scenes
            .iter()
            .map(|scene| {
                let texture = target(device);
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                let mut encoder =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                renderer
                    .render_to_encoder(device, queue, &mut encoder, scene, &view, &params())
                    .unwrap();
                // The caller's own work in the same encoder sees the rendered texture.
                let buffer = copy_out(device, &mut encoder, &texture);
                queue.submit([encoder.finish()]);
                buffer
            })
            .collect();
        for (i, buffer) in buffers.iter().enumerate() {
            assert!(
                read(device, buffer) == expected[i],
                "frame {frame}: scene {i} doesn't match render_to_texture"
            );
        }
    }
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn render_to_encoder_matches_render_to_texture() {
    matches_render_to_texture(false);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn render_to_encoder_matches_render_to_texture_cpu() {
    matches_render_to_texture(true);
}
