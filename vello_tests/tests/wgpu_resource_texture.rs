// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests for scenes whose packed data spans several rows of the renderer's resource textures or
//! doesn't fit into them.

use smallvec::smallvec;
use vello_common::color::palette::css::{BLUE, WHITE};
use vello_common::color::{AlphaColor, DynamicColor};
use vello_common::draw::{FillDraw, Layer};
use vello_common::filter_effects::{EdgeMode, Filter, FilterPrimitive};
use vello_common::kurbo::{Affine, Rect};
use vello_common::peniko::{ColorStop, ColorStops, Gradient, LinearGradientPosition};
use vello_gpu::{
    RenderError, RenderOptions, RenderTarget, RenderTargetConfig, Renderer, ResourceTexture, Scene,
    TextureBindings,
};

use crate::renderer::lock_wgpu_tests;
use crate::util::filter_chain;

#[test]
fn renderer_recovers_after_gradient_overflow() {
    // Needs its own device with a small texture size limit, so it can't use the shared one.
    let _gpu_guard = lock_wgpu_tests();
    let instance = wgpu::Instance::default();
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("Failed to find an appropriate adapter");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: wgpu::Limits {
            max_texture_dimension_2d: 64,
            ..adapter.limits()
        },
        ..Default::default()
    }))
    .expect("Failed to create device");

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let config = RenderTargetConfig {
        format,
        width: 32,
        height: 32,
    };
    let (mut renderer, mut resources) = Renderer::new(&device, &queue, &config);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 32,
            height: 32,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let mut render = |scene: &Scene| {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let target = RenderTarget {
            view: &view,
            depth_view: None,
        };
        let result = renderer.render(
            scene,
            &mut resources,
            &mut encoder,
            target,
            &TextureBindings::new(),
            RenderOptions::default(),
        );
        queue.submit([encoder.finish()]);
        result
    };
    let rect = Rect::new(0.0, 0.0, 32.0, 32.0);

    let mut gradients = Scene::new(32, 32);
    for i in 0..32_u8 {
        let start = DynamicColor::from_alpha_color(AlphaColor::from_rgba8(i * 8, 0, 0, 255));
        let end = DynamicColor::from_alpha_color(WHITE);
        let gradient = Gradient {
            kind: LinearGradientPosition::new((0.0, 0.0), (32.0, 0.0)).into(),
            stops: ColorStops(smallvec![
                ColorStop {
                    offset: 0.0,
                    color: start,
                },
                ColorStop {
                    offset: 1.0,
                    color: end,
                },
            ]),
            ..Default::default()
        };
        gradients.fill(FillDraw::new(rect, &gradient));
    }
    assert!(matches!(
        render(&gradients),
        Err(RenderError::ResourceTextureTooLarge {
            texture: ResourceTexture::Gradients,
            ..
        })
    ));

    let mut solid = Scene::new(32, 32);
    solid.fill(FillDraw::new(rect, BLUE));
    render(&solid).expect("a scene without gradients should render after a gradient overflow");
}

/// Render `scene` on a device whose textures are at most `max_texture_dimension_2d` texels wide
/// (by default as wide as the adapter allows), and read the result back.
fn render_and_read_back(scene: &Scene, max_texture_dimension_2d: Option<u32>) -> Vec<u8> {
    let instance = wgpu::Instance::default();
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("Failed to find an appropriate adapter");
    let limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: wgpu::Limits {
            max_texture_dimension_2d:
                max_texture_dimension_2d.unwrap_or(limits.max_texture_dimension_2d),
            ..limits
        },
        ..Default::default()
    }))
    .expect("Failed to create device");

    let (width, height) = (u32::from(scene.width()), u32::from(scene.height()));
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let config = RenderTargetConfig {
        format,
        width: scene.width(),
        height: scene.height(),
    };
    let (mut renderer, mut resources) = Renderer::new(&device, &queue, &config);
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    renderer
        .render(
            scene,
            &mut resources,
            &mut encoder,
            RenderTarget {
                view: &view,
                depth_view: None,
            },
            &TextureBindings::new(),
            RenderOptions::default(),
        )
        .unwrap();

    let bytes_per_row = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(bytes_per_row * height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: None,
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();

    let mapped = buffer.slice(..).get_mapped_range().unwrap();
    mapped
        .chunks_exact(bytes_per_row as usize)
        .flat_map(|row| &row[..width as usize * 4])
        .copied()
        .collect()
}

/// Assert that `scene` renders the same with 64-texel-wide data textures, where its packed data
/// spans several rows, as with the adapter's limits, where it fits into one row (data textures are
/// at most 4096 texels wide).
fn assert_rows_render_alike(scene: &Scene) {
    // Each render needs its own device with its own texture size limit, so it can't use the shared
    // one. The lock is held only while rendering.
    let (single_row, several_rows) = {
        let _gpu_guard = lock_wgpu_tests();
        (
            render_and_read_back(scene, None),
            render_and_read_back(scene, Some(64)),
        )
    };
    assert!(
        single_row
            .as_chunks::<4>()
            .0
            .iter()
            .any(|pixel| pixel[3] != 0),
        "the scene draws nothing"
    );
    assert!(
        several_rows == single_row,
        "packed data spanning several rows renders differently"
    );
}

/// With 64-texel rows, the filter data of these 13 layers needs 65 texels: the last layer's blur
/// starts in the first row, and its y-axis offsets, which the vertical blur pass reads, are in the
/// second. Each layer blurs by a different amount, so reading another layer's parameters would
/// show.
#[test]
fn filter_data_spanning_two_rows() {
    let mut scene = Scene::new(64, 64);
    for i in 0..13_u8 {
        let x = f64::from(3 + i % 5 * 12);
        let y = f64::from(3 + i / 5 * 12);
        scene.push_layer(
            Layer::default().with_filter(filter_chain([
                FilterPrimitive::Offset { dx: 1.0, dy: 0.0 },
                FilterPrimitive::gaussian_blur(0.6 + f32::from(i) * 0.1, EdgeMode::None),
            ])),
            Affine::IDENTITY,
        );
        scene.fill(FillDraw::new(
            Rect::new(x, y, x + 6.0, y + 6.0),
            AlphaColor::from_rgba8(255 - i * 15, 40 + i * 10, i * 19, 255),
        ));
        scene.pop_layer();
    }

    assert_rows_render_alike(&scene);
}

/// With 64-texel rows, the filter data of these 12 color matrices needs 72 texels: the 11th matrix
/// spans texels 60 to 65, so its alpha row and offsets are in the second row. Each layer has its
/// own matrix, so reading another layer's parameters would show.
#[test]
fn color_matrices_spanning_two_rows() {
    let mut scene = Scene::new(64, 64);
    for i in 0..12_u8 {
        let x = f64::from(2 + i % 4 * 15);
        let y = f64::from(2 + i / 4 * 15);
        let matrix = core::array::from_fn(|j| (j as f32 + f32::from(i)) / 120.0);
        scene.push_layer(
            Layer::default().with_filter(Filter::from_primitive(FilterPrimitive::ColorMatrix {
                matrix,
            })),
            Affine::IDENTITY,
        );
        scene.fill(FillDraw::new(
            Rect::new(x, y, x + 10.0, y + 10.0),
            AlphaColor::from_rgba8(200, 90 + i * 10, 30 + i * 15, 200),
        ));
        scene.pop_layer();
    }

    assert_rows_render_alike(&scene);
}
