// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use super::{Pixmap, ProbeFeature, probe};
use vello_common::{
    TextureId,
    color::palette::css,
    paint::{ImageSource, TextureRegion},
    pixmap::PixelMetadata,
};
use vello_gpu::{
    ClearSettings, RenderOptions, RenderSize, RenderTarget, RenderTargetConfig, Renderer,
    Resources, Scene, TargetInit, TextureBindings,
};

pub(crate) fn render(elements: &[ProbeFeature]) -> Pixmap {
    let (width, height) = probe::canvas_size(elements);
    render_with(width, height, |scene, _, image| {
        probe::draw_scene(scene, image, elements);
    })
}

pub(crate) fn render_atlas_images() -> Pixmap {
    let (width, height) = super::ATLAS_IMAGES_CANVAS_SIZE;
    let font = super::bitmap_glyph_font();
    render_with(width, height, |scene, resources, _| {
        super::draw_pixmap_images(scene);
        for (transform, glyphs) in super::bitmap_glyph_runs() {
            super::fill_bitmap_glyphs(
                scene.glyph_run(resources, &font, css::BLACK, transform),
                glyphs,
            );
        }
    })
}

/// Render the scene that `draw` builds, which may use the probe image.
fn render_with(
    width: u16,
    height: u16,
    draw: impl FnOnce(&mut Scene, &mut Resources, ImageSource),
) -> Pixmap {
    let instance = wgpu::Instance::default();
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("WGPU feature tests require a GPU adapter");
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
    let config = RenderTargetConfig {
        width,
        height,
        format: wgpu::TextureFormat::Rgba8Unorm,
    };
    let (mut renderer, mut resources) = Renderer::new(&device, &queue, &config);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());

    let image = probe::probe_image_pixmap();
    let image_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Feature test image"),
        size: wgpu::Extent3d {
            width: image.width().into(),
            height: image.height().into(),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        image_texture.as_image_copy(),
        image.data_as_u8_slice(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(u32::from(image.width()) * 4),
            rows_per_image: None,
        },
        image_texture.size(),
    );
    let texture_id = TextureId(0);
    let mut texture_bindings = TextureBindings::new();
    texture_bindings.insert(
        texture_id,
        image_texture.create_view(&wgpu::TextureViewDescriptor::default()),
    );
    let mut scene = Scene::new(width, height);

    draw(
        &mut scene,
        &mut resources,
        ImageSource::external_texture(
            texture_id,
            TextureRegion::Full,
            image.may_have_transparency(),
        ),
    );

    let size = RenderSize { width, height };
    let extent = wgpu::Extent3d {
        width: width.into(),
        height: height.into(),
        depth_or_array_layers: 1,
    };

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Feature test target"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: config.format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });

    let mut options = RenderOptions::default();
    options.target_init = TargetInit::Clear(ClearSettings::Viewport { color: css::WHITE });
    let depth = renderer.create_depth_texture_view(&size);
    renderer
        .render(
            &scene,
            &mut resources,
            &mut encoder,
            RenderTarget {
                view: &texture.create_view(&wgpu::TextureViewDescriptor::default()),
                depth_view: Some(&depth),
            },
            &texture_bindings,
            options,
        )
        .unwrap();

    let bytes_per_row = (u32::from(width) * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Feature test readback"),
        size: u64::from(bytes_per_row) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: None,
            },
        },
        extent,
    );
    queue.submit([encoder.finish()]);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();

    let mut pixels = Vec::with_capacity(usize::from(width) * usize::from(height) * 4);

    {
        let mapped = buffer.slice(..).get_mapped_range().unwrap();
        for row in mapped.chunks_exact(usize::try_from(bytes_per_row).unwrap()) {
            pixels.extend_from_slice(&row[..usize::from(width) * 4]);
        }
    }

    buffer.unmap();

    Pixmap::from_parts(pixels, width, height, PixelMetadata::default())
}
