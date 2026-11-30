// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use super::{Pixmap, ProbeFeature, probe};
use vello_common::{
    TextureId,
    color::palette::css,
    paint::{ImageSource, TextureRegion},
    peniko::ImageAlphaType,
    pixmap::PixelMetadata,
};
use vello_gpu::{
    RenderSettings, Resources, Scene, WebGlRenderOptions, WebGlRenderTarget, WebGlRenderer,
    WebGlTextureBindings,
};
use wasm_bindgen::JsCast;
use web_sys::{HtmlCanvasElement, WebGl2RenderingContext};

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
    let canvas = web_sys::window()
        .unwrap()
        .document()
        .unwrap()
        .create_element("canvas")
        .unwrap()
        .dyn_into::<HtmlCanvasElement>()
        .unwrap();

    canvas.set_width(width.into());
    canvas.set_height(height.into());

    let (mut renderer, mut resources) =
        WebGlRenderer::new_with(&canvas, RenderSettings::default(), true).unwrap();

    let image = probe::probe_image_pixmap();
    let gl = renderer.gl_context();
    let image_texture = gl.create_texture().unwrap();
    gl.active_texture(WebGl2RenderingContext::TEXTURE0);
    gl.bind_texture(WebGl2RenderingContext::TEXTURE_2D, Some(&image_texture));
    gl.tex_storage_2d(
        WebGl2RenderingContext::TEXTURE_2D,
        1,
        WebGl2RenderingContext::RGBA8,
        image.width().into(),
        image.height().into(),
    );
    gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_u8_array(
        WebGl2RenderingContext::TEXTURE_2D,
        0,
        0,
        0,
        image.width().into(),
        image.height().into(),
        WebGl2RenderingContext::RGBA,
        WebGl2RenderingContext::UNSIGNED_BYTE,
        Some(image.data_as_u8_slice()),
    )
    .unwrap();
    let texture_id = TextureId(0);
    let mut texture_bindings = WebGlTextureBindings::new();
    texture_bindings.insert(
        texture_id,
        image_texture.clone(),
        image.width(),
        image.height(),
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

    let mut options = WebGlRenderOptions::default();
    options.clear_color = css::WHITE;
    renderer
        .render(
            &scene,
            &mut resources,
            WebGlRenderTarget::DrawingBuffer,
            &texture_bindings,
            options,
        )
        .unwrap();

    let gl = renderer.gl_context();
    let mut pixels = vec![0; usize::from(width) * usize::from(height) * 4];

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

    let row_bytes = usize::from(width) * 4;

    for y in 0..usize::from(height) / 2 {
        let (top, bottom) = pixels.split_at_mut((usize::from(height) - 1 - y) * row_bytes);
        top[y * row_bytes..(y + 1) * row_bytes].swap_with_slice(&mut bottom[..row_bytes]);
    }

    gl.delete_texture(Some(&image_texture));

    Pixmap::from_parts(
        pixels,
        width,
        height,
        PixelMetadata::new(ImageAlphaType::AlphaPremultiplied, true),
    )
}
