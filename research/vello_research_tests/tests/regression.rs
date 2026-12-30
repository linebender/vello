// Copyright 2024 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests to ensure that certain issues which don't deserve a test scene don't regress

use std::sync::Arc;

use scenes::ImageCache;
use scenes::SimpleText;
use vello::{
    AaConfig, RendererOptions, Scene,
    kurbo::{Affine, BezPath, Rect, RoundedRect, Stroke},
    peniko::{
        Blob, Brush, Color, ColorStop, Extend, FontData, Gradient, ImageAlphaType, ImageBrush,
        ImageData, ImageFormat, ImageQuality, InterpolationAlphaSpace, color::palette,
    },
    util::{RenderContext, block_on_wgpu},
    wgpu::{
        self, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, Extent3d,
        TexelCopyBufferInfo, TextureDescriptor, TextureFormat, TextureUsages,
    },
};
use vello_research_tests::{TestParams, smoke_snapshot_test_sync, snapshot_test_sync};

/// Test created from <https://github.com/linebender/vello/issues/616>
#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn rounded_rectangle_watertight() {
    let mut scene = Scene::new();
    let rect = RoundedRect::new(60.0, 10.0, 80.0, 30.0, 10.0);
    let stroke = Stroke::new(2.0);
    scene.stroke(&stroke, Affine::IDENTITY, palette::css::WHITE, None, &rect);
    let mut params = TestParams::new("rounded_rectangle_watertight", 70, 30);
    params.anti_aliasing = AaConfig::Msaa16;
    snapshot_test_sync(scene, &params)
        .unwrap()
        .assert_mean_less_than(0.001);
}

const DATA_IMAGE_PNG: &[u8] = include_bytes!("../snapshots/smoke/data_image_roundtrip.png");

/// Test for <https://github.com/linebender/vello/issues/972>
#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn test_data_image_roundtrip_extend_pad() {
    let mut scene = Scene::new();
    let mut images = ImageCache::new();
    let image = images
        .from_bytes(0, DATA_IMAGE_PNG)
        .unwrap()
        .with_quality(ImageQuality::Low)
        .with_extend(Extend::Pad);
    scene.draw_image(&image, Affine::IDENTITY);
    let mut params = TestParams::new(
        "data_image_roundtrip",
        image.image.width,
        image.image.height,
    );
    params.anti_aliasing = AaConfig::Area;
    smoke_snapshot_test_sync(scene, &params)
        .unwrap()
        .assert_mean_less_than(0.001);
}

/// Test for <https://github.com/linebender/vello/issues/972>
#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn test_data_image_roundtrip_extend_reflect() {
    let mut scene = Scene::new();
    let mut images = ImageCache::new();
    let image = images
        .from_bytes(0, DATA_IMAGE_PNG)
        .unwrap()
        .with_quality(ImageQuality::Low)
        .with_extend(Extend::Reflect);
    scene.draw_image(&image, Affine::IDENTITY);
    let mut params = TestParams::new(
        "data_image_roundtrip",
        image.image.width,
        image.image.height,
    );
    params.anti_aliasing = AaConfig::Area;
    smoke_snapshot_test_sync(scene, &params)
        .unwrap()
        .assert_mean_less_than(0.001);
}

/// Test for <https://github.com/linebender/vello/issues/972>
#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn test_data_image_roundtrip_extend_repeat() {
    let mut scene = Scene::new();
    let mut images = ImageCache::new();
    let image = images
        .from_bytes(0, DATA_IMAGE_PNG)
        .unwrap()
        .with_quality(ImageQuality::Low)
        .with_extend(Extend::Repeat);
    scene.draw_image(&image, Affine::IDENTITY);
    let mut params = TestParams::new(
        "data_image_roundtrip",
        image.image.width,
        image.image.height,
    );
    params.anti_aliasing = AaConfig::Area;
    smoke_snapshot_test_sync(scene, &params)
        .unwrap()
        .assert_mean_less_than(0.001);
}

/// Test created from <https://github.com/linebender/vello/issues/662>
#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn stroke_width_zero() {
    let mut scene = Scene::new();
    let stroke = Stroke::new(0.0);
    let rect = Rect::new(10.0, 10.0, 40.0, 40.0);
    let rect_stroke_color = palette::css::PEACH_PUFF;
    scene.stroke(&stroke, Affine::IDENTITY, rect_stroke_color, None, &rect);
    let mut params = TestParams::new("stroke_width_zero", 50, 50);
    params.anti_aliasing = AaConfig::Msaa16;
    snapshot_test_sync(scene, &params)
        .unwrap()
        .assert_mean_less_than(0.001);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
#[expect(clippy::cast_possible_truncation, reason = "Test code")]
fn text_stroke_width_zero() {
    let font_size = 12.;
    let mut scene = Scene::new();
    let mut simple_text = SimpleText::new();
    simple_text.add_run(
        &mut scene,
        None,
        font_size,
        palette::css::WHITE,
        Affine::translate((0., f64::from(font_size))),
        None,
        None,
        &Stroke::new(0.),
        "Testing text",
    );
    let params = TestParams::new(
        "text_stroke_width_zero",
        (font_size * 6.) as _,
        (font_size * 1.25).ceil() as _,
    );
    snapshot_test_sync(scene, &params)
        .unwrap()
        .assert_mean_less_than(0.001);
}

const GLYPH_IMAGE_BACKGROUND: [u8; 4] = [247, 243, 236, 255];

fn glyph_image_background() -> Color {
    Color::from_rgba8(
        GLYPH_IMAGE_BACKGROUND[0],
        GLYPH_IMAGE_BACKGROUND[1],
        GLYPH_IMAGE_BACKGROUND[2],
        GLYPH_IMAGE_BACKGROUND[3],
    )
}

fn glyph_image_data() -> ImageData {
    let width = 96_u32;
    let height = 96_u32;
    let mut bytes = Vec::with_capacity(usize::try_from(width * height * 4).unwrap());
    for y in 0..height {
        for x in 0..width {
            let r = 32 + u8::try_from((223 * x) / (width - 1)).unwrap();
            let g = 36 + u8::try_from((170 * y) / (height - 1)).unwrap();
            let stripe = if ((x / 8) + (y / 8)) % 2 == 0 { 34 } else { 0 };
            let b = 82 + stripe;
            bytes.extend_from_slice(&[r, g, b, 255]);
        }
    }
    ImageData {
        data: Blob::new(Arc::new(bytes)),
        format: ImageFormat::Rgba8,
        width,
        height,
        alpha_type: ImageAlphaType::Alpha,
    }
}

fn glyph_image_brush(image: &ImageData) -> Brush {
    Brush::Image(
        ImageBrush::new(image.clone())
            .with_quality(ImageQuality::Medium)
            .with_extend(Extend::Repeat),
    )
}

fn glyph_image_brush_scene(image: &ImageData) -> Scene {
    let mut scene = Scene::new();
    let mut text = SimpleText::new();
    scene.fill(
        vello::peniko::Fill::NonZero,
        Affine::IDENTITY,
        glyph_image_background(),
        None,
        &Rect::new(0.0, 0.0, 256.0, 256.0),
    );
    let brush = glyph_image_brush(image);
    text.add_var_run(
        &mut scene,
        None,
        42.0,
        &[],
        &brush,
        Affine::translate((14.0, 116.0)),
        None,
        None,
        vello::peniko::Fill::NonZero,
        "texture",
        true,
    );
    scene
}

fn image_free_scene() -> Scene {
    let mut scene = Scene::new();
    scene.fill(
        vello::peniko::Fill::NonZero,
        Affine::IDENTITY,
        Color::from_rgb8(30, 30, 34),
        None,
        &Rect::new(0.0, 0.0, 256.0, 256.0),
    );
    scene
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn glyph_image_brush_survives_image_free_render() {
    pollster::block_on(async {
        let width = 256;
        let height = 256;
        let image = glyph_image_data();
        let mut context = RenderContext::new();
        let device_id = context.device(None).await.expect("compatible device");
        let device_handle = &mut context.devices[device_id];
        let device = &device_handle.device;
        let queue = &device_handle.queue;
        let mut renderer = vello::Renderer::new(
            device,
            RendererOptions {
                num_init_threads: std::num::NonZeroUsize::new(1),
                antialiasing_support: std::iter::once(AaConfig::Area).collect(),
                ..RendererOptions::default()
            },
        )
        .expect("create renderer");
        let size = Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let target = device.create_texture(&TextureDescriptor {
            label: Some("glyph image brush target"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::STORAGE_BINDING
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let params = vello::RenderParams {
            base_color: Color::from_rgba8(0, 0, 0, 0),
            width,
            height,
            offset: (0, 0),
            antialiasing_method: AaConfig::Area,
        };

        for scene in [
            glyph_image_brush_scene(&image),
            image_free_scene(),
            glyph_image_brush_scene(&image),
        ] {
            renderer
                .render_to_texture(device, queue, &scene, &view, &params)
                .expect("render scene");
        }

        let padded_byte_width = (width * 4).next_multiple_of(256);
        let buffer_size = u64::from(padded_byte_width) * u64::from(height);
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("glyph image brush readback"),
            size: buffer_size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("glyph image brush copy"),
        });
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_byte_width),
                    rows_per_image: None,
                },
            },
            size,
        );
        queue.submit([encoder.finish()]);
        let buf_slice = buffer.slice(..);
        let (sender, receiver) = futures_intrusive::channel::shared::oneshot_channel();
        buf_slice.map_async(wgpu::MapMode::Read, move |v| sender.send(v).unwrap());
        block_on_wgpu(device, receiver.receive())
            .expect("map callback")
            .expect("map readback");
        let data = buf_slice.get_mapped_range().unwrap();
        let unpadded_byte_width = usize::try_from(width * 4).unwrap();
        let padded_byte_width = usize::try_from(padded_byte_width).unwrap();
        let non_background_pixels = data
            .chunks(padded_byte_width)
            .flat_map(|row| row[..unpadded_byte_width].as_chunks::<4>().0)
            .filter(|pixel| **pixel != GLYPH_IMAGE_BACKGROUND)
            .count();
        assert!(
            non_background_pixels > 0,
            "image brush glyph run rendered as a blank image after an image-free render"
        );
    });
}

/// <https://github.com/web-platform-tests/wpt/blob/18c64a74b1/html/canvas/element/fill-and-stroke-styles/2d.gradient.interpolate.coloralpha.html>
/// See <https://github.com/linebender/vello/issues/1056>.
#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn test_gradient_color_alpha_premultiplied() {
    let mut scene = Scene::new();
    let viewport = Rect::new(0., 0., 100., 50.);
    scene.fill(
        vello::peniko::Fill::NonZero,
        Affine::IDENTITY,
        &Gradient::new_linear((0., 0.), (100., 0.))
            .with_stops([
                ColorStop {
                    offset: 0.,
                    color: Color::from_rgba8(255, 255, 0, 0).into(),
                },
                ColorStop {
                    offset: 1.,
                    color: Color::from_rgba8(0, 0, 255, 255).into(),
                },
            ])
            .with_interpolation_alpha_space(InterpolationAlphaSpace::Premultiplied),
        None,
        &viewport,
    );
    let mut params = TestParams::new("gradient_color_alpha_premultiplied", 100, 50);
    params.base_color = Some(palette::css::WHITE);
    smoke_snapshot_test_sync(scene, &params)
        .unwrap()
        .assert_mean_less_than(0.001);
}

/// <https://github.com/web-platform-tests/wpt/blob/18c64a74b1/html/canvas/element/fill-and-stroke-styles/2d.gradient.interpolate.coloralpha.html>
/// See <https://github.com/linebender/vello/issues/1056>.
#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn test_gradient_color_alpha_unpremultiplied() {
    let mut scene = Scene::new();
    let viewport = Rect::new(0., 0., 100., 50.);
    scene.fill(
        vello::peniko::Fill::NonZero,
        Affine::IDENTITY,
        &Gradient::new_linear((0., 0.), (100., 0.))
            .with_stops([
                ColorStop {
                    offset: 0.,
                    color: Color::from_rgba8(255, 255, 0, 0).into(),
                },
                ColorStop {
                    offset: 1.,
                    color: Color::from_rgba8(0, 0, 255, 255).into(),
                },
            ])
            .with_interpolation_alpha_space(InterpolationAlphaSpace::Unpremultiplied),
        None,
        &viewport,
    );
    let mut params = TestParams::new("gradient_color_alpha_unpremultiplied", 100, 50);
    params.base_color = Some(palette::css::WHITE);
    smoke_snapshot_test_sync(scene, &params)
        .unwrap()
        .assert_mean_less_than(0.001);
}

/// Test created from <https://github.com/linebender/vello/issues/680>
fn many_bins(use_cpu: bool) {
    let mut scene = Scene::new();
    scene.fill(
        vello::peniko::Fill::NonZero,
        Affine::IDENTITY,
        palette::css::RED,
        None,
        &Rect::new(-5., -5., 256. * 20., 256. * 20.),
    );
    let params = TestParams {
        use_cpu,
        ..TestParams::new("many_bins", 256 * 17, 256 * 17)
    };
    let image = vello_research_tests::render_then_debug_sync(&scene, &params).unwrap();
    assert_eq!(image.format, ImageFormat::Rgba8, "image should be Rgba8");
    let mut red_count = 0;
    let mut black_count = 0;
    for pixel @ &[r, g, b, a] in image.data.data().as_chunks::<4>().0 {
        let is_red = r == 255 && g == 0 && b == 0 && a == 255;
        let is_black = r == 0 && g == 0 && b == 0 && a == 255;
        if !is_red && !is_black {
            panic!("{pixel:?}");
        }
        match (is_red, is_black) {
            (true, true) => unreachable!(),
            (true, false) => red_count += 1,
            (false, true) => black_count += 1,
            (false, false) => panic!("Got unexpected pixel {pixel:?}"),
        }
    }
    let drawn_bins = 17 /* x bins */ * 17 /* y bins*/;
    let expected_red_count = drawn_bins * 256 /* tiles per bin */ * 256 /* Pixels per tile */;
    assert_eq!(
        red_count, expected_red_count,
        "number of drawn red pixels should match the expected pixel count for 17x17 bins"
    );
    assert_eq!(
        black_count, 0,
        "no black pixels should remain in the render"
    );
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn many_bins_gpu() {
    many_bins(false);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn many_bins_cpu() {
    many_bins(true);
}

/// Test for <https://github.com/linebender/vello/issues/1483>
///
/// A stroke whose outer edge lies on the target's top edge must not fill the top row of tiles.
#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn stroke_rect_on_top_edge() {
    let mut scene = Scene::new();
    scene.stroke(
        &Stroke::new(1.0),
        Affine::IDENTITY,
        palette::css::RED,
        None,
        &Rect::from_origin_size((113.5, 0.5), (103.0, 61.0)),
    );
    let params = TestParams::new("stroke_rect_on_top_edge", 240, 72);
    snapshot_test_sync(scene, &params)
        .unwrap()
        .assert_mean_less_than(0.001);
}

/// Like [`stroke_rect_on_top_edge`], for a closed path that starts with a quad.
#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn stroke_quad_on_top_edge() {
    let mut path = BezPath::new();
    path.move_to((20.5, 0.5));
    path.quad_to((183.5, 0.5), (183.5, 61.0));
    path.line_to((20.5, 61.0));
    path.close_path();
    let mut scene = Scene::new();
    scene.stroke(
        &Stroke::new(1.0),
        Affine::IDENTITY,
        palette::css::RED,
        None,
        &path,
    );
    let params = TestParams::new("stroke_quad_on_top_edge", 200, 72);
    snapshot_test_sync(scene, &params)
        .unwrap()
        .assert_mean_less_than(0.001);
}

/// Test for <https://github.com/linebender/vello/issues/2019>
///
/// Glyphs that also have an `EBDT` mask strike should be drawn from their outlines.
#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn ebdt_glyphs_with_outlines() {
    const FONT: &[u8] = include_bytes!("../../../assets/ebdt/ebdt.ttf");
    let font = FontData::new(Blob::new(Arc::new(FONT)), 0);
    let font_size = 48.;
    let mut scene = Scene::new();
    SimpleText::new().add_var_run(
        &mut scene,
        Some(&font),
        font_size,
        &[],
        palette::css::ORANGE,
        Affine::translate((4., f64::from(font_size))),
        None,
        None,
        vello::peniko::Fill::NonZero,
        "AB",
        false,
    );
    let params = TestParams::new("ebdt_glyphs_with_outlines", 80, 56);
    snapshot_test_sync(scene, &params)
        .unwrap()
        .assert_mean_less_than(0.001);
}

fn pixel_at(image: &ImageData, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * image.width + x) * 4) as usize;
    image.data.data()[idx..idx + 4].try_into().unwrap()
}

fn render_offset_passes(
    width: u32,
    height: u32,
    aa: AaConfig,
    use_cpu: bool,
    passes: &[(&Scene, vello::RenderParams)],
) -> ImageData {
    pollster::block_on(vello_research_tests::render_passes(
        width, height, aa, use_cpu, passes,
    ))
    .unwrap()
}

fn offset_damage_region_test(aa: AaConfig, use_cpu: bool) {
    let (tex_w, tex_h) = (128, 96);
    let (damage_w, damage_h) = (37, 29);
    let offset = (19, 23);
    let params = |base_color, width, height, offset| vello::RenderParams {
        base_color,
        width,
        height,
        offset,
        antialiasing_method: aa,
    };

    let mut base_scene = Scene::new();
    base_scene.fill(
        vello::peniko::Fill::NonZero,
        Affine::IDENTITY,
        palette::css::GOLD,
        None,
        &Rect::new(10.0, 10.0, 118.0, 86.0),
    );
    base_scene.fill(
        vello::peniko::Fill::NonZero,
        Affine::IDENTITY,
        palette::css::TEAL,
        None,
        &RoundedRect::new(0.0, 0.0, 90.0, 70.0, 12.0),
    );

    // Geometry extends past (damage_w, damage_h) to verify clipping to the rendered region.
    let mut damage_scene = Scene::new();
    damage_scene.fill(
        vello::peniko::Fill::NonZero,
        Affine::IDENTITY,
        &Gradient::new_linear((0.0, 0.0), (damage_w as f32, damage_h as f32)).with_stops([
            ColorStop {
                offset: 0.0,
                color: palette::css::CRIMSON.into(),
            },
            ColorStop {
                offset: 1.0,
                color: palette::css::CORNFLOWER_BLUE.into(),
            },
        ]),
        None,
        &Rect::new(-10.0, -10.0, damage_w as f64 + 10.0, damage_h as f64 + 10.0),
    );
    damage_scene.fill(
        vello::peniko::Fill::NonZero,
        Affine::IDENTITY,
        palette::css::LIME.with_alpha(0.75),
        None,
        &RoundedRect::new(4.0, 3.0, 32.0, 25.0, 6.0),
    );

    let full = params(palette::css::NAVY, tex_w, tex_h, (0, 0));
    let baseline = render_offset_passes(tex_w, tex_h, aa, use_cpu, &[(&base_scene, full)]);
    let damage_ref = render_offset_passes(
        damage_w,
        damage_h,
        aa,
        use_cpu,
        &[(
            &damage_scene,
            params(palette::css::WHITE, damage_w, damage_h, (0, 0)),
        )],
    );
    // Overlay `damage_scene` onto `full` and check if the scene is correctly placed and clipped.
    let combined = render_offset_passes(
        tex_w,
        tex_h,
        aa,
        use_cpu,
        &[
            (
                &base_scene,
                params(palette::css::NAVY, tex_w, tex_h, (0, 0)),
            ),
            (
                &damage_scene,
                params(palette::css::WHITE, damage_w, damage_h, offset),
            ),
        ],
    );

    for y in 0..tex_h {
        for x in 0..tex_w {
            let (sx, sy) = (x as i32 - offset.0, y as i32 - offset.1);
            let expected = if sx >= 0 && sx < damage_w as i32 && sy >= 0 && sy < damage_h as i32 {
                pixel_at(&damage_ref, sx as u32, sy as u32)
            } else {
                pixel_at(&baseline, x, y)
            };
            assert_eq!(
                pixel_at(&combined, x, y),
                expected,
                "mismatch at ({x}, {y})"
            );
        }
    }
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn render_offset_damage_region() {
    offset_damage_region_test(AaConfig::Area, false);
    offset_damage_region_test(AaConfig::Msaa16, false);
    offset_damage_region_test(AaConfig::Area, true);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn render_offset_clips_to_texture_bounds() {
    let (tex_w, tex_h) = (64, 48);
    let (sub_w, sub_h) = (40, 30);
    let (pos_offset, neg_offset) = ((40, 30), (-15, -11));
    let params = |base_color, width, height, offset, aa| vello::RenderParams {
        base_color,
        width,
        height,
        offset,
        antialiasing_method: aa,
    };

    let empty = Scene::new();
    let mut sub = Scene::new();
    sub.fill(
        vello::peniko::Fill::NonZero,
        Affine::IDENTITY,
        palette::css::LIME,
        None,
        &RoundedRect::new(2.0, 2.0, 38.0, 28.0, 5.0),
    );

    let sub_ref = render_offset_passes(
        sub_w,
        sub_h,
        AaConfig::Area,
        false,
        &[(
            &sub,
            params(palette::css::RED, sub_w, sub_h, (0, 0), AaConfig::Area),
        )],
    );
    let mut passes = vec![
        (
            &empty,
            params(palette::css::BLUE, tex_w, tex_h, (0, 0), AaConfig::Area),
        ),
        (
            &sub,
            params(palette::css::RED, sub_w, sub_h, pos_offset, AaConfig::Area),
        ),
        (
            &sub,
            params(palette::css::RED, sub_w, sub_h, neg_offset, AaConfig::Area),
        ),
    ];
    for oob in [
        (tex_w as i32, 0),
        (0, tex_h as i32),
        (-(sub_w as i32), 0),
        (0, -(sub_h as i32)),
        (i32::MAX, i32::MAX),
        (i32::MIN, i32::MIN),
    ] {
        passes.push((
            &sub,
            params(palette::css::WHITE, sub_w, sub_h, oob, AaConfig::Area),
        ));
    }
    let combined = render_offset_passes(tex_w, tex_h, AaConfig::Area, false, &passes);

    let blue = [0, 0, 255, 255];
    for y in 0..tex_h {
        for x in 0..tex_w {
            let (nx, ny) = (x as i32 - neg_offset.0, y as i32 - neg_offset.1);
            let (px, py) = (x as i32 - pos_offset.0, y as i32 - pos_offset.1);
            let expected = if nx >= 0 && nx < sub_w as i32 && ny >= 0 && ny < sub_h as i32 {
                pixel_at(&sub_ref, nx as u32, ny as u32)
            } else if px >= 0 && py >= 0 {
                pixel_at(&sub_ref, px as u32, py as u32)
            } else {
                blue
            };
            assert_eq!(
                pixel_at(&combined, x, y),
                expected,
                "mismatch at ({x}, {y})"
            );
        }
    }

    // Scene larger than the texture on all four sides with a negative offset (MSAA16).
    let (crop_w, crop_h, crop_offset) = (24, 18, (-9_i32, -7_i32));
    let sub_msaa = render_offset_passes(
        sub_w,
        sub_h,
        AaConfig::Msaa16,
        false,
        &[(
            &sub,
            params(palette::css::RED, sub_w, sub_h, (0, 0), AaConfig::Msaa16),
        )],
    );
    let cropped = render_offset_passes(
        crop_w,
        crop_h,
        AaConfig::Msaa16,
        false,
        &[(
            &sub,
            params(
                palette::css::RED,
                sub_w,
                sub_h,
                crop_offset,
                AaConfig::Msaa16,
            ),
        )],
    );
    for y in 0..crop_h {
        for x in 0..crop_w {
            let expected = pixel_at(
                &sub_msaa,
                (x as i32 - crop_offset.0) as u32,
                (y as i32 - crop_offset.1) as u32,
            );
            assert_eq!(
                pixel_at(&cropped, x, y),
                expected,
                "crop mismatch at ({x}, {y})"
            );
        }
    }
}
