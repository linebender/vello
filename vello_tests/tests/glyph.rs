// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests for glyph rendering.

use crate::renderer::Renderer;
use crate::util::default_stroke;
#[cfg(target_os = "macos")]
use crate::util::layout_glyphs_apple_color_emoji;
use crate::util::{
    layout_glyphs_noto_cbtf, layout_glyphs_noto_colr, layout_glyphs_roboto,
    layout_glyphs_twemoji_colr, stops_blue_green_red_yellow,
};
use glifo::{
    BitmapGlyphImage, BitmapGlyphProvider, BitmapGlyphRequest, FontEmbolden, Glyph,
    GlyphMaintenance,
};
use std::f64::consts::FRAC_PI_4;
use std::io::Cursor;
use std::iter;
use std::sync::Arc;
use vello_common::color::Srgb;
use vello_common::color::palette::css::{BLACK, BLUE, GOLD, GREEN, REBECCA_PURPLE, WHITE};
use vello_common::draw::FillDraw;
use vello_common::kurbo::{Affine, Diagonal2, Point, Rect, Stroke};
use vello_common::paint::{Brush, Image, Paint, PaintRef, PremulColor};
use vello_common::peniko::{
    BlendMode, Blob, Color, Compose, Extend, FontData, Gradient, ImageQuality, ImageSampler,
    LinearGradientPosition, Mix,
};
use vello_common::pixmap::{PixelMetadata, Pixmap};
use vello_dev_macros::vello_test;
use vello_gpu::AtlasConfig;

fn render_transform_composition_rows(
    ctx: &mut impl Renderer,
    enable_caching: bool,
    hint: bool,
    reverse_x_shift: f64,
    paint: impl Into<Paint>,
    layout: impl Fn(f32) -> (FontData, Vec<Glyph>),
) {
    let rows = [
        (Affine::IDENTITY, 20.0_f32, Affine::IDENTITY),
        (Affine::scale(20.0), 1.0_f32, Affine::IDENTITY),
        (Affine::IDENTITY, 10.0_f32, Affine::scale(2.0)),
        (Affine::scale(2.0), 5.0_f32, Affine::scale(2.0)),
        (
            Affine::translate((-4.0, 0.0)),
            20.0_f32,
            Affine::translate((4.0, 0.0)),
        ),
        (
            Affine::translate((-4.0, 0.0)) * Affine::scale(4.0),
            5.0_f32,
            Affine::translate((1.0, 0.0)),
        ),
        (
            Affine::translate((-1.0, 0.0)),
            40.0_f32,
            Affine::scale(0.5) * Affine::translate((2.0, 0.0)),
        ),
        (
            Affine::IDENTITY,
            20.0_f32,
            Affine::translate((10.0, -10.0))
                * Affine::rotate(FRAC_PI_4)
                * Affine::translate((-10.0, 10.0)),
        ),
        (
            Affine::IDENTITY,
            20.0_f32,
            Affine::translate((10.0, -10.0))
                * Affine::skew(0.35, 0.0)
                * Affine::translate((-10.0, 10.0)),
        ),
        (
            Affine::IDENTITY,
            20.0_f32,
            Affine::translate((10.0, -10.0))
                * Affine::skew(0.0, 0.2)
                * Affine::translate((-10.0, 10.0)),
        ),
        (
            Affine::scale_non_uniform(1.0, -1.0) * Affine::translate((0.0, 20.0)),
            20.0_f32,
            Affine::IDENTITY,
        ),
        (
            Affine::scale_non_uniform(-1.0, 1.0) * Affine::translate((-reverse_x_shift, 0.0)),
            20.0_f32,
            Affine::IDENTITY,
        ),
        (
            Affine::scale_non_uniform(-1.0, -1.0) * Affine::translate((-reverse_x_shift, 20.0)),
            20.0_f32,
            Affine::IDENTITY,
        ),
    ];

    let paint: Paint = paint.into();

    let mut y = 28.35;
    for (run_scale_transform, font_size, glyph_transform) in rows {
        let (font, glyphs) = layout(font_size);
        let transform = Affine::translate((16.0, y)) * run_scale_transform;
        ctx.glyph_run(&font, &paint, transform)
            .font_size(font_size)
            .atlas_cache(enable_caching)
            .glyph_transform(glyph_transform)
            .hint(hint)
            .fill_glyphs(glyphs.into_iter())
            .unwrap();
        y += 30.0;
    }
}

#[vello_test(width = 300, height = 70, glyph)]
fn glyphs_filled(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 50_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello, world!", font_size);

    let transform = Affine::translate((0., f64::from(font_size)));
    ctx.glyph_run(&font, REBECCA_PURPLE.with_alpha(0.5), transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .hint(true)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 300, height = 70, glyph)]
fn glyphs_filled_unhinted(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 50_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello, world!", font_size);

    let transform = Affine::translate((0., f64::from(font_size)));
    ctx.glyph_run(&font, REBECCA_PURPLE.with_alpha(0.5), transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .hint(false)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 250, height = 70)]
fn glyphs_invalid_id_does_not_stop_run(ctx: &mut impl Renderer) {
    let font_size = 50.0_f32;
    let (font, mut glyphs) = layout_glyphs_roboto("HelloWorld", font_size);
    let invalid_index = glyphs.len() / 2;
    glyphs[invalid_index].id = u32::MAX;

    let transform = Affine::translate((0.0, f64::from(font_size)));
    let result = ctx
        .glyph_run(&font, REBECCA_PURPLE.with_alpha(0.5), transform)
        .font_size(font_size)
        .atlas_cache(false)
        .hint(false)
        .fill_glyphs(glyphs.into_iter());

    let error = result.expect_err("invalid glyph ID should be reported");
    assert_eq!(
        error.first_skipped.index, invalid_index,
        "the invalid glyph should be reported at its position in the run"
    );
    assert_eq!(
        error.first_skipped.glyph.id,
        u32::MAX,
        "the reported glyph should be the invalid one"
    );
    assert_eq!(
        error.first_skipped.reason,
        glifo::GlyphSkipReason::NoRenderableRepresentation,
        "an invalid glyph ID has no renderable representation"
    );
    assert_eq!(
        error.skipped_count, 1,
        "only the invalid glyph should be skipped"
    );
}

#[vello_test(width = 760, height = 140)]
fn glyphs_emboldened(ctx: &mut impl Renderer) {
    let font_size: f32 = 44_f32;
    let (font, glyphs) = layout_glyphs_roboto("this is regular and emboldened text", font_size);

    let transform = Affine::translate((0., f64::from(font_size)));
    ctx.glyph_run(&font, REBECCA_PURPLE.with_alpha(0.5), transform)
        .font_size(font_size)
        .hint(true)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();

    let (font, glyphs) = layout_glyphs_roboto("this is regular and emboldened text", font_size);

    let transform = Affine::translate((0., f64::from(font_size) + 58.0));
    ctx.glyph_run(&font, REBECCA_PURPLE.with_alpha(0.5), transform)
        .font_size(font_size)
        .font_embolden(FontEmbolden::new(Diagonal2::new(1.0, 1.0)))
        .hint(true)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

// An RTX 3090 Ti on Windows needs one level more GPU tolerance, through wgpu and in WebGL.
// See <https://github.com/linebender/vello/issues/2084>
#[vello_test(
    width = 760,
    height = 140,
    windows(gpu_tolerance = 1),
    wasm(gpu_tolerance = 1)
)]
fn glyphs_emboldened_unhinted(ctx: &mut impl Renderer) {
    let font_size: f32 = 44_f32;
    let (font, glyphs) = layout_glyphs_roboto("this is regular and emboldened text", font_size);

    let transform = Affine::translate((0., f64::from(font_size)));
    ctx.glyph_run(&font, REBECCA_PURPLE.with_alpha(0.5), transform)
        .font_size(font_size)
        .hint(false)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();

    let (font, glyphs) = layout_glyphs_roboto("this is regular and emboldened text", font_size);

    let transform = Affine::translate((0., f64::from(font_size) + 58.0));
    ctx.glyph_run(&font, REBECCA_PURPLE.with_alpha(0.5), transform)
        .font_size(font_size)
        .font_embolden(FontEmbolden::new(Diagonal2::new(1.0, 1.0)))
        .hint(false)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 300, height = 70, glyph)]
fn glyphs_stroked(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 50_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello, world!", font_size);

    let transform = Affine::translate((0., f64::from(font_size)));
    ctx.glyph_run(&font, REBECCA_PURPLE.with_alpha(0.5), transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .hint(true)
        .stroke_glyphs(&default_stroke(), glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 300, height = 70, glyph)]
fn glyphs_stroked_unhinted(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 50_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello, world!", font_size);

    let transform = Affine::translate((0., f64::from(font_size)));
    ctx.glyph_run(&font, REBECCA_PURPLE.with_alpha(0.5), transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .hint(false)
        .stroke_glyphs(&default_stroke(), glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 300, height = 70, glyph)]
fn glyphs_stroked_scaled_up(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 5_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello, world!", font_size);

    let transform = Affine::translate((0., f64::from(font_size))).then_scale(10.0);
    let stroke = Stroke {
        width: 0.3,
        ..Stroke::default()
    };
    ctx.glyph_run(&font, REBECCA_PURPLE.with_alpha(0.5), transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .hint(false)
        .stroke_glyphs(&stroke, glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 300, height = 70, glyph)]
fn glyphs_large_stroke_width(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 50_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello, world!", font_size);

    let transform = Affine::translate((0., f64::from(font_size)));
    let stroke = Stroke {
        width: 3.0,
        ..Stroke::default()
    };
    ctx.glyph_run(&font, REBECCA_PURPLE.with_alpha(0.5), transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .stroke_glyphs(&stroke, glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 300, height = 120)]
fn glyphs_stroked_then_filled(ctx: &mut impl Renderer) {
    let font_size: f32 = 50_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello, world!", font_size);

    render_roboto_with_mode(
        ctx,
        &font,
        font_size,
        glyphs.iter().copied(),
        Affine::translate((0., f64::from(font_size))),
        DrawMode::Stroke,
    );
    render_roboto_with_mode(
        ctx,
        &font,
        font_size,
        glyphs.into_iter(),
        Affine::translate((0., f64::from(font_size * 2.0))),
        DrawMode::Fill,
    );
}

#[vello_test(width = 300, height = 120)]
fn glyphs_filled_then_stroked(ctx: &mut impl Renderer) {
    let font_size: f32 = 50_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello, world!", font_size);

    render_roboto_with_mode(
        ctx,
        &font,
        font_size,
        glyphs.iter().copied(),
        Affine::translate((0., f64::from(font_size))),
        DrawMode::Fill,
    );
    render_roboto_with_mode(
        ctx,
        &font,
        font_size,
        glyphs.into_iter(),
        Affine::translate((0., f64::from(font_size * 2.0))),
        DrawMode::Stroke,
    );
}

#[vello_test(width = 300, height = 70, glyph)]
fn glyphs_skewed(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 50_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello, world!", font_size);

    let transform = Affine::translate((0., f64::from(font_size)));
    ctx.glyph_run(&font, REBECCA_PURPLE.with_alpha(0.5), transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .glyph_transform(Affine::skew(-20_f64.to_radians().tan(), 0.))
        .hint(true)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 300, height = 70, glyph)]
fn glyphs_skewed_unhinted(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 50_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello, world!", font_size);

    let transform = Affine::translate((0., f64::from(font_size)));
    ctx.glyph_run(&font, REBECCA_PURPLE.with_alpha(0.5), transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .glyph_transform(Affine::skew(-20_f64.to_radians().tan(), 0.))
        .hint(false)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 250, height = 75, glyph)]
fn glyphs_skewed_long(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 20_f32;
    let (font, glyphs) = layout_glyphs_roboto(
        "Lorem ipsum dolor sit amet,\nconsectetur adipiscing elit.\nSed ornare arcu lectus.",
        font_size,
    );

    let transform = Affine::translate((0., f64::from(font_size)));
    ctx.glyph_run(&font, REBECCA_PURPLE, transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .glyph_transform(Affine::skew(-10_f64.to_radians().tan(), 0.))
        .hint(true)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 250, height = 75, glyph)]
fn glyphs_skewed_long_unhinted(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 20_f32;
    let (font, glyphs) = layout_glyphs_roboto(
        "Lorem ipsum dolor sit amet,\nconsectetur adipiscing elit.\nSed ornare arcu lectus.",
        font_size,
    );

    let transform = Affine::translate((0., f64::from(font_size)));
    ctx.glyph_run(&font, REBECCA_PURPLE, transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .glyph_transform(Affine::skew(-10_f64.to_radians().tan(), 0.))
        .hint(false)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 150, height = 125, glyph)]
fn glyphs_skewed_unskewed(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 50_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello,\nworld!", font_size);

    let transform = Affine::translate((0., f64::from(font_size)))
        * Affine::skew(-20_f64.to_radians().tan(), 0.);
    ctx.glyph_run(&font, REBECCA_PURPLE, transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .glyph_transform(Affine::skew(20_f64.to_radians().tan(), 0.))
        .hint(true)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 150, height = 125, cpu_diff_pixels = 1, glyph)]
fn glyphs_skewed_unskewed_unhinted(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 50_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello,\nworld!", font_size);

    let transform = Affine::translate((0., f64::from(font_size)))
        * Affine::skew(-20_f64.to_radians().tan(), 0.);
    ctx.glyph_run(&font, REBECCA_PURPLE, transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .glyph_transform(Affine::skew(20_f64.to_radians().tan(), 0.))
        .hint(false)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 150, height = 125, glyph)]
fn glyphs_scaled(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 25_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello,\nworld!", font_size);

    let transform = Affine::translate((0., f64::from(font_size))).then_scale(2.0);
    ctx.glyph_run(&font, REBECCA_PURPLE.with_alpha(0.5), transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .hint(true)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 150, height = 125, glyph)]
fn glyphs_scaled_unhinted(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 25_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello,\nworld!", font_size);

    let transform = Affine::translate((0., f64::from(font_size))).then_scale(2.0);
    ctx.glyph_run(&font, REBECCA_PURPLE.with_alpha(0.5), transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .hint(false)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 150, height = 125, glyph)]
fn glyphs_glyph_transform(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 25_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello,\nworld!", font_size);

    let transform = Affine::translate((0., f64::from(font_size))).then_scale(2.0);
    ctx.glyph_run(&font, REBECCA_PURPLE.with_alpha(0.5), transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .glyph_transform(Affine::translate((10., 10.)))
        .hint(true)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 150, height = 125, glyph)]
fn glyphs_glyph_transform_unhinted(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 25_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello,\nworld!", font_size);

    let transform = Affine::translate((0., f64::from(font_size))).then_scale(2.0);
    ctx.glyph_run(&font, REBECCA_PURPLE.with_alpha(0.5), transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .glyph_transform(Affine::translate((10., 10.)))
        .hint(false)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

enum GlyphPaint {
    Gradient,
    Image,
}

fn glyphs_with_transformed_paint_inner(
    ctx: &mut impl Renderer,
    enable_caching: bool,
    mode: DrawMode,
    glyph_paint: GlyphPaint,
) {
    const SCENE_WIDTH: f64 = 300.0;
    const GRADIENT_WIDTH: f64 = SCENE_WIDTH / 2.0;
    const IMAGE_WIDTH: f64 = 4.0;
    const BASELINE_DELTA: f64 = 40.0;

    let font_size = 36.0_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello World", font_size);
    let text_width = glyphs
        .last()
        .map_or(0.0, |glyph| f64::from(glyph.x) + f64::from(font_size) * 0.6);
    let centered_x = ((SCENE_WIDTH - text_width) / 2.0) as f32;
    let brush = match glyph_paint {
        GlyphPaint::Gradient => Brush::from(Gradient {
            kind: LinearGradientPosition {
                start: Point::new(0.0, 0.0),
                end: Point::new(GRADIENT_WIDTH, 0.0),
            }
            .into(),
            stops: stops_blue_green_red_yellow(),
            ..Default::default()
        }),
        GlyphPaint::Image => {
            let color_strip = stops_blue_green_red_yellow();
            let pixels = color_strip
                .0
                .iter()
                .flat_map(|stop| {
                    PremulColor::from_alpha_color(stop.color.to_alpha_color::<Srgb>())
                        .as_premul_rgba8()
                        .to_u8_array()
                })
                .collect();
            let image = ctx.get_image_source(Arc::new(Pixmap::from_parts(
                pixels,
                4,
                1,
                PixelMetadata::default(),
            )));
            Brush::Image(
                Image {
                    image,
                    sampler: ImageSampler {
                        x_extend: Extend::Pad,
                        y_extend: Extend::Pad,
                        // TODO: There seems to be a mismatch when using `Medium` here between GPU and CPU,
                        // so let's use `Low` for now.
                        quality: ImageQuality::Low,
                        alpha: 1.0,
                    },
                }
                .into(),
            )
        }
    };

    let stroke = Stroke {
        width: 1.5,
        ..Stroke::default()
    };

    let mut baseline_y = 42.0;
    // 1) Visible gradient starts at green since we only translate the
    // glyph X, which shouldn't affect the paint transform.
    // 2) Visible gradient starts at 2, since paint is transformed along with
    // the path transform.
    // 3) Same as 2), just that the source is the paint transform instead of the
    // scene transform.
    // 4) Gradient should be shifted to the right, since it's affected by
    // scene transform + paint transform.
    for (use_render_transform, shift_gradient) in
        [(false, false), (true, false), (false, true), (true, true)]
    {
        let (transform, glyph_x) = if use_render_transform {
            (Affine::translate((centered_x as f64, baseline_y)), 0.0)
        } else {
            (Affine::translate((0.0, baseline_y)), centered_x)
        };
        let paint_transform = match glyph_paint {
            GlyphPaint::Gradient => {
                if shift_gradient {
                    Affine::translate((centered_x as f64, 0.0))
                } else {
                    Affine::IDENTITY
                }
            }
            GlyphPaint::Image => {
                let image_transform = Affine::scale_non_uniform(GRADIENT_WIDTH / IMAGE_WIDTH, 1.0);
                if shift_gradient {
                    Affine::translate((centered_x as f64, 0.0)) * image_transform
                } else {
                    image_transform
                }
            }
        };
        let row_glyphs = glyphs.iter().map(|glyph| Glyph {
            id: glyph.id,
            x: glyph.x + glyph_x,
            y: glyph.y,
        });

        let paint = PaintRef::from(&brush).with_transform(paint_transform);
        let builder = ctx
            .glyph_run(&font, paint, transform)
            .font_size(font_size)
            .atlas_cache(enable_caching)
            .hint(false);

        match mode {
            DrawMode::Fill => builder.fill_glyphs(row_glyphs),
            DrawMode::Stroke => builder.stroke_glyphs(&stroke, row_glyphs),
        }
        .unwrap();

        baseline_y += BASELINE_DELTA;
    }
}

#[vello_test(width = 300, height = 180, glyph)]
fn glyphs_with_gradient(ctx: &mut impl Renderer, enable_caching: bool) {
    glyphs_with_transformed_paint_inner(ctx, enable_caching, DrawMode::Fill, GlyphPaint::Gradient);
}

#[vello_test(width = 300, height = 180, glyph)]
fn glyphs_with_gradient_stroked(ctx: &mut impl Renderer, enable_caching: bool) {
    glyphs_with_transformed_paint_inner(
        ctx,
        enable_caching,
        DrawMode::Stroke,
        GlyphPaint::Gradient,
    );
}

#[vello_test(width = 300, height = 180, glyph)]
fn glyphs_with_image(ctx: &mut impl Renderer, enable_caching: bool) {
    glyphs_with_transformed_paint_inner(ctx, enable_caching, DrawMode::Fill, GlyphPaint::Image);
}

#[vello_test(width = 110, height = 410, glyph, gpu_tolerance = 1)]
fn glyphs_transform_composition_rows_outline(ctx: &mut impl Renderer, enable_caching: bool) {
    render_transform_composition_rows(
        ctx,
        enable_caching,
        false,
        47.0,
        REBECCA_PURPLE.with_alpha(0.5),
        |font_size| layout_glyphs_roboto("Hello", font_size),
    );
}

#[vello_test(width = 110, height = 410, glyph, gpu_tolerance = 1)]
fn glyphs_transform_composition_rows_outline_hinted(ctx: &mut impl Renderer, enable_caching: bool) {
    render_transform_composition_rows(
        ctx,
        enable_caching,
        true,
        47.0,
        REBECCA_PURPLE.with_alpha(0.5),
        |font_size| layout_glyphs_roboto("Hello", font_size),
    );
}

// Next two tests require high tolerance on CPU likely due to having to use bicubic interpolation, since
// we downscale a lot.
//
// On GPU, bitmap glyphs are filtered by the hardware, whose interpolation weights have limited
// precision.

#[vello_test(
    width = 210,
    height = 410,
    glyph,
    cpu_u8_tolerance = 3,
    gpu_tolerance = 1
)]
fn glyphs_transform_composition_rows_bitmap(ctx: &mut impl Renderer, enable_caching: bool) {
    render_transform_composition_rows(ctx, enable_caching, false, 100.0, BLACK, |font_size| {
        layout_glyphs_noto_cbtf("✅👀🎉🤠", font_size)
    });
}

#[vello_test(
    width = 210,
    height = 410,
    glyph,
    cpu_u8_tolerance = 3,
    gpu_tolerance = 1
)]
fn glyphs_transform_composition_rows_bitmap_hinted(ctx: &mut impl Renderer, enable_caching: bool) {
    render_transform_composition_rows(ctx, enable_caching, true, 100.0, BLACK, |font_size| {
        layout_glyphs_noto_cbtf("✅👀🎉🤠", font_size)
    });
}

// TODO: The cached versions of COLR glyphs seem to have a slight shift, investigate.

#[vello_test(
    width = 210,
    height = 410,
    cpu_u8_tolerance = 3,
    gpu_tolerance = 3,
    glyph
)]
fn glyphs_transform_composition_rows_colr(ctx: &mut impl Renderer, enable_caching: bool) {
    render_transform_composition_rows(ctx, enable_caching, false, 100.0, BLACK, |font_size| {
        layout_glyphs_noto_colr("✅👀🎉🤠", font_size)
    });
}

#[vello_test(
    width = 210,
    height = 410,
    cpu_u8_tolerance = 3,
    gpu_tolerance = 3,
    glyph
)]
fn glyphs_transform_composition_rows_colr_hinted(ctx: &mut impl Renderer, enable_caching: bool) {
    render_transform_composition_rows(ctx, enable_caching, true, 100.0, BLACK, |font_size| {
        layout_glyphs_noto_colr("✅👀🎉🤠", font_size)
    });
}

#[vello_test(
    width = 265,
    height = 198,
    cpu_u8_tolerance = 3,
    gpu_tolerance = 3,
    glyph
)]
fn glyphs_colr_blend_mode(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 50_f32;
    let (font, glyphs) = layout_glyphs_noto_colr("✅👀🎉🤠", font_size);
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 265.0, 198.0), GOLD));

    let blend_modes = [
        BlendMode::new(Mix::Multiply, Compose::SrcOver),
        BlendMode::new(Mix::Difference, Compose::SrcOver),
        BlendMode::new(Mix::Normal, Compose::DestOut),
    ];
    for (i, blend_mode) in blend_modes.into_iter().enumerate() {
        let transform = Affine::translate((7.0, 57.0 + 60.0 * i as f64));
        ctx.glyph_run(
            &font,
            PaintRef::from(BLACK).with_blend_mode(blend_mode),
            transform,
        )
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .hint(false)
        .fill_glyphs(glyphs.clone().into_iter())
        .unwrap();
    }
}

#[vello_test(width = 60, height = 12, glyph)]
fn glyphs_small(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 10_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello, world!", font_size);

    let transform = Affine::translate((0., f64::from(font_size)));
    ctx.glyph_run(&font, REBECCA_PURPLE, transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .hint(true)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 60, height = 12, glyph)]
fn glyphs_small_unhinted(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 10_f32;
    let (font, glyphs) = layout_glyphs_roboto("Hello, world!", font_size);

    let transform = Affine::translate((0., f64::from(font_size)));
    ctx.glyph_run(&font, REBECCA_PURPLE, transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .hint(false)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

/// A scene encoded once keeps its cached glyphs however often it is rendered.
#[vello_test(width = 300, height = 70)]
fn glyphs_cached_in_a_scene_rendered_many_times(ctx: &mut impl Renderer) {
    let font_size = 50.0;
    let (font, glyphs) = layout_glyphs_roboto("Hello, world!", font_size);

    let transform = Affine::translate((0., f64::from(font_size)));
    ctx.glyph_run(&font, REBECCA_PURPLE, transform)
        .font_size(font_size)
        .atlas_cache(true)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
    ctx.flush();
    // Twice as many renders as a glyph that no scene uses stays cached for.
    let config = glifo::GlyphCacheConfig::default();
    for _ in 0..2 * (config.max_entry_age + config.eviction_frequency) {
        ctx.render();
    }
}

// See `glyphs_transform_composition_rows_bitmap` for the GPU tolerance.
#[vello_test(
    width = 250,
    height = 70,
    glyph,
    cpu_u8_tolerance = 1,
    gpu_tolerance = 1
)]
fn glyphs_bitmap_noto(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 50_f32;
    let (font, glyphs) = layout_glyphs_noto_cbtf("✅👀🎉🤠", font_size);

    let transform = Affine::translate((0., f64::from(font_size)));
    ctx.glyph_run(&font, BLACK, transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

/// The glyphs should be placed exactly as in `glyphs_bitmap_noto`, but have red and blue
/// swapped.
#[vello_test(width = 250, height = 70, skip_gpu, glyph, cpu_u8_tolerance = 1)]
fn glyphs_bitmap_noto_provided(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 50_f32;
    let (font, glyphs) = layout_glyphs_noto_cbtf("✅👀🎉🤠", font_size);

    let transform = Affine::translate((0., f64::from(font_size)));
    ctx.glyph_run(&font, BLACK, transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .bitmap_provider(&red_blue_swapped_image)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

/// Decodes the PNG image of a bitmap glyph, with red and blue swapped so that tests can tell
/// it apart from one glifo decoded.
fn red_blue_swapped_image(request: &BitmapGlyphRequest<'_>) -> BitmapGlyphImage {
    let mut pixmap = Pixmap::from_png(Cursor::new(request.png_data)).unwrap();
    for pixel in pixmap.data_mut() {
        std::mem::swap(&mut pixel.r, &mut pixel.b);
    }
    BitmapGlyphImage::Ready(Arc::new(pixmap))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DrawMode {
    Fill,
    Stroke,
}

fn render_roboto_with_mode(
    ctx: &mut impl Renderer,
    font: &FontData,
    font_size: f32,
    glyphs: impl Iterator<Item = Glyph> + Clone,
    transform: Affine,
    mode: DrawMode,
) {
    let stroke = Stroke {
        width: 3.0,
        ..Stroke::default()
    };
    let builder = ctx
        .glyph_run(font, REBECCA_PURPLE, transform)
        .font_size(font_size);

    match mode {
        DrawMode::Fill => {
            builder.fill_glyphs(glyphs).unwrap();
        }
        DrawMode::Stroke => {
            builder.stroke_glyphs(&stroke, glyphs).unwrap();
        }
    }
}

#[vello_test(
    width = 250,
    height = 70,
    cpu_u8_tolerance = 1,
    gpu_tolerance = 2,
    glyph
)]
fn glyphs_colr_noto(ctx: &mut impl Renderer, enable_caching: bool) {
    render_colr_noto_with_transform(
        ctx,
        Affine::translate((0., 50.)),
        enable_caching,
        DrawMode::Fill,
    );
}

#[vello_test(
    width = 250,
    height = 70,
    cpu_u8_tolerance = 1,
    gpu_tolerance = 2,
    glyph
)]
fn glyphs_colr_noto_stroked(ctx: &mut impl Renderer, enable_caching: bool) {
    render_colr_noto_with_transform(
        ctx,
        Affine::translate((0., 50.)),
        enable_caching,
        DrawMode::Stroke,
    );
}

#[vello_test(width = 100, height = 100, glyph)]
fn glyphs_colr_noto_overflow_centered(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size = 150.0;
    let (font, mut glyphs) = layout_glyphs_noto_colr("✅", font_size);
    let glyph = glyphs.pop().unwrap();

    let centered_glyph = Glyph {
        id: glyph.id,
        x: -25.0,
        y: 125.0,
    };

    ctx.glyph_run(&font, BLACK, Affine::IDENTITY)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .hint(false)
        .fill_glyphs(iter::once(centered_glyph))
        .unwrap();
}

#[vello_test(
    width = 500,
    height = 140,
    cpu_u8_tolerance = 1,
    gpu_tolerance = 2,
    cpu_diff_pixels = 1,
    glyph
)]
fn glyphs_colr_noto_scaled_2x(ctx: &mut impl Renderer, enable_caching: bool) {
    render_colr_noto_with_transform(
        ctx,
        Affine::translate((0., 50.)).then_scale(2.0),
        enable_caching,
        DrawMode::Fill,
    );
}

#[vello_test(
    width = 125,
    height = 35,
    cpu_u8_tolerance = 1,
    gpu_tolerance = 2,
    glyph
)]
fn glyphs_colr_noto_scaled_half(ctx: &mut impl Renderer, enable_caching: bool) {
    render_colr_noto_with_transform(
        ctx,
        Affine::translate((0., 50.)).then_scale(0.5),
        enable_caching,
        DrawMode::Fill,
    );
}

#[vello_test(
    width = 350,
    height = 350,
    cpu_u8_tolerance = 3,
    gpu_tolerance = 2,
    glyph
)]
fn glyphs_colr_noto_rotated(ctx: &mut impl Renderer, enable_caching: bool) {
    render_colr_noto_with_transform(
        ctx,
        Affine::translate((175., 100.)) * Affine::rotate(FRAC_PI_4),
        enable_caching,
        DrawMode::Fill,
    );
}

#[vello_test(
    width = 600,
    height = 600,
    cpu_u8_tolerance = 2,
    gpu_tolerance = 2,
    glyph
)]
fn glyphs_colr_noto_rotated_scaled(ctx: &mut impl Renderer, enable_caching: bool) {
    render_colr_noto_with_transform(
        ctx,
        Affine::translate((300., 150.)) * Affine::rotate(FRAC_PI_4) * Affine::scale(2.0),
        enable_caching,
        DrawMode::Fill,
    );
}

#[vello_test(
    width = 250,
    height = 140,
    cpu_u8_tolerance = 1,
    gpu_tolerance = 2,
    glyph
)]
fn glyphs_colr_noto_scaled_non_uniform(ctx: &mut impl Renderer, enable_caching: bool) {
    render_colr_noto_with_transform(
        ctx,
        Affine::translate((0., 50.)) * Affine::scale_non_uniform(1.0, 2.0),
        enable_caching,
        DrawMode::Fill,
    );
}

#[vello_test(
    width = 300,
    height = 300,
    cpu_u8_tolerance = 2,
    gpu_tolerance = 1,
    glyph
)]
fn glyphs_colr_noto_rotated_scaled_non_uniform(ctx: &mut impl Renderer, enable_caching: bool) {
    render_colr_noto_with_transform(
        ctx,
        Affine::translate((150., 150.))
            * Affine::rotate(FRAC_PI_4)
            * Affine::scale_non_uniform(1.0, 2.0),
        enable_caching,
        DrawMode::Fill,
    );
}

#[vello_test(
    width = 50,
    height = 16,
    cpu_u8_tolerance = 1,
    gpu_tolerance = 2,
    glyph
)]
fn glyphs_colr_twemoji_edge_aliasing(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 12_f32;
    let (font, glyphs) = layout_glyphs_twemoji_colr("✅👀🎉🤠", font_size);

    let transform = Affine::translate((0., 13.));
    ctx.glyph_run(&font, BLACK, transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .hint(false)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

// See `glyphs_transform_composition_rows_bitmap` for the GPU tolerance.
#[vello_test(width = 250, height = 70, cpu_u8_tolerance = 1, gpu_tolerance = 1)]
fn glyphs_bitmap_noto_stroked(ctx: &mut impl Renderer) {
    let font_size: f32 = 50_f32;
    let (font, glyphs) = layout_glyphs_noto_cbtf("✅👀🎉🤠", font_size);

    let transform = Affine::translate((0., f64::from(font_size)));
    ctx.glyph_run(&font, BLACK, transform)
        .font_size(font_size)
        .stroke_glyphs(&default_stroke(), glyphs.into_iter())
        .unwrap();
}

#[cfg(target_os = "macos")]
#[vello_test(width = 200, height = 70, cpu_u8_tolerance = 2, glyph)]
fn glyphs_bitmap_apple(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size: f32 = 50_f32;
    let (font, glyphs) = layout_glyphs_apple_color_emoji("✅👀🎉🤠", font_size);

    let transform = Affine::translate((0., f64::from(font_size)));
    ctx.glyph_run(&font, BLACK, transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

#[vello_test(width = 288, height = 240, glyph)]
fn glyphs_bitmap_sbix_glyf(ctx: &mut impl Renderer, enable_caching: bool) {
    draw_sbix_grid(
        ctx,
        enable_caching,
        include_bytes!("../../assets/sbix/sbix.ttf"),
    );
}

#[vello_test(width = 288, height = 240, glyph)]
fn glyphs_bitmap_sbix_cff(ctx: &mut impl Renderer, enable_caching: bool) {
    draw_sbix_grid(
        ctx,
        enable_caching,
        include_bytes!("../../assets/sbix/sbix.otf"),
    );
}

/// The glyphs should be placed exactly as in `glyphs_bitmap_sbix_glyf`, but be orange instead
/// of blue, because the provided images have red and blue swapped.
#[vello_test(width = 288, height = 240, glyph)]
fn glyphs_bitmap_sbix_provided(ctx: &mut impl Renderer, enable_caching: bool) {
    draw_sbix_grid_with(
        ctx,
        enable_caching,
        include_bytes!("../../assets/sbix/sbix.ttf"),
        Some(&red_blue_swapped_image),
    );
}

/// Supplies an opaque blue image for the first PNG glyph of the sbix test font, and an opaque
/// red one for every other glyph.
fn solid_blue_or_red_image(request: &BitmapGlyphRequest<'_>) -> BitmapGlyphImage {
    let size = Pixmap::from_png(Cursor::new(request.png_data)).unwrap();
    let color = if request.key.glyph_id == 2 {
        [0, 0, 255, 255]
    } else {
        [255, 0, 0, 255]
    };
    let pixels = color.repeat(usize::from(size.width()) * usize::from(size.height()));
    BitmapGlyphImage::Ready(Arc::new(Pixmap::from_parts(
        pixels,
        size.width(),
        size.height(),
        PixelMetadata::default(),
    )))
}

/// Each blue rectangle must stay purely blue and each red one purely red, fading only into the
/// white background.
///
/// The glyph images are neighbors in the image atlas of the GPU renderer, and are drawn much
/// smaller than their pixel size at fractional positions. A partially covered pixel at the edge
/// of a glyph is then sampled several texels outside of the glyph's image, where the atlas holds
/// transparent padding and then the other color.
///
/// The glyphs are not cached in the glyph atlas, because the CPU renderer doesn't confine cached
/// glyphs to their atlas slot, so it can't provide the reference for them.
#[vello_test(width = 120, height = 64)]
fn glyphs_bitmap_downscaled_atlas_neighbors(ctx: &mut impl Renderer) {
    let font = FontData::new(
        Blob::new(Arc::new(include_bytes!("../../assets/sbix/sbix.ttf"))),
        0,
    );
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 120.0, 64.0), WHITE));

    let placements = [
        (3.0_f32, 4.3),
        (4.0, 14.25),
        (5.0, 26.1),
        (6.0, 40.4),
        (8.0, 56.2),
        (12.0, 76.35),
        (16.0, 98.15),
    ];
    for (font_size, x) in placements {
        for (id, baseline) in [(2, 30.3), (3, 61.6)] {
            ctx.glyph_run(&font, BLACK, Affine::translate((x, baseline)))
                .font_size(font_size)
                .hint(false)
                .bitmap_provider(&solid_blue_or_red_image)
                .fill_glyphs(iter::once(Glyph { id, x: 0.0, y: 0.0 }))
                .unwrap();
        }
    }
}

fn draw_sbix_grid(ctx: &mut impl Renderer, enable_caching: bool, font_data: &'static [u8]) {
    draw_sbix_grid_with(ctx, enable_caching, font_data, None);
}

fn draw_sbix_grid_with(
    ctx: &mut impl Renderer,
    enable_caching: bool,
    font_data: &'static [u8],
    bitmap_provider: Option<&dyn BitmapGlyphProvider>,
) {
    let font = FontData::new(Blob::new(Arc::new(font_data)), 0);

    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 288.0, 240.0), WHITE));
    let grid_color = Color::from_rgb8(219, 226, 237);
    for column in 0..=6 {
        let x = (f64::from(column) * 48.0).min(287.0);
        ctx.fill(FillDraw::new(Rect::new(x, 0.0, x + 1.0, 240.0), grid_color));
    }
    for row in 0..=5 {
        let y = (f64::from(row) * 48.0).min(239.0);
        ctx.fill(FillDraw::new(Rect::new(0.0, y, 288.0, y + 1.0), grid_color));
    }

    let glyphs = (0..28).map(|i| Glyph {
        id: i + 2,
        x: (i % 6) as f32 * 48.0 - 34.0,
        y: (i / 6) as f32 * 48.0 + 106.0,
    });
    let mut builder = ctx
        .glyph_run(&font, BLACK, Affine::IDENTITY)
        .font_size(64.0)
        .hint(false)
        .atlas_cache(enable_caching);
    if let Some(bitmap_provider) = bitmap_provider {
        builder = builder.bitmap_provider(bitmap_provider);
    }
    let _ = builder.fill_glyphs(glyphs);
}

// In case anything changes here, compare to https://chromium.googlesource.com/chromium/src/+/main/third_party/blink/web_tests/platform/linux/virtual/text-antialias/colrv1-expected.png
#[vello_test(width = 400, height = 960, gpu_tolerance = 1, diff_pixels = 55, glyph)]
fn glyphs_colr_test_glyphs(ctx: &mut impl Renderer, enable_caching: bool) {
    const TEST_FONT: &[u8] =
        include_bytes!("../../assets/colr_test_glyphs/test_glyphs-glyf_colr_1.ttf");
    let font = FontData::new(Blob::new(Arc::new(TEST_FONT)), 0);
    let num_glyphs = 221;

    let font_size = 40_f64;
    let cols = 10.0;

    let width = (font_size * cols) as u16;

    let mut cur_x = 0.0;
    let mut cur_y = font_size;

    let draw_glyphs = (0..num_glyphs).filter(|n| match n {
        // Those are not COLR glyphs.
        0..8 => false,
        161..=165 => false,
        170..=176 => false,
        _ => true,
    });

    for id in draw_glyphs {
        if cur_x >= width as f64 {
            cur_x = 0.0;
            cur_y += font_size;
        }

        let glyph_iter = iter::once(Glyph { id, x: 0.0, y: 0.0 });

        let transform = Affine::translate((cur_x, cur_y));
        ctx.glyph_run(&font, BLACK, transform)
            .font_size(font_size as f32)
            .atlas_cache(enable_caching)
            .fill_glyphs(glyph_iter)
            .unwrap();

        cur_x += font_size;
    }

    cur_y += font_size;

    for color in [BLUE, GREEN] {
        cur_x = 0.0;
        cur_y += font_size;

        for g in 148..=153 {
            let glyph_iter = iter::once(Glyph {
                id: g,
                x: 0.0,
                y: 0.0,
            });

            let transform = Affine::translate((cur_x, cur_y));
            ctx.glyph_run(&font, color, transform)
                .font_size(font_size as f32)
                .atlas_cache(enable_caching)
                .fill_glyphs(glyph_iter)
                .unwrap();

            cur_x += font_size;
        }
    }
}

/// Hinting is disabled to preserve transforms passed to `prepare_colr_glyph`.
fn render_colr_noto_with_transform(
    ctx: &mut impl Renderer,
    transform: Affine,
    enable_caching: bool,
    mode: DrawMode,
) {
    let font_size: f32 = 50_f32;
    let (font, glyphs) = layout_glyphs_noto_colr("✅👀🎉🤠", font_size);

    let run = ctx
        .glyph_run(&font, BLACK, transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .hint(false);

    if mode == DrawMode::Stroke {
        run.stroke_glyphs(&default_stroke(), glyphs.into_iter())
            .unwrap();
    } else {
        run.fill_glyphs(glyphs.into_iter()).unwrap();
    }
}

fn render_decorated_text(
    ctx: &mut impl Renderer,
    transform: Affine,
    text: &str,
    font_size: f32,
    enable_caching: bool,
    glyph_transform: Option<Affine>,
    offset: f32,
    size: f32,
    buffer: f32,
) {
    let (font, glyphs) = layout_glyphs_roboto(text, font_size);

    let mut fill_builder = ctx
        .glyph_run(&font, REBECCA_PURPLE, transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .hint(false);
    if let Some(gt) = glyph_transform {
        fill_builder = fill_builder.glyph_transform(gt);
    }
    fill_builder.fill_glyphs(glyphs.iter().copied()).unwrap();

    let x_end = glyphs.last().map_or(0.0, |g| g.x + font_size * 0.6);
    let mut deco_builder = ctx
        .glyph_run(&font, REBECCA_PURPLE, transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .hint(glyph_transform.is_none());
    if let Some(gt) = glyph_transform {
        deco_builder = deco_builder.glyph_transform(gt);
    }
    deco_builder.render_decoration(glyphs.into_iter(), 0.0..=x_end, 0.0, offset, size, buffer);
}

#[vello_test(width = 300, height = 180, glyph)]
fn glyphs_decoration_offset_values(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size = 30.0_f32;
    for (i, offset) in [-6.0_f32, -2.0, 0.0, 8.0, 15.0].iter().enumerate() {
        let y = 30.0 + (i as f64) * 32.0;
        let transform = Affine::translate((0., y));
        render_decorated_text(
            ctx,
            transform,
            "Happy joyful",
            font_size,
            enable_caching,
            None,
            *offset,
            1.5,
            1.5,
        );
    }
}

#[vello_test(width = 180, height = 180, glyph)]
fn glyphs_decoration_size_values(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size = 30.0_f32;
    for (i, size) in [0.5_f32, 1.0, 2.0, 4.0].iter().enumerate() {
        let y = 30.0 + (i as f64) * 38.0;
        let transform = Affine::translate((0., y));
        render_decorated_text(
            ctx,
            transform,
            "Happy joyful",
            font_size,
            enable_caching,
            None,
            -2.0,
            *size,
            1.5,
        );
    }
}

#[vello_test(width = 180, height = 70, glyph)]
fn glyphs_decoration_no_descenders(ctx: &mut impl Renderer, enable_caching: bool) {
    let transform = Affine::translate((0., 50.));
    render_decorated_text(
        ctx,
        transform,
        "HELLO",
        50.0,
        enable_caching,
        None,
        -2.0,
        2.0,
        1.5,
    );
}

#[vello_test(width = 100, height = 150, glyph, gpu_tolerance = 1)]
fn glyphs_decoration_transformed(ctx: &mut impl Renderer, enable_caching: bool) {
    let text = "Happy";
    let rows: [(Affine, f32, Option<Affine>, f64); 4] = [
        // Run-level scale absorbs into font_size and underline scaled.
        (Affine::scale(2.0), 12.0, None, 30.0),
        // Glyph-level scale (affects skip-ink outline transform)
        (Affine::IDENTITY, 10.0, Some(Affine::scale(1.2)), 40.0),
        // Y-flip (decoration should appear above the flipped text)
        (
            Affine::scale_non_uniform(1.0, -1.0) * Affine::translate((0.0, 20.0)),
            20.0,
            None,
            10.0,
        ),
        // Rotated text
        (Affine::rotate(FRAC_PI_4), 12.0, None, 40.0),
    ];

    let mut y = 30.0;
    for (run_transform, font_size, glyph_transform, buffer) in rows {
        let transform = Affine::translate((16.0, y)) * run_transform;
        render_decorated_text(
            ctx,
            transform,
            text,
            font_size,
            enable_caching,
            glyph_transform,
            -1.0,
            1.0,
            1.0,
        );
        y += buffer;
    }
}

#[vello_test(width = 110, height = 50, glyph)]
fn glyphs_decoration_vertical_offsets(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size = 40.0_f32;
    let baseline_y = 38.0_f32;
    let (font, mut glyphs) = layout_glyphs_roboto("ppxx", font_size);
    for (glyph, dy) in glyphs.iter_mut().zip([0.0, -15.0, 0.0, 5.0]) {
        glyph.y = baseline_y + dy;
    }

    let transform = Affine::translate((10.0, 0.0));
    ctx.glyph_run(&font, REBECCA_PURPLE, transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .hint(false)
        .fill_glyphs(glyphs.iter().copied())
        .unwrap();

    let x_end = glyphs.last().map_or(0.0, |g| g.x + font_size * 0.6);
    ctx.glyph_run(&font, REBECCA_PURPLE, transform)
        .font_size(font_size)
        .atlas_cache(enable_caching)
        .hint(false)
        .render_decoration(glyphs.into_iter(), 0.0..=x_end, baseline_y, -2.0, 2.0, 1.5);
}

/// The render whose cache maintenance first evicts a glyph that was cached before the first
/// render and not used by a scene encoded or rendered since.
fn first_evicting_render() -> u64 {
    let config = glifo::GlyphCacheConfig::default();
    (config.max_entry_age / config.eviction_frequency + 1) * config.eviction_frequency
}

fn fill_cached_glyphs(
    ctx: &mut impl Renderer,
    transform: Affine,
    font: &FontData,
    font_size: f32,
    glyphs: impl Iterator<Item = Glyph> + Clone,
) {
    ctx.glyph_run(font, REBECCA_PURPLE, transform)
        .font_size(font_size)
        .atlas_cache(true)
        .fill_glyphs(glyphs)
        .unwrap();
}

/// Glyphs cached into the atlas space of glyphs evicted by the previous render.
#[vello_test(width = 300, height = 70)]
fn glyphs_cached_into_evicted_space(ctx: &mut impl Renderer) {
    let font_size = 50.0;
    let (font, evicted) = layout_glyphs_roboto("Hello, world!", font_size);
    let (_, replacements) = layout_glyphs_roboto("Quick vibes", font_size);
    let transform = Affine::translate((0., f64::from(font_size)));

    fill_cached_glyphs(ctx, transform, &font, font_size, evicted.into_iter());
    ctx.flush();
    ctx.render();
    // Renders of an empty scene, the last of which evicts the glyphs.
    ctx.reset();
    for _ in 1..first_evicting_render() {
        ctx.render();
    }

    ctx.reset();
    fill_cached_glyphs(ctx, transform, &font, font_size, replacements.into_iter());
    ctx.flush();
    // This render writes the replacements into the atlas; the snapshot's render checks that they
    // are still there.
    ctx.render();
}

/// Like `glyphs_cached_into_evicted_space`, with the glyphs spread over several small atlas pages
/// and the evicted ones interleaved with glyphs that stay cached.
///
/// One f32 pixel may differ by a step: the replacements take the freed slots in the order the eviction
/// freed them, which is the glyph cache's hash order and changes with the font's blob id.
#[vello_test(width = 300, height = 100, cpu_diff_pixels = 1)]
fn glyphs_cached_into_evicted_space_on_several_pages(ctx: &mut impl Renderer) {
    ctx.set_glyph_atlas_config(AtlasConfig {
        atlas_size: (128, 64),
        ..AtlasConfig::default()
    });
    let font_size = 36.0;
    let (font, line) = layout_glyphs_roboto("ABCDEFGHIJKLM", font_size);
    let (_, replacements) = layout_glyphs_roboto("nopqrstuvwxyz", font_size);
    let kept = || line.iter().copied().step_by(2);
    let line_transform = Affine::translate((4., 40.));

    fill_cached_glyphs(ctx, line_transform, &font, font_size, line.iter().copied());
    ctx.flush();
    ctx.render();
    for _ in 1..first_evicting_render() {
        ctx.reset();
        fill_cached_glyphs(ctx, line_transform, &font, font_size, kept());
        ctx.flush();
        ctx.render();
    }

    ctx.reset();
    fill_cached_glyphs(ctx, line_transform, &font, font_size, kept());
    fill_cached_glyphs(
        ctx,
        Affine::translate((4., 85.)),
        &font,
        font_size,
        replacements.into_iter(),
    );
    ctx.flush();
    ctx.render();
}

/// With explicit maintenance, renders don't age the glyph caches, so a scene rendered once per
/// frame keeps its glyphs however many other scenes the frame renders.
#[vello_test(width = 300, height = 70)]
fn glyphs_explicit_maintenance(ctx: &mut impl Renderer) {
    ctx.set_glyph_maintenance(GlyphMaintenance::Explicit);
    let font_size = 50.0;
    let (font, glyphs) = layout_glyphs_roboto("Hello, world!", font_size);
    let transform = Affine::translate((0., f64::from(font_size)));

    fill_cached_glyphs(ctx, transform, &font, font_size, glyphs.into_iter());
    ctx.flush();
    ctx.render();
    assert!(
        ctx.snapshot()
            .data_as_u8_slice()
            .iter()
            .any(|&byte| byte != 255),
        "the first render draws the glyphs"
    );
    ctx.maintain_glyphs();
    // Frames that render the scene once, between enough renders of another scene to evict its
    // glyphs if every render ran a maintenance pass.
    for _ in 0..2 {
        for _ in 1..first_evicting_render() {
            ctx.render_empty_scene();
        }
        ctx.maintain_glyphs();
        ctx.render();
    }
}

/// Maintenance passes with no render in between don't evict glyphs that no render has written to
/// the atlas yet.
#[vello_test(width = 300, height = 70, cpu_u8_tolerance = 1, gpu_tolerance = 1)]
fn glyphs_explicit_maintenance_without_renders(ctx: &mut impl Renderer) {
    ctx.set_glyph_maintenance(GlyphMaintenance::Explicit);
    ctx.render();

    let font_size = 40.0;
    let (font, glyphs) = layout_glyphs_roboto("Hello", font_size);
    let (emoji_font, emoji) = layout_glyphs_noto_cbtf("✅", font_size);
    let transform = Affine::translate((0., 50.));
    // Cached by a scene that is never rendered.
    fill_cached_glyphs(ctx, transform, &font, font_size, glyphs.into_iter());
    fill_cached_glyphs(
        ctx,
        transform,
        &emoji_font,
        font_size,
        emoji.clone().into_iter(),
    );
    ctx.reset();
    for _ in 0..2 * first_evicting_render() {
        ctx.maintain_glyphs();
    }

    let (_, replacements) = layout_glyphs_roboto("Quick vibes", font_size);
    fill_cached_glyphs(ctx, transform, &font, font_size, replacements.into_iter());
    fill_cached_glyphs(
        ctx,
        Affine::translate((240., 50.)),
        &emoji_font,
        font_size,
        emoji.into_iter(),
    );
}

/// Explicit maintenance passes evict glyphs, and glyphs cached into their space draw as they do
/// on an empty atlas.
#[vello_test(width = 300, height = 70)]
fn glyphs_explicit_maintenance_reuses_evicted_space(ctx: &mut impl Renderer) {
    ctx.set_glyph_maintenance(GlyphMaintenance::Explicit);
    let font_size = 50.0;
    let (font, evicted) = layout_glyphs_roboto("Hello, world!", font_size);
    let (_, replacements) = layout_glyphs_roboto("Quick vibes", font_size);
    let transform = Affine::translate((0., f64::from(font_size)));

    fill_cached_glyphs(ctx, transform, &font, font_size, evicted.into_iter());
    ctx.flush();
    ctx.render();
    ctx.maintain_glyphs();
    ctx.reset();
    for _ in 1..first_evicting_render() {
        ctx.render();
        ctx.maintain_glyphs();
    }

    fill_cached_glyphs(ctx, transform, &font, font_size, replacements.into_iter());
}

/// With explicit maintenance, a frame can render several scenes that cache new glyphs, with no
/// maintenance pass in between.
#[vello_test(width = 300, height = 70)]
fn glyphs_explicit_maintenance_several_renders_per_frame(ctx: &mut impl Renderer) {
    ctx.set_glyph_maintenance(GlyphMaintenance::Explicit);
    let font_size = 50.0;
    let (font, first) = layout_glyphs_roboto("Hello, world!", font_size);
    let (_, second) = layout_glyphs_roboto("Quick vibes", font_size);
    let transform = Affine::translate((0., f64::from(font_size)));

    fill_cached_glyphs(ctx, transform, &font, font_size, first.into_iter());
    ctx.flush();
    ctx.render();

    ctx.reset();
    fill_cached_glyphs(ctx, transform, &font, font_size, second.into_iter());
}
