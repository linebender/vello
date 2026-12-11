// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use crate::renderer::Renderer;
use crate::util::layout_glyphs_roboto;
use smallvec::smallvec;
use vello_common::color::DynamicColor;
use vello_common::color::palette::css::{BLACK, LIME, RED, YELLOW};
use vello_common::draw::{FillDraw, Layer, MaskRef};
use vello_common::kurbo::{Affine, Point, Rect};
use vello_common::mask::Mask;
use vello_common::peniko::{ColorStop, ColorStops, Gradient};
use vello_cpu::peniko::LinearGradientPosition;
use vello_cpu::{Level, RenderSettings};
use vello_cpu::{Pixmap, RenderContext};
use vello_dev_macros::vello_test;

pub(crate) fn example_mask(alpha_mask: bool) -> Mask {
    let mut mask_pix = Pixmap::new(100, 100);
    // TODO: Would be nice to take the settings from the current test context.
    let settings = RenderSettings {
        level: Level::baseline(),
        num_threads: 0,
    };
    let mut mask_ctx = RenderContext::new_with(100, 100, settings);
    let mut resources = vello_cpu::Resources::new();

    let grad = Gradient {
        kind: LinearGradientPosition {
            start: Point::new(10.0, 0.0),
            end: Point::new(90.0, 0.0),
        }
        .into(),
        stops: ColorStops(smallvec![
            ColorStop {
                offset: 0.0,
                color: DynamicColor::from_alpha_color(RED),
            },
            ColorStop {
                offset: 0.5,
                color: DynamicColor::from_alpha_color(YELLOW.with_alpha(0.5)),
            },
            ColorStop {
                offset: 1.0,
                color: DynamicColor::from_alpha_color(LIME.with_alpha(0.0)),
            },
        ]),
        ..Default::default()
    };

    mask_ctx.fill(FillDraw::new(Rect::new(10.0, 10.0, 90.0, 90.0), &grad));
    mask_ctx.render(&mut mask_pix, &mut resources);

    if alpha_mask {
        Mask::new_alpha(&mask_pix)
    } else {
        Mask::new_luminance(&mask_pix)
    }
}

/// The pixels that `example_mask` paints, as an 80x80 mask.
fn cropped_example_mask(alpha_mask: bool) -> Mask {
    let mask = example_mask(alpha_mask);
    let mut data = Vec::with_capacity(80 * 80);

    for y in 10..90 {
        for x in 10..90 {
            data.push(mask.sample(x, y));
        }
    }

    Mask::from_parts(data, 80, 80)
}

fn mask(ctx: &mut impl Renderer, alpha_mask: bool) {
    let mask = example_mask(alpha_mask);

    ctx.fill(FillDraw::new(Rect::new(10.0, 10.0, 90.0, 90.0), BLACK));
    ctx.push_mask_layer(&mask);
    ctx.fill(FillDraw::new(Rect::new(10.0, 10.0, 90.0, 90.0), RED));
    ctx.pop_layer();
}

#[vello_test]
fn mask_alpha(ctx: &mut impl Renderer) {
    mask(ctx, true);
}

#[vello_test]
fn mask_luminance(ctx: &mut impl Renderer) {
    mask(ctx, false);
}

#[vello_test(skip_gpu)]
fn mask_non_isolated(ctx: &mut impl Renderer) {
    let mask = example_mask(false);

    ctx.fill(FillDraw::new(Rect::new(10.0, 10.0, 90.0, 90.0), BLACK));
    ctx.fill(FillDraw::new(Rect::new(10.0, 10.0, 90.0, 90.0), RED).with_mask(&mask));
}

fn mask_offset(ctx: &mut impl Renderer, non_isolated: bool, x: i32, y: i32) {
    let mask = cropped_example_mask(false);
    let mask = MaskRef::new(&mask).with_offset(x, y);
    let rect = Rect::new(0.0, 0.0, 100.0, 100.0);

    ctx.fill(FillDraw::new(rect, BLACK));

    if non_isolated {
        ctx.fill(FillDraw::new(rect, RED).with_mask(mask));
    } else {
        ctx.push_layer(Layer::default().with_mask(mask), Affine::IDENTITY);
        ctx.fill(FillDraw::new(rect, RED));
        ctx.pop_layer();
    }
}

/// The mask extends past the bottom-right corner.
#[vello_test]
fn mask_offset_layer(ctx: &mut impl Renderer) {
    mask_offset(ctx, false, 40, 40);
}

#[vello_test(skip_gpu)]
fn mask_offset_non_isolated(ctx: &mut impl Renderer) {
    mask_offset(ctx, true, 40, 40);
}

/// The mask extends past the top-left corner.
#[vello_test]
fn mask_offset_negative_layer(ctx: &mut impl Renderer) {
    mask_offset(ctx, false, -25, -31);
}

#[vello_test(skip_gpu)]
fn mask_offset_negative_non_isolated(ctx: &mut impl Renderer) {
    mask_offset(ctx, true, -25, -31);
}

/// The mask ends before every edge, and starts and ends in the middle of a strip.
#[vello_test]
fn mask_offset_inside_layer(ctx: &mut impl Renderer) {
    mask_offset(ctx, false, 7, 13);
}

#[vello_test(skip_gpu)]
fn mask_offset_inside_non_isolated(ctx: &mut impl Renderer) {
    mask_offset(ctx, true, 7, 13);
}

/// The mask starts in the middle of the text, so its first letter isn't painted.
#[vello_test(glyph)]
fn mask_offset_glyphs(ctx: &mut impl Renderer, enable_caching: bool) {
    let font_size = 36.0;
    let (font, glyphs) = layout_glyphs_roboto("Mask", font_size);
    let mask = cropped_example_mask(true);

    ctx.glyph_run_with_mask(
        &font,
        BLACK,
        Affine::translate((4.0, 60.0)),
        MaskRef::new(&mask).with_offset(30, 20),
    )
    .font_size(font_size)
    .atlas_cache(enable_caching)
    .fill_glyphs(glyphs.into_iter())
    .unwrap();
}
