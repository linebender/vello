// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use crate::renderer::Renderer;
use smallvec::smallvec;
use vello_common::color::DynamicColor;
use vello_common::color::palette::css::{BLACK, LIME, RED, YELLOW};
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
        aliasing_threshold: None,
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

    mask_ctx.fill_rect(
        &Rect::new(10.0, 10.0, 90.0, 90.0),
        grad,
        Affine::IDENTITY,
        None,
    );
    mask_ctx.render(&mut mask_pix, &mut resources);

    if alpha_mask {
        Mask::new_alpha(&mask_pix)
    } else {
        Mask::new_luminance(&mask_pix)
    }
}

fn mask(ctx: &mut impl Renderer, alpha_mask: bool) {
    let mask = example_mask(alpha_mask);

    ctx.fill_rect(&Rect::new(10.0, 10.0, 90.0, 90.0), BLACK, Affine::IDENTITY);
    ctx.push_mask_layer(mask);
    ctx.fill_rect(&Rect::new(10.0, 10.0, 90.0, 90.0), RED, Affine::IDENTITY);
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

    ctx.fill_rect(&Rect::new(10.0, 10.0, 90.0, 90.0), BLACK, Affine::IDENTITY);
    ctx.fill_rect_with_mask(
        &Rect::new(10.0, 10.0, 90.0, 90.0),
        RED,
        Affine::IDENTITY,
        &mask,
    );
}
