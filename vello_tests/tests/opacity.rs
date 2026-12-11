// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use crate::renderer::Renderer;
use vello_common::color::palette::css::{BLUE, GREEN, REBECCA_PURPLE, RED, YELLOW};
use vello_common::draw::FillDraw;
use vello_common::kurbo::{Circle, Rect, Shape};
use vello_dev_macros::vello_test;

#[vello_test]
fn opacity_on_layer(ctx: &mut impl Renderer) {
    ctx.push_opacity_layer(0.27);

    for e in [(35.0, 35.0, RED), (65.0, 35.0, GREEN), (50.0, 65.0, BLUE)] {
        let circle = Circle::new((e.0, e.1), 30.0);
        ctx.fill(FillDraw::new(&circle.to_path(0.1), e.2));
    }

    ctx.pop_layer();
}

#[vello_test(webgl_texture)]
fn opacity_nested_on_layer(ctx: &mut impl Renderer) {
    ctx.fill(FillDraw::new(
        Rect::new(10.0, 10.0, 90.0, 90.0),
        REBECCA_PURPLE,
    ));
    ctx.push_opacity_layer(0.5);
    ctx.fill(FillDraw::new(Rect::new(25.0, 25.0, 75.0, 75.0), YELLOW));
    ctx.push_opacity_layer(0.5);
    ctx.fill(FillDraw::new(Rect::new(40.0, 40.0, 60.0, 60.0), GREEN));
    ctx.pop_layer();
    ctx.pop_layer();
}
