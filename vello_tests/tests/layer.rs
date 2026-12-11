// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use crate::mask::example_mask;
use crate::renderer::{Layer, Renderer};
use crate::util::crossed_line_star;
use vello_common::color::palette::css::{BLUE, RED};
use vello_common::draw::FillDraw;
use vello_common::kurbo::{Affine, Rect};
use vello_common::peniko::{BlendMode, Compose, Mix};
use vello_dev_macros::vello_test;

#[vello_test(cpu_u8_tolerance = 1)]
fn layer_multiple_properties_1(ctx: &mut impl Renderer) {
    let mask = example_mask(true);
    let star = crossed_line_star();

    ctx.fill(FillDraw::new(Rect::new(10.0, 10.0, 90.0, 90.0), BLUE));
    ctx.push_layer(
        Layer::default()
            .with_clip(&star)
            .with_blend_mode(BlendMode::new(Mix::Lighten, Compose::SrcOver))
            .with_opacity(0.78)
            .with_mask(&mask),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(Rect::new(10.0, 10.0, 90.0, 90.0), RED));
    ctx.pop_layer();
}
