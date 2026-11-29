// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests for rendering a scene at an offset into the target.

use crate::load_image;
use crate::renderer::{Layer, Renderer};
use crate::util::{crossed_line_star, stops_green_blue};
use vello_common::color::palette::css::{
    BLUE, FUCHSIA, LIME, REBECCA_PURPLE, RED, ROYAL_BLUE, TOMATO, YELLOW,
};
use vello_common::color::{AlphaColor, Srgb};
use vello_common::draw::FillDraw;
use vello_common::filter_effects::{EdgeMode, Filter, FilterPrimitive};
use vello_common::kurbo::{Affine, Circle, Point, Rect, Shape};
use vello_common::paint::{Image, Paint};
use vello_common::peniko::{
    BlendMode, Compose, Extend, Gradient, ImageQuality, ImageSampler, LinearGradientPosition, Mix,
};
use vello_dev_macros::vello_test;
use vello_gpu::{ClearSettings, RectU16, TargetInit};

const OFFSET: (i32, i32) = (-11, -5);
const CLEAR_RECTS: &[RectU16] = &[
    RectU16::new(6, 6, 32, 32),
    RectU16::new(56, 10, 90, 44),
    RectU16::new(22, 58, 66, 92),
];

fn fill_circle(ctx: &mut impl Renderer) {
    ctx.fill(FillDraw::new(
        &Circle::new((50.0, 50.0), 45.0).to_path(0.1),
        LIME,
    ));
}

fn fill_target(ctx: &mut impl Renderer, color: AlphaColor<Srgb>) {
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 100.0, 100.0), color));
    ctx.flush();
    ctx.render();
    ctx.reset();
}

#[vello_test]
fn offset_overflowing_shape_stays_clipped(ctx: &mut impl Renderer) {
    ctx.set_offset((50, 50));
    ctx.fill(FillDraw::new(
        &Circle::new((0.0, 0.0), 45.0).to_path(0.1),
        LIME,
    ));
}

#[vello_test]
fn offset_gradient(ctx: &mut impl Renderer) {
    ctx.set_offset((-49, -51));
    let paint = Gradient {
        kind: LinearGradientPosition {
            start: Point::new(20.0, 20.0),
            end: Point::new(80.0, 20.0),
        }
        .into(),
        stops: stops_green_blue(),
        ..Default::default()
    };
    ctx.fill(FillDraw::new(Rect::new(20.0, 20.0, 80.0, 80.0), &paint));
}

#[vello_test]
fn offset_image(ctx: &mut impl Renderer) {
    ctx.set_offset((-49, -51));
    let image = ctx.get_image_source(load_image!("color_grid_16x16"));
    let paint = Paint::from(Image {
        image,
        sampler: ImageSampler {
            x_extend: Extend::Pad,
            y_extend: Extend::Pad,
            quality: ImageQuality::Low,
            alpha: 1.0,
        },
    })
    .with_transform(Affine::translate((20.0, 20.0)) * Affine::scale(3.75));
    ctx.fill(FillDraw::new(Rect::new(20.0, 20.0, 80.0, 80.0), &paint));
}

fn fill_clipped_star(ctx: &mut impl Renderer, offset: (i32, i32)) {
    ctx.set_offset(offset);
    ctx.push_clip_layer(&crossed_line_star(), Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(0.0, 0.0, 100.0, 100.0),
        REBECCA_PURPLE,
    ));
    ctx.pop_layer();
}

#[vello_test(webgl_texture)]
fn offset_up_left(ctx: &mut impl Renderer) {
    fill_clipped_star(ctx, (-49, -51));
}

#[vello_test(webgl_texture)]
fn offset_up_right(ctx: &mut impl Renderer) {
    fill_clipped_star(ctx, (49, -51));
}

#[vello_test(webgl_texture)]
fn offset_down_left(ctx: &mut impl Renderer) {
    fill_clipped_star(ctx, (-49, 51));
}

#[vello_test(webgl_texture)]
fn offset_down_right(ctx: &mut impl Renderer) {
    fill_clipped_star(ctx, (49, 51));
}

#[vello_test(skip_multithreaded, gpu_tolerance = 2)]
fn offset_filter_drop_shadow(ctx: &mut impl Renderer) {
    ctx.set_offset(OFFSET);
    ctx.push_filter_layer(
        Filter::from_primitive(FilterPrimitive::DropShadow {
            dx: -20.0,
            dy: -20.0,
            std_deviation: 3.0,
            color: TOMATO,
            edge_mode: EdgeMode::None,
        }),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(Rect::new(20.0, 20.0, 60.0, 60.0), ROYAL_BLUE));
    ctx.pop_layer();
}

#[vello_test(transparent, gpu_tolerance = 2)]
fn offset_clear_viewport(ctx: &mut impl Renderer) {
    ctx.set_target_init(TargetInit::Clear(ClearSettings::Viewport {
        color: AlphaColor::from_rgba8(18, 52, 86, 120),
    }));
    ctx.set_offset(OFFSET);
    let center = (50.0 - f64::from(OFFSET.0), 50.0 - f64::from(OFFSET.1));
    ctx.fill(FillDraw::new(&Circle::new(center, 35.0).to_path(0.1), LIME));
}

#[vello_test(transparent)]
fn offset_outside_target(ctx: &mut impl Renderer) {
    ctx.set_target_init(TargetInit::Clear(ClearSettings::Viewport {
        color: AlphaColor::from_rgba8(18, 52, 86, 120),
    }));
    ctx.set_offset((100, 0));
    fill_circle(ctx);
}

#[vello_test(skip_webgl)]
fn offset_clear_rects(ctx: &mut impl Renderer) {
    fill_target(ctx, BLUE);
    ctx.set_target_init(TargetInit::Clear(ClearSettings::Rects {
        color: AlphaColor::TRANSPARENT,
        rects: CLEAR_RECTS,
    }));
    ctx.set_offset(OFFSET);
}

#[vello_test(skip_webgl)]
fn offset_src_over_isolates_root_blend(ctx: &mut impl Renderer) {
    for (color, quadrant) in [
        (RED, Rect::new(0.0, 0.0, 50.0, 50.0)),
        (YELLOW, Rect::new(50.0, 0.0, 100.0, 50.0)),
        (LIME, Rect::new(0.0, 50.0, 50.0, 100.0)),
        (FUCHSIA, Rect::new(50.0, 50.0, 100.0, 100.0)),
    ] {
        ctx.fill(FillDraw::new(quadrant, color));
    }
    ctx.flush();
    ctx.render();
    ctx.reset();

    ctx.set_target_init(TargetInit::SrcOver);
    ctx.set_offset(OFFSET);

    let center = (50.0 - f64::from(OFFSET.0), 50.0 - f64::from(OFFSET.1));
    ctx.fill(FillDraw::new(
        Rect::from_center_size(center, (60.0, 60.0)),
        BLUE,
    ));
    let hole = Circle::new(center, 25.0).to_path(0.1);
    ctx.push_layer(
        Layer::default()
            .with_clip(&hole)
            .with_blend_mode(BlendMode::new(Mix::Normal, Compose::Clear)),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(&hole, BLUE));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn offset_destructive_filter_layer_outside_target(ctx: &mut impl Renderer) {
    ctx.set_offset((-50, 0));
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 100.0, 100.0), BLUE));
    ctx.push_layer(
        Layer::default()
            .with_blend_mode(BlendMode::new(Mix::Normal, Compose::Copy))
            .with_filter(Filter::from_primitive(FilterPrimitive::gaussian_blur(
                2.0,
                EdgeMode::None,
            ))),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(Rect::new(5.0, 5.0, 25.0, 25.0), RED));
    ctx.pop_layer();
}

/// A path and a blur in a 99x99 scene that continue past its right and bottom edges.
fn fill_past_scene_edges(ctx: &mut impl Renderer) {
    ctx.fill(FillDraw::new(
        &Circle::new((90.0, 50.0), 20.0).to_path(0.1),
        LIME,
    ));
    ctx.push_filter_layer(
        Filter::from_primitive(FilterPrimitive::gaussian_blur(3.0, EdgeMode::None)),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(
        Rect::new(20.0, 85.0, 60.0, 105.0),
        ROYAL_BLUE,
    ));
    ctx.pop_layer();
}

/// The scene's right and bottom edges lie inside the target, at a size that is not a multiple of
/// the tile size, and content continues past them.
#[vello_test(width = 99, height = 99, skip_multithreaded, gpu_tolerance = 2)]
fn offset_scene_edges_inside_target(ctx: &mut impl Renderer) {
    ctx.set_offset((-11, -5));
    fill_past_scene_edges(ctx);
}

/// Of the scene, only the part of its last tile column past its right edge lies inside the target.
#[vello_test(width = 99, height = 99, skip_multithreaded, gpu_tolerance = 2)]
fn offset_scene_only_tile_band_visible(ctx: &mut impl Renderer) {
    ctx.set_offset((-99, 0));
    fill_past_scene_edges(ctx);
}
