// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests for scissor rects.

use crate::renderer::{CpuRenderer, GpuRenderer, Renderer};
use crate::util::{circular_star, get_ctx};
use vello_common::color::palette::css::{
    BLUE, DARK_GREEN, REBECCA_PURPLE, ROYAL_BLUE, TOMATO, YELLOW,
};
use vello_common::filter_effects::{EdgeMode, Filter, FilterPrimitive};
use vello_common::kurbo::{Point, Rect, Shape};
use vello_common::peniko::{BlendMode, Compose, Mix};
use vello_common::pixmap::Pixmap;
use vello_cpu::RenderMode;
use vello_dev_macros::vello_test;

const WIDTH: u16 = 128;
const HEIGHT: u16 = 128;

const REGIONS: [Rect; 3] = [
    Rect::new(10.0, 34.0, 52.0, 70.0),
    Rect::new(54.0, 22.0, 96.0, 60.0),
    Rect::new(40.0, 72.0, 118.0, 110.0),
];

fn draw_filters(ctx: &mut impl Renderer) {
    ctx.set_paint(DARK_GREEN);
    ctx.fill_rect(&Rect::new(0.0, 60.0, 128.0, 64.0));

    ctx.push_filter_layer(Filter::from_primitive(FilterPrimitive::gaussian_blur(
        4.0,
        EdgeMode::None,
    )));
    ctx.set_paint(REBECCA_PURPLE);
    ctx.fill_path(&circular_star(Point::new(52.0, 48.0), 5, 12.0, 30.0));
    ctx.pop_layer();

    ctx.push_filter_layer(Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: 12.0,
        dy: 10.0,
        std_deviation: 2.0,
        color: TOMATO,
        edge_mode: EdgeMode::None,
    }));
    ctx.set_paint(ROYAL_BLUE);
    ctx.fill_rect(&Rect::new(62.0, 6.0, 90.0, 30.0));
    ctx.pop_layer();

    ctx.push_filter_layer(Filter::from_primitive(FilterPrimitive::Offset {
        dx: 14.0,
        dy: 6.0,
    }));
    ctx.push_filter_layer(Filter::from_primitive(FilterPrimitive::gaussian_blur(
        2.0,
        EdgeMode::None,
    )));
    ctx.set_paint(TOMATO);
    ctx.fill_path(&Rect::new(20.0, 74.0, 60.0, 100.0).to_path(0.1));
    ctx.pop_layer();
    ctx.pop_layer();
}

fn draw_in_scissors(ctx: &mut impl Renderer) {
    for region in REGIONS {
        ctx.set_scissor_rect(Some(region));
        draw_filters(ctx);
    }
    ctx.set_scissor_rect(None);
}

fn draw_in_clip_rects(ctx: &mut impl Renderer) {
    for region in REGIONS {
        ctx.push_clip_rect(&region);
        draw_filters(ctx);
        ctx.pop_clip();
    }
}

#[vello_test(skip_multithreaded, width = 128, height = 128, gpu_tolerance = 2)]
fn scissor_filters_in_disjoint_regions(ctx: &mut impl Renderer) {
    draw_in_scissors(ctx);
}

#[vello_test]
fn scissor_snaps_outwards(ctx: &mut impl Renderer) {
    ctx.set_scissor_rect(Some(Rect::new(20.4, 20.6, 79.5, 79.2)));
    ctx.set_paint(REBECCA_PURPLE);
    ctx.fill_path(&circular_star(Point::new(50.0, 50.0), 5, 20.0, 45.0));
}

#[vello_test]
fn scissor_with_destructive_blend_layer(ctx: &mut impl Renderer) {
    ctx.set_paint(YELLOW);
    ctx.fill_rect(&Rect::new(0.0, 0.0, 100.0, 100.0));

    ctx.set_scissor_rect(Some(Rect::new(20.0, 20.0, 80.0, 80.0)));
    ctx.push_blend_layer(BlendMode::new(Mix::Normal, Compose::SrcIn));
    ctx.set_paint(BLUE);
    ctx.fill_rect(&Rect::new(35.0, 35.0, 65.0, 65.0));
    ctx.pop_layer();
}

#[test]
#[should_panic(expected = "the scissor rect can only be set without active layers or clips")]
fn scissor_inside_layer_panics() {
    let mut ctx = render_ctx::<CpuRenderer>();
    ctx.push_opacity_layer(0.5);
    ctx.set_scissor_rect(Some(Rect::new(0.0, 0.0, 10.0, 10.0)));
}

#[test]
#[should_panic(expected = "the scissor rect can only be set without active layers or clips")]
fn scissor_with_active_clip_panics() {
    let mut ctx = render_ctx::<CpuRenderer>();
    ctx.push_clip_rect(&Rect::new(0.0, 0.0, 50.0, 50.0));
    ctx.set_scissor_rect(Some(Rect::new(0.0, 0.0, 10.0, 10.0)));
}

fn render_ctx<R: Renderer>() -> R {
    get_ctx::<R>(
        WIDTH,
        HEIGHT,
        false,
        0,
        "baseline",
        RenderMode::OptimizeSpeed,
    )
}

fn render<R: Renderer>(draw: impl FnOnce(&mut R)) -> Pixmap {
    let mut ctx = render_ctx::<R>();
    draw(&mut ctx);
    ctx.flush();
    ctx.render();
    ctx.snapshot()
}

fn max_channel_diff_in(a: &Pixmap, b: &Pixmap, area: impl Fn(u16, u16) -> bool) -> u8 {
    let mut max = 0;
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            if !area(x, y) {
                continue;
            }
            let (a, b) = (a.sample(x, y), b.sample(x, y));
            let diff = [
                a.r.abs_diff(b.r),
                a.g.abs_diff(b.g),
                a.b.abs_diff(b.b),
                a.a.abs_diff(b.a),
            ];
            max = max.max(diff.into_iter().max().unwrap());
        }
    }
    max
}

fn in_regions(x: u16, y: u16) -> bool {
    let center = Point::new(f64::from(x) + 0.5, f64::from(y) + 0.5);
    REGIONS.iter().any(|region| region.contains(center))
}

// Filter layers whose contents are bounded differently can deviate by one, because the blur's
// downsampling depends on the size of the filter layer.
const TOLERANCE: u8 = 1;

fn assert_scissors_match_full_scene<R: Renderer>() {
    let scissored = render::<R>(draw_in_scissors);
    let full = render::<R>(draw_filters);
    let blank = render::<R>(|_| {});

    let outside = max_channel_diff_in(&scissored, &blank, |x, y| !in_regions(x, y));
    assert_eq!(outside, 0, "scissored output reaches outside the regions");

    let inside = max_channel_diff_in(&scissored, &full, in_regions);
    assert!(
        inside <= TOLERANCE,
        "scissored output deviates from the full scene by {inside}"
    );

    let clip_rects = render::<R>(draw_in_clip_rects);
    let clip_rects_inside = max_channel_diff_in(&clip_rects, &full, in_regions);
    assert!(
        clip_rects_inside > 32,
        "clip rects only deviate from the full scene by {clip_rects_inside}"
    );
}

#[test]
fn scissor_matches_full_scene_cpu() {
    assert_scissors_match_full_scene::<CpuRenderer>();
}

#[test]
fn scissor_matches_full_scene_gpu() {
    assert_scissors_match_full_scene::<GpuRenderer>();
}
