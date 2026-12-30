// Copyright 2024 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests to validate our snapshot testing ability

use scenes::SimpleText;
use vello::{
    AaConfig, RenderParams, Scene,
    kurbo::{Affine, Circle, Rect},
    peniko::{Brush, Fill, Gradient, color::palette},
};
use vello_research_tests::{
    SnapshotDirectory, TestParams, render_passes, smoke_snapshot_test_sync, snapshot_test_image,
};

fn filled_square(use_cpu: bool) {
    let mut scene = Scene::new();
    scene.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        &Brush::Solid(palette::css::BLUE),
        None,
        &Rect::from_center_size((10., 10.), (6., 6.)),
    );
    let params = TestParams {
        use_cpu,
        ..TestParams::new("filled_square", 20, 20)
    };
    smoke_snapshot_test_sync(scene, &params)
        .unwrap()
        .assert_mean_less_than(0.01);
}

fn filled_circle(use_cpu: bool) {
    let mut scene = Scene::new();
    scene.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        &Brush::Solid(palette::css::BLUE),
        None,
        &Circle::new((10., 10.), 7.),
    );
    let params = TestParams {
        use_cpu,
        ..TestParams::new("filled_circle", 20, 20)
    };
    smoke_snapshot_test_sync(scene, &params)
        .unwrap()
        .assert_mean_less_than(0.01);
}

fn two_emoji(use_cpu: bool) {
    let mut scene = Scene::new();
    let mut text = SimpleText::new();
    text.add_colr_emoji_run(
        &mut scene,
        24.,
        Affine::translate((0., 24.)),
        None,
        Fill::NonZero,
        "🤠",
    );
    text.add_bitmap_emoji_run(
        &mut scene,
        24.,
        Affine::translate((30., 24.)),
        None,
        Fill::NonZero,
        "🤠",
    );
    let params = TestParams {
        use_cpu,
        ..TestParams::new("two_emoji", 60, 30)
    };
    smoke_snapshot_test_sync(scene, &params)
        .unwrap()
        .assert_mean_less_than(0.01);
}

fn glyph_gradient_brush_transform(use_cpu: bool) {
    let mut scene = Scene::new();
    let mut text = SimpleText::new();
    // The gradient starts to the right of the text. Without a brush transform,
    // pad extension clamps the whole run to red; with the transform below, the
    // gradient is translated over the glyphs and becomes visibly red-lime-blue.
    let gradient = Gradient::new_linear((200.0, 0.0), (320.0, 0.0)).with_stops([
        palette::css::RED,
        palette::css::LIME,
        palette::css::BLUE,
    ]);

    text.add_run(
        &mut scene,
        None,
        40.0,
        &gradient,
        Affine::translate((8.0, 38.0)),
        None,
        None,
        Fill::NonZero,
        "GRAD",
    );
    text.add_run(
        &mut scene,
        None,
        40.0,
        &gradient,
        Affine::translate((8.0, 82.0)),
        None,
        Some(Affine::translate((-200.0, 0.0))),
        Fill::NonZero,
        "GRAD",
    );

    let params = TestParams {
        use_cpu,
        ..TestParams::new("glyph_gradient_brush_transform", 150, 92)
    };
    smoke_snapshot_test_sync(scene, &params)
        .unwrap()
        .assert_mean_less_than(0.01);
}

fn render_offset(use_cpu: bool) {
    let params = |base_color, width, height, offset| RenderParams {
        base_color,
        width,
        height,
        offset,
        antialiasing_method: AaConfig::Area,
    };

    let mut base = Scene::new();
    base.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        palette::css::GOLD,
        None,
        &Circle::new((40.0, 30.0), 22.0),
    );

    let mut damage = Scene::new();
    damage.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        palette::css::INDIGO,
        None,
        &Circle::new((15.0, 12.0), 9.0),
    );

    let mut corner = Scene::new();
    corner.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        palette::css::LIME,
        None,
        &Circle::new((12.0, 10.0), 8.0),
    );

    let image = pollster::block_on(render_passes(
        80,
        60,
        AaConfig::Area,
        use_cpu,
        &[
            (&base, params(palette::css::NAVY, 80, 60, (0, 0))),
            (&damage, params(palette::css::WHITE, 30, 24, (25, 18))),
            (&corner, params(palette::css::ORANGE, 24, 20, (-10, -8))),
            (&corner, params(palette::css::ORANGE, 24, 20, (66, 48))),
        ],
    ))
    .unwrap();

    let test_params = TestParams {
        use_cpu,
        ..TestParams::new("render_offset", 80, 60)
    };
    snapshot_test_image(image, &test_params, SnapshotDirectory::Smoke)
        .unwrap()
        .assert_mean_less_than(0.01);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn filled_square_gpu() {
    filled_square(false);
}

#[test]
// The fine shader still requires a GPU, and so we still get a wgpu device
// skip this for now
#[cfg_attr(skip_gpu_tests, ignore)]
fn filled_square_cpu() {
    filled_square(true);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn filled_circle_gpu() {
    filled_circle(false);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn filled_circle_cpu() {
    filled_circle(true);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn two_emoji_gpu() {
    two_emoji(false);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn two_emoji_cpu() {
    two_emoji(true);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn glyph_gradient_brush_transform_gpu() {
    glyph_gradient_brush_transform(false);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn glyph_gradient_brush_transform_cpu() {
    glyph_gradient_brush_transform(true);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn render_offset_gpu() {
    render_offset(false);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn render_offset_cpu() {
    render_offset(true);
}
