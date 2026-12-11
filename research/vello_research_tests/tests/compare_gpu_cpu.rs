// Copyright 2024 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests which ensure that the GPU and CPU renderers give the same results across
//! a range of our test scenes.
//!
//! The long-term intention is for our CPU renderer to provide an independent implementation
//! (currently `fine` is shared), so that this can be a robust first-line of defence.
//!
//! This type of test is useful, as it avoids committing large snapshots to the repository, which are
//! not handled very well by git.

use scenes::{ExampleScene, test_scenes};
use vello::{
    Scene,
    kurbo::{Affine, BezPath, Rect, Stroke},
    peniko::{Color, Fill, Gradient},
};
use vello_research_tests::{TestParams, compare_gpu_cpu_sync, encode_test_scene};

/// Make sure the CPU and GPU renderers match on the test scenes
fn compare_test_scene(test_scene: ExampleScene, mut params: TestParams) {
    let scene = encode_test_scene(test_scene, &mut params);
    compare_gpu_cpu_sync(scene, params)
        .unwrap()
        .assert_mean_less_than(0.01);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn compare_splash() {
    let test_scene = test_scenes::splash_with_tiger();
    let params = TestParams::new("compare_splash", 600, 600);

    compare_test_scene(test_scene, params);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn compare_funky_paths() {
    let test_scene = test_scenes::funky_paths();
    let params = TestParams::new("compare_funky_paths", 600, 600);

    compare_test_scene(test_scene, params);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn compare_stroke_styles() {
    let test_scene = test_scenes::stroke_styles();
    let params = TestParams::new("compare_stroke_styles", 1200, 850);

    compare_test_scene(test_scene, params);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn compare_stroke_styles_non_uniform() {
    let test_scene = test_scenes::stroke_styles_non_uniform();
    let params = TestParams::new("compare_stroke_styles_non_uniform", 1200, 850);

    compare_test_scene(test_scene, params);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn compare_stroke_styles_skew() {
    let test_scene = test_scenes::stroke_styles_skew();
    let params = TestParams::new("compare_stroke_styles_skew", 1200, 850);
    compare_test_scene(test_scene, params);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn compare_tricky_strokes() {
    let test_scene = test_scenes::tricky_strokes();
    let params = TestParams::new("compare_tricky_strokes", 1200, 850);
    compare_test_scene(test_scene, params);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn compare_fill_types() {
    let test_scene = test_scenes::fill_types();
    let params = TestParams::new("compare_fill_types", 1400, 700);
    compare_test_scene(test_scene, params);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn compare_deep_blend() {
    let test_scene = test_scenes::deep_blend();
    assert_eq!(test_scene.config.name, "deep_blend");
    let params = TestParams::new("compare_deep_blend", 150, 150);
    compare_test_scene(test_scene, params);
}

#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn compare_blurred_rounded_rect() {
    let test_scene = test_scenes::blurred_rounded_rect();
    assert_eq!(test_scene.config.name, "blurred_rounded_rect");
    let params = TestParams::new("compare_blurred_rounded_rect", 1200, 1200);
    compare_test_scene(test_scene, params);
}

#[test]
#[ignore = "This test takes a long time."]
#[cfg_attr(skip_gpu_tests, ignore)]
fn compare_large_bin_count() {
    let test_scene = test_scenes::funky_paths();
    let params = TestParams::new("compare_large_bin_count", 8192, 2304);
    compare_test_scene(test_scene, params);
}

/// Make sure no pixel of `scene` differs by more than a few levels between the CPU and GPU
/// renderers.
///
/// Fine rasterization runs on the GPU in both cases, so when the CPU shaders compute the same
/// inputs to it as the GPU shaders, the images only differ by floating-point rounding, which
/// varies between GPUs and drivers. Unlike the mean in [`compare_test_scene`], this catches
/// differences confined to a few pixels.
fn assert_cpu_matches_gpu_closely(scene: Scene, params: TestParams) {
    const TOLERANCE: u8 = 16;
    let comparison = compare_gpu_cpu_sync(scene, params).unwrap();
    let cpu = comparison.cpu_rendered.data.data();
    let gpu = comparison.gpu_rendered.data.data();
    let differences = cpu
        .as_chunks::<4>()
        .0
        .iter()
        .zip(gpu.as_chunks::<4>().0)
        .map(|(cpu, gpu)| cpu.iter().zip(gpu).map(|(c, g)| c.abs_diff(*g)).max());
    let (mut over, mut max) = (0, 0);
    for difference in differences.flatten() {
        over += usize::from(difference > TOLERANCE);
        max = max.max(difference);
    }
    assert_eq!(
        over, 0,
        "{over} pixels differ by more than {TOLERANCE} between CPU and GPU (by up to {max})"
    );
}

fn fill_with_gradient(gradient: Gradient, brush_transform: Option<Affine>) -> Scene {
    let mut scene = Scene::new();
    let gradient = gradient.with_stops([Color::from_rgb8(255, 0, 0), Color::from_rgb8(0, 0, 255)]);
    scene.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        &gradient,
        brush_transform,
        &Rect::new(0., 0., 256., 256.),
    );
    scene
}

/// Equal centers make `draw_leaf` nudge the start center by `GRADIENT_EPSILON` in gradient space.
/// Scaling a tiny gradient up turns that into a shift of a fraction of a pixel, and the narrow ramp
/// turns the shift into a large change in color.
#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn compare_radial_gradient_concentric() {
    let scene = fill_with_gradient(
        Gradient::new_two_point_radial((0.128, 0.128), 0.064, (0.128, 0.128), 0.065),
        Some(Affine::scale(1000.)),
    );
    let params = TestParams::new("compare_radial_gradient_concentric", 256, 256);
    assert_cpu_matches_gpu_closely(scene, params);
}

/// The radii differ by exactly `GRADIENT_EPSILON`, which should draw a strip gradient.
#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn compare_radial_gradient_strip_epsilon() {
    let scene = fill_with_gradient(
        Gradient::new_two_point_radial((64., 128.), 0., (192., 128.), 1. / 4096.),
        None,
    );
    let params = TestParams::new("compare_radial_gradient_strip_epsilon", 256, 256);
    assert_cpu_matches_gpu_closely(scene, params);
}

/// The first control handle is short (2e-4), but long enough to be used as the start tangent.
#[test]
#[cfg_attr(skip_gpu_tests, ignore)]
fn compare_stroke_short_handle() {
    let mut scene = Scene::new();
    let mut path = BezPath::new();
    path.move_to((40., 40.));
    path.curve_to((40.0002, 40.), (40., 200.), (200., 200.));
    scene.stroke(
        &Stroke::new(30.),
        Affine::IDENTITY,
        Color::from_rgb8(255, 255, 255),
        None,
        &path,
    );
    let params = TestParams::new("compare_stroke_short_handle", 256, 256);
    assert_cpu_matches_gpu_closely(scene, params);
}
