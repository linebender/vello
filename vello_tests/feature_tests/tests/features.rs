// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Compare the common probe scene and images in the image atlas under the selected shader feature
//! combination.

#[cfg(any(not(target_arch = "wasm32"), feature = "webgl"))]
mod support;

#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn feature_tests_probe_reference() {
    let elements = support::elements();
    let actual = support::render_cpu(&elements);
    support::check_snapshot(actual, support::PROBE_REFERENCE, "cpu_reference", 1, true);
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wgpu"))]
#[test]
fn feature_tests_probe_wgpu() {
    let elements = support::elements();
    let actual = support::wgpu::render(&elements);
    support::check_snapshot(actual, support::PROBE_REFERENCE, "wgpu", 3, false);
}

#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
#[wasm_bindgen_test::wasm_bindgen_test]
fn feature_tests_probe_webgl() {
    let elements = support::elements();
    let actual = support::webgl::render(&elements);
    support::check_snapshot(actual, support::PROBE_REFERENCE, "webgl", 3, false);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn feature_tests_atlas_images_reference() {
    let actual = support::render_cpu_atlas_images();
    support::check_snapshot(
        actual,
        support::ATLAS_IMAGES_REFERENCE,
        "cpu_reference",
        1,
        true,
    );
}

#[cfg(all(not(target_arch = "wasm32"), feature = "wgpu"))]
#[test]
fn feature_tests_atlas_images_wgpu() {
    let actual = support::wgpu::render_atlas_images();
    support::check_snapshot(actual, support::ATLAS_IMAGES_REFERENCE, "wgpu", 3, false);
}

#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
#[wasm_bindgen_test::wasm_bindgen_test]
fn feature_tests_atlas_images_webgl() {
    let actual = support::webgl::render_atlas_images();
    support::check_snapshot(actual, support::ATLAS_IMAGES_REFERENCE, "webgl", 3, false);
}
