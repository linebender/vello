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

#[cfg(all(not(target_arch = "wasm32"), feature = "wgpu"))]
#[test]
fn filter_shader_has_color_matrix_pass_with_its_feature() {
    let filter = vello_gpu_shaders::wgsl::FILTER;
    // Minified shaders name the pass by its value, unminified ones by its constant.
    let has_pass = filter.contains("case 13u") || filter.contains("case PASS_COLOR_MATRIX");
    assert_eq!(
        has_pass,
        cfg!(feature = "filter_color_matrix"),
        "the filter shader's color matrix pass doesn't follow `filter_color_matrix`"
    );
}

// Built without a backend, this crate is usually part of a workspace build, where `vello_tests`
// turns on every shader feature of `vello_gpu`; `run.sh` builds it on its own with a backend.
#[cfg(all(
    not(target_arch = "wasm32"),
    feature = "wgpu",
    not(feature = "filter_color_matrix")
))]
mod filter_color_matrix_disabled {
    use std::sync::Arc;

    use vello_common::draw::Layer;
    use vello_common::filter_effects::{Filter, FilterGraph, FilterPrimitive, matrices};
    use vello_common::kurbo::Affine;
    use vello_gpu::Scene;

    /// A chain with the color matrix neither first nor last.
    fn color_matrix_chain() -> Filter {
        let mut graph = FilterGraph::new();
        graph.add(FilterPrimitive::Offset { dx: 1.0, dy: 0.0 }, None);
        graph.add(
            FilterPrimitive::ColorMatrix {
                matrix: matrices::SEPIA,
            },
            None,
        );
        graph.add(FilterPrimitive::Offset { dx: 0.0, dy: 1.0 }, None);
        Filter {
            graph: Arc::new(graph),
        }
    }

    #[test]
    #[should_panic(expected = "color matrix filters require the `filter_color_matrix` feature")]
    fn push_layer_panics() {
        Scene::new(8, 8).push_layer(
            Layer::default().with_filter(color_matrix_chain()),
            Affine::IDENTITY,
        );
    }
}
