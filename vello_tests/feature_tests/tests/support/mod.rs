// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use glifo::{Glyph, GlyphRunBackend, GlyphRunBuilder};
use std::sync::Arc;
use vello_common::kurbo::{Affine, Rect};
use vello_common::paint::{Image, ImageSource};
use vello_common::peniko::{Blob, Extend, FontData, ImageQuality, ImageSampler};
use vello_common::pixmap::Pixmap;
use vello_common::probe::{self, ProbeFeature, ProbeRenderer};
#[cfg(not(target_arch = "wasm32"))]
use vello_common::{filter_effects::Filter, kurbo::BezPath, paint::PaintType, peniko::BlendMode};

#[cfg(all(target_arch = "wasm32", feature = "webgl"))]
pub(crate) mod webgl;
#[cfg(all(not(target_arch = "wasm32"), feature = "wgpu"))]
pub(crate) mod wgpu;

pub(crate) fn elements() -> Vec<ProbeFeature> {
    let mut universal = Vec::new();
    let mut optional = Vec::new();
    for &feature in probe::ALL_PROBE_ELEMENTS {
        let enabled = match feature {
            ProbeFeature::BlurredRoundedRect => Some(cfg!(feature = "blurred_rounded_rect")),
            ProbeFeature::ImageBicubic => Some(cfg!(feature = "full_image_support")),
            ProbeFeature::SweepGradient => Some(cfg!(feature = "gradient_sweep")),
            _ => None,
        };
        match enabled {
            None => universal.push(feature),
            Some(true) => optional.push(feature),
            Some(false) => (),
        }
    }
    universal.extend(optional);
    universal
}

pub(crate) const PROBE_REFERENCE: &str = env!("PROBE_SNAPSHOT_NAME");
/// Bitmap glyphs and pad-extended pixmaps, which the GPU renderers sample from their image
/// atlas, don't depend on optional shader features, so all combinations share a reference.
pub(crate) const ATLAS_IMAGES_REFERENCE: &str = "feature_tests_atlas_images";

pub(crate) const ATLAS_IMAGES_CANVAS_SIZE: (u16, u16) = (288, 64);

/// Draw the probe image as a pixmap, in the middle of rectangles that its edge colors must fill.
///
/// The draws cover bilinear and nearest-neighbor sampling, and opacity.
pub(crate) fn draw_pixmap_images(renderer: &mut impl ProbeRenderer) {
    let pixmap = Arc::new(probe::probe_image_pixmap());
    let draws = [
        (196.0, ImageQuality::Medium, 1.0, Affine::scale(5.5)),
        (
            244.0,
            ImageQuality::Low,
            0.5,
            Affine::rotate(0.3) * Affine::scale(3.25),
        ),
    ];

    renderer.set_transform(Affine::IDENTITY);
    for (x, quality, alpha, paint_transform) in draws {
        renderer.set_paint(
            Image {
                image: ImageSource::Pixmap(Arc::clone(&pixmap)),
                sampler: ImageSampler {
                    x_extend: Extend::Pad,
                    y_extend: Extend::Pad,
                    quality,
                    alpha,
                },
            }
            .into(),
        );
        renderer.set_paint_transform(Affine::translate((x + 9.3, 21.6)) * paint_transform);
        renderer.fill_rect(&Rect::new(x, 4.0, x + 40.0, 60.0));
    }
    renderer.reset_paint_transform();
}

pub(crate) fn bitmap_glyph_font() -> FontData {
    let data: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assets/sbix/sbix.ttf"
    ));
    FontData::new(Blob::new(Arc::new(data)), 0)
}

/// Runs of PNG glyphs from `bitmap_glyph_font` with the transform to draw each with.
///
/// The placements cover integer offsets, fractional offsets, and a rotated downscale.
pub(crate) fn bitmap_glyph_runs() -> [(Affine, Vec<Glyph>); 2] {
    let glyph = |id, x, y| Glyph { id, x, y };
    [
        (
            Affine::IDENTITY,
            vec![glyph(2, -26.0, 114.0), glyph(3, 30.5, 114.25)],
        ),
        (
            Affine::translate((136.0, 4.0)) * Affine::rotate(0.3) * Affine::scale(0.75),
            vec![glyph(4, -34.0, 106.0)],
        ),
    ]
}

/// Fill a run of `bitmap_glyph_runs` without the glyph atlas cache.
pub(crate) fn fill_bitmap_glyphs<'a, B: GlyphRunBackend<'a>>(
    run: GlyphRunBuilder<'a, B>,
    glyphs: Vec<Glyph>,
) {
    run.font_size(64.0)
        .hint(false)
        .atlas_cache(false)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
}

pub(crate) fn check_snapshot(
    actual: Pixmap,
    reference_name: &str,
    backend: &str,
    threshold: u8,
    is_reference: bool,
) {
    let run_name = format!("{reference_name}_{backend}");
    #[cfg(not(target_arch = "wasm32"))]
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    vello_test_support::Snapshot {
        reference_name,
        run_name: &run_name,
        threshold,
        diff_pixels: 0,
        is_reference,
        #[cfg(not(target_arch = "wasm32"))]
        snapshots_dir: &root.join("../snapshots"),
        #[cfg(not(target_arch = "wasm32"))]
        diffs_dir: &root.join("../diffs"),
        #[cfg(target_arch = "wasm32")]
        reference_png: reference_png(reference_name),
    }
    .check(&actual.into_png().unwrap());
}

#[cfg(target_arch = "wasm32")]
fn reference_png(reference_name: &str) -> &'static [u8] {
    match reference_name {
        PROBE_REFERENCE => include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../snapshots/",
            env!("PROBE_SNAPSHOT_NAME"),
            ".png"
        )),
        ATLAS_IMAGES_REFERENCE => include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../snapshots/feature_tests_atlas_images.png"
        )),
        _ => panic!("unknown reference `{reference_name}`"),
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct CpuProbeContext<'a>(&'a mut vello_cpu::RenderContext);

#[cfg(not(target_arch = "wasm32"))]
impl ProbeRenderer for CpuProbeContext<'_> {
    fn set_transform(&mut self, transform: Affine) {
        self.0.set_transform(transform);
    }

    fn set_paint(&mut self, paint: PaintType) {
        self.0.set_paint(paint);
    }

    fn fill_path(&mut self, path: &BezPath) {
        self.0.fill_path(path);
    }

    fn fill_rect(&mut self, rect: &Rect) {
        self.0.fill_rect(rect);
    }

    fn fill_blurred_rounded_rect(&mut self, rect: &Rect, radius: f32, std_dev: f32) {
        self.0.fill_blurred_rounded_rect(rect, radius, std_dev);
    }

    fn push_layer(&mut self, blend_mode: Option<BlendMode>, opacity: Option<f32>) {
        self.0.push_layer(None, blend_mode, opacity, None, None);
    }

    fn push_filter_layer(&mut self, filter: Filter) {
        self.0.push_filter_layer(filter);
    }

    fn pop_layer(&mut self) {
        self.0.pop_layer();
    }

    fn set_paint_transform(&mut self, paint_transform: Affine) {
        self.0.set_paint_transform(paint_transform);
    }

    fn reset_paint_transform(&mut self) {
        self.0.reset_paint_transform();
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn render_cpu(elements: &[ProbeFeature]) -> Pixmap {
    let (width, height) = probe::canvas_size(elements);
    render_cpu_with(width, height, |ctx, _| {
        probe::draw_scene(
            &mut CpuProbeContext(ctx),
            ImageSource::Pixmap(Arc::new(probe::probe_image_pixmap())),
            elements,
        );
    })
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn render_cpu_atlas_images() -> Pixmap {
    let (width, height) = ATLAS_IMAGES_CANVAS_SIZE;
    let font = bitmap_glyph_font();
    render_cpu_with(width, height, |ctx, resources| {
        draw_pixmap_images(&mut CpuProbeContext(ctx));
        for (transform, glyphs) in bitmap_glyph_runs() {
            ctx.set_transform(transform);
            fill_bitmap_glyphs(ctx.glyph_run(resources, &font), glyphs);
        }
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn render_cpu_with(
    width: u16,
    height: u16,
    draw: impl FnOnce(&mut vello_cpu::RenderContext, &mut vello_cpu::Resources),
) -> Pixmap {
    use vello_common::{TargetInit, color::palette::css};
    use vello_cpu::{
        Level, RasterizerSettings, RenderContext, RenderMode, RenderSettings, Resources,
    };

    let mut ctx = RenderContext::new_with(
        width,
        height,
        RenderSettings {
            level: Level::baseline(),
            num_threads: 0,
        },
    );
    let mut resources = Resources::new();

    draw(&mut ctx, &mut resources);
    ctx.flush();

    let mut pixmap = Pixmap::new(width, height);

    ctx.render_with(
        &mut pixmap,
        &mut resources,
        RasterizerSettings {
            render_mode: RenderMode::OptimizeQuality,
            target_init: TargetInit::Clear(css::WHITE),
            ..Default::default()
        },
    );
    pixmap
}
