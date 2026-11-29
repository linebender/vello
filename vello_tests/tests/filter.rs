// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests demonstrating the filter effects API usage.

use crate::load_image;
use crate::util::{circular_star, filter_chain, stops_blue_green_red_yellow};
use crate::{
    renderer::{Layer, Renderer},
    util::layout_glyphs_roboto,
};
use vello_common::color::AlphaColor;
use vello_common::color::palette::css::{
    BLACK, DEEP_PINK, DIM_GRAY, LIME, PURPLE, REBECCA_PURPLE, ROYAL_BLUE, SEA_GREEN, TOMATO,
    TRANSPARENT, VIOLET,
};
use vello_common::draw::{FillDraw, StrokeDraw};
use vello_common::filter_effects::{EdgeMode, Filter, FilterPrimitive, matrices};
use vello_common::kurbo::{Affine, BezPath, Circle, Point, Rect, Shape, Stroke, Vec2};
use vello_common::paint::{Image, Paint};
use vello_common::peniko::{
    BlendMode, Compose, Extend, Gradient, ImageQuality, ImageSampler, LinearGradientPosition, Mix,
};
use vello_cpu::color::palette::css::{BLUE, GREEN, RED, YELLOW};
use vello_cpu::kurbo::Dashes;
use vello_dev_macros::vello_test;

// TODO: Update this test to use non-wide tile dimensions.
#[vello_test(skip_multithreaded, width = 256, height = 40)]
fn filter_flood(ctx: &mut impl Renderer) {
    let filter_flood = Filter::from_primitive(FilterPrimitive::Flood { color: TOMATO });

    ctx.push_filter_layer(filter_flood, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(0.0, 8.0, 256.0, 32.0),
        REBECCA_PURPLE,
    ));
    ctx.pop_layer();
}

/// Test flood filter filling a star shape with solid color using a mask.
///
/// Note: SVG-compliant flood would use `feComposite` with `operator="in"`, which requires
/// implementing the composite primitive and filter subregions.
#[vello_test(skip_multithreaded)]
fn filter_flood_star(ctx: &mut impl Renderer) {
    let filter_flood = Filter::from_primitive(FilterPrimitive::Flood { color: TOMATO });
    let star_path = circular_star(Point::new(50.0, 50.0), 5, 20.0, 40.0);

    // Apply flood filter with clip to fill only the star area.
    // We are purposefully first pushing a clip path and then rendering the filter layer instead
    // of combining the both, because doing both at the same time is a special case which we are
    // not trying to test here.
    ctx.push_clip_layer(&star_path, Affine::IDENTITY);
    ctx.push_filter_layer(filter_flood, Affine::IDENTITY);
    ctx.fill(FillDraw::new(&star_path, REBECCA_PURPLE));
    ctx.pop_layer();
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn filter_flood_transparent_paint(ctx: &mut impl Renderer) {
    let filter_flood = Filter::from_primitive(FilterPrimitive::Flood { color: TOMATO });
    let rect = Rect::new(8.0, 8.0, 48.0, 92.0);

    ctx.push_clip_layer(&rect.to_path(0.1), Affine::IDENTITY);
    ctx.push_filter_layer(filter_flood, Affine::IDENTITY);
    ctx.fill(FillDraw::new(rect, TRANSPARENT));
    ctx.pop_layer();
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn filter_offset_simple(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::Offset { dx: 15.0, dy: 15.0 });
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 70.0, 70.0), RED));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, transparent, width = 24, height = 16)]
fn filter_offset_rounds_half_away_from_zero(ctx: &mut impl Renderer) {
    for (x, y, shift) in [
        (4.0, 4.0, -0.5),
        (14.0, 4.0, 0.5),
        (4.0, 12.0, -1.5),
        (14.0, 12.0, 1.5),
    ] {
        let rect = Rect::new(x, y, x + 1.0, y + 1.0);
        ctx.push_filter_layer(
            Filter::from_primitive(FilterPrimitive::Offset {
                dx: shift,
                dy: shift,
            }),
            Affine::IDENTITY,
        );
        ctx.fill(FillDraw::new(rect, RED));
        ctx.pop_layer();

        ctx.push_filter_layer(
            Filter::from_primitive(FilterPrimitive::DropShadow {
                dx: shift,
                dy: shift,
                std_deviation: 0.0,
                color: BLUE,
                edge_mode: EdgeMode::None,
            }),
            Affine::IDENTITY,
        );
        ctx.fill(FillDraw::new(rect + Vec2::new(4.0, 0.0), GREEN));
        ctx.pop_layer();
    }
}

#[vello_test(skip_multithreaded)]
fn filter_offset_vertical_only(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::Offset { dx: 0.0, dy: 10.0 });
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(10.0, 0.0, 90.0, 80.0), RED));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn filter_offset_horizontal_only(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::Offset { dx: 10.0, dy: 0.0 });
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(0.0, 10.0, 80.0, 90.0), RED));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn filter_offset_flipped(ctx: &mut impl Renderer) {
    let transform = Affine::translate((100.0, 100.0)) * Affine::scale(-1.0);
    let filter = Filter::from_primitive(FilterPrimitive::Offset { dx: 0.0, dy: 10.0 });
    ctx.push_filter_layer(filter, transform);
    ctx.fill(FillDraw::new(Rect::new(10.0, 0.0, 90.0, 80.0), RED).with_transform(transform));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn filter_offset_no_offset(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::Offset { dx: 0.0, dy: 0.0 });
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(15.0, 15.0, 85.0, 85.0), RED));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, cpu_u8_tolerance = 1)]
fn filter_clip_layer_correctly_culls_strips_vertical(ctx: &mut impl Renderer) {
    filter_clip_layer_correctly_culls_strips(
        ctx,
        Rect::new(10.0, 0.0, 90.0, 4.0),
        Rect::new(10.0, 44.0, 90.0, 48.0),
        Rect::new(10.0, 52.0, 90.0, 56.0),
    );
}

#[vello_test(skip_multithreaded, cpu_u8_tolerance = 1)]
fn filter_clip_layer_correctly_culls_strips_horizontal(ctx: &mut impl Renderer) {
    filter_clip_layer_correctly_culls_strips(
        ctx,
        Rect::new(0.0, 10.0, 4.0, 90.0),
        Rect::new(56.0, 10.0, 60.0, 90.0),
        Rect::new(40.0, 10.0, 44.0, 90.0),
    );
}

fn filter_clip_layer_correctly_culls_strips(
    ctx: &mut impl Renderer,
    offscreen_clip: Rect,
    visible_rect: Rect,
    control_rect: Rect,
) {
    let filter = Filter::from_primitive(FilterPrimitive::Offset { dx: 0.0, dy: 0.0 });

    let mut path = BezPath::new();
    path.extend(offscreen_clip.to_path(0.1));
    path.extend(visible_rect.to_path(0.1));

    ctx.push_filter_layer(filter.clone(), Affine::IDENTITY);
    ctx.push_layer(
        Layer::default().with_clip(&path).with_opacity(0.5),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(visible_rect, RED));
    ctx.pop_layer();
    ctx.pop_layer();

    let control_clip = control_rect.to_path(0.1);
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.push_layer(
        Layer::default().with_clip(&control_clip).with_opacity(0.5),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(control_rect, RED));
    ctx.pop_layer();
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn filter_offset_nested(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::Offset { dx: 10.0, dy: 10.0 });
    ctx.push_filter_layer(filter.clone(), Affine::IDENTITY);
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(5.0, 5.0, 55.0, 55.0), RED));
    ctx.pop_layer();
    ctx.pop_layer();
}

fn color_matrix_scene(ctx: &mut impl Renderer, matrix: [f32; 20], translucent: impl Shape) {
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 120.0, 80.0), DIM_GRAY));
    ctx.push_filter_layer(
        Filter::from_primitive(FilterPrimitive::ColorMatrix { matrix }),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(Rect::new(10.0, 10.0, 55.0, 35.0), RED));
    ctx.fill(FillDraw::new(Rect::new(65.0, 10.0, 110.0, 35.0), GREEN));
    ctx.fill(FillDraw::new(Rect::new(10.0, 45.0, 55.0, 70.0), BLUE));
    ctx.fill(FillDraw::new(
        &translucent.to_path(0.1),
        AlphaColor::from_rgba8(60, 120, 240, 128),
    ));
    ctx.pop_layer();
}

/// A matrix that only mixes the color channels, which `vello_cpu` applies to premultiplied colors.
#[vello_test(skip_multithreaded, width = 120, height = 80)]
fn filter_color_matrix_sepia(ctx: &mut impl Renderer) {
    color_matrix_scene(ctx, matrices::SEPIA, Circle::new((87.5, 57.5), 13.0));
}

#[vello_test(skip_multithreaded, width = 120, height = 80)]
fn filter_color_matrix_alpha_to_black(ctx: &mut impl Renderer) {
    color_matrix_scene(
        ctx,
        matrices::ALPHA_TO_BLACK,
        Circle::new((87.5, 57.5), 13.0),
    );
}

/// Every coefficient is distinct, so a mix-up of the matrix layout shows, and the alpha offset
/// also paints the transparent parts of the layer.
#[vello_test(skip_multithreaded, width = 120, height = 80)]
fn filter_color_matrix_all_coefficients(ctx: &mut impl Renderer) {
    color_matrix_scene(
        ctx,
        [
            0.9, 0.12, -0.2, 0.05, 0.15, //
            -0.3, 0.8, 0.22, 0.14, -0.07, //
            0.25, -0.11, 0.7, -0.18, 0.35, //
            0.08, 0.04, -0.06, 0.78, 0.1,
        ],
        // Not a circle: unpremultiplying its faint anti-aliased edges differs a lot between backends.
        Rect::new(65.0, 45.0, 110.0, 70.0),
    );
}

#[vello_test(skip_multithreaded)]
fn filter_color_matrix_transparent_paint(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::ColorMatrix {
        matrix: [
            0.0, 0.0, 0.0, 0.0, 1.0, //
            0.0, 0.0, 0.0, 0.0, 0.39, //
            0.0, 0.0, 0.0, 0.0, 0.28, //
            0.0, 0.0, 0.0, 0.0, 0.8,
        ],
    });
    let left = Rect::new(8.0, 8.0, 48.0, 92.0);
    let right = Rect::new(52.0, 8.0, 92.0, 92.0);

    ctx.push_clip_layer(&left.to_path(0.1), Affine::IDENTITY);
    ctx.push_filter_layer(filter.clone(), Affine::IDENTITY);
    ctx.fill(FillDraw::new(left, TRANSPARENT));
    ctx.pop_layer();
    ctx.pop_layer();

    ctx.push_clip_layer(&right.to_path(0.1), Affine::IDENTITY);
    ctx.push_layer(Layer::default().with_filter(filter), Affine::IDENTITY);
    ctx.fill(FillDraw::new(right, TRANSPARENT));
    ctx.pop_layer();
    ctx.pop_layer();
}

/// Test Gaussian blur with small radius (`std_deviation` = 2.0, no decimation).
/// Uses direct separable convolution at full resolution.
#[vello_test(skip_multithreaded, webgl_texture)]
fn filter_gaussian_blur_no_decimation(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(2.0, EdgeMode::None));
    let rect = Rect::new(20.0, 20.0, 80.0, 80.0).to_path(0.1);

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect, REBECCA_PURPLE));
    ctx.pop_layer();
}

/// Test Gaussian blur with larger radius (`std_deviation` = 4.0, uses decimation).
/// Uses multi-scale downsampling for performance.
#[vello_test(skip_multithreaded, gpu_tolerance = 2)]
fn filter_gaussian_blur_with_decimation(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(4.0, EdgeMode::None));
    let rect = Rect::new(20.0, 20.0, 80.0, 80.0).to_path(0.1);

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect, REBECCA_PURPLE));
    ctx.pop_layer();
}

fn fill_gradient_rect_40(ctx: &mut impl Renderer) {
    let rect = Rect::new(30.0, 30.0, 70.0, 70.0);
    let gradient = Gradient {
        kind: LinearGradientPosition {
            start: Point::new(30.0, 30.0),
            end: Point::new(70.0, 30.0),
        }
        .into(),
        stops: stops_blue_green_red_yellow(),
        ..Default::default()
    };

    ctx.fill(FillDraw::new(rect, &gradient));
}

/// A blur along the x-axis only (`std_deviation_y` = 0): the rectangle's top and
/// bottom edges stay sharp.
#[vello_test(skip_multithreaded, gpu_tolerance = 2)]
fn filter_gaussian_blur_horizontal(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::GaussianBlur {
        std_deviation_x: 4.0,
        std_deviation_y: 0.0,
        edge_mode: EdgeMode::None,
    });
    let rect = Rect::new(20.0, 20.0, 80.0, 80.0).to_path(0.1);

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect, REBECCA_PURPLE));
    ctx.pop_layer();
}

/// A blur along the y-axis only (`std_deviation_x` = 0): the rectangle's left and
/// right edges stay sharp.
#[vello_test(skip_multithreaded, gpu_tolerance = 2)]
fn filter_gaussian_blur_vertical(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::GaussianBlur {
        std_deviation_x: 0.0,
        std_deviation_y: 4.0,
        edge_mode: EdgeMode::None,
    });
    let rect = Rect::new(20.0, 20.0, 80.0, 80.0).to_path(0.1);

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect, REBECCA_PURPLE));
    ctx.pop_layer();
}

/// Different deviations per axis, where only the x-axis decimates (σx = 6 takes two
/// levels, σy = 1.5 none).
#[vello_test(skip_multithreaded, gpu_tolerance = 2)]
fn filter_gaussian_blur_anisotropic(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::GaussianBlur {
        std_deviation_x: 6.0,
        std_deviation_y: 1.5,
        edge_mode: EdgeMode::None,
    });
    let rect = Rect::new(20.0, 20.0, 80.0, 80.0).to_path(0.1);

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect, REBECCA_PURPLE));
    ctx.pop_layer();
}

/// An anisotropic blur under a quarter turn blurs the other axis: this renders like
/// `filter_gaussian_blur_vertical`, not like the horizontal one.
#[vello_test(skip_multithreaded, gpu_tolerance = 2)]
fn filter_gaussian_blur_anisotropic_rotated(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::GaussianBlur {
        std_deviation_x: 4.0,
        std_deviation_y: 0.0,
        edge_mode: EdgeMode::None,
    });
    let transform = Affine::rotate_about(std::f64::consts::FRAC_PI_2, Point::new(50.0, 50.0));
    let rect = Rect::new(20.0, 20.0, 80.0, 80.0).to_path(0.1);

    ctx.push_filter_layer(filter, transform);
    ctx.fill(FillDraw::new(&rect, REBECCA_PURPLE).with_transform(transform));
    ctx.pop_layer();
}

/// A non-uniform scale scales each axis's deviation on its own: a uniform σ = 2
/// under `scale(3, 1)` blurs x three times as much as y.
#[vello_test(skip_multithreaded, gpu_tolerance = 2)]
fn filter_gaussian_blur_anisotropic_scaled(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::GaussianBlur {
        std_deviation_x: 2.0,
        std_deviation_y: 1.0,
        edge_mode: EdgeMode::None,
    });
    let transform = Affine::scale_non_uniform(3.0, 1.0);
    let rect = Rect::new(7.0, 20.0, 27.0, 80.0).to_path(0.1);

    ctx.push_filter_layer(filter, transform);
    ctx.fill(FillDraw::new(&rect, REBECCA_PURPLE).with_transform(transform));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 1)]
fn filter_gradient_blur(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(3.0, EdgeMode::None));

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    fill_gradient_rect_40(ctx);
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 2)]
fn filter_gradient_blur_nested(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(3.0, EdgeMode::None));

    ctx.push_filter_layer(filter.clone(), Affine::IDENTITY);
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    fill_gradient_rect_40(ctx);
    ctx.pop_layer();
    ctx.pop_layer();
}

/// Test drop shadow filter on text glyph.
/// Creates a blurred, offset shadow beneath the original graphic.
#[vello_test(skip_multithreaded, gpu_tolerance = 1)]
fn filter_drop_shadow(ctx: &mut impl Renderer) {
    let font_size: f32 = 80_f32;
    let (font, glyphs) = layout_glyphs_roboto("A", font_size);

    let filter = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: 16.0,
        dy: 8.0,
        std_deviation: 2.0,
        color: REBECCA_PURPLE,
        edge_mode: EdgeMode::None,
    });
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.glyph_run(
        &font,
        REBECCA_PURPLE,
        Affine::translate((24.0, f64::from(font_size))),
    )
    .font_size(font_size)
    .hint(true)
    .fill_glyphs(glyphs.into_iter())
    .unwrap();
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 1)]
fn filter_drop_shadow_only_simple(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::DropShadowOnly {
        dx: 20.0,
        dy: 20.0,
        std_deviation: 3.0,
        color: TOMATO,
        edge_mode: EdgeMode::None,
    });

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(20.0, 20.0, 60.0, 60.0), ROYAL_BLUE));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 1)]
fn filter_drop_shadow_only_simple_with_opacity(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::DropShadowOnly {
        dx: 20.0,
        dy: 20.0,
        std_deviation: 3.0,
        color: TOMATO,
        edge_mode: EdgeMode::None,
    });

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(20.0, 20.0, 60.0, 60.0),
        ROYAL_BLUE.with_alpha(0.5),
    ));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 2)]
fn filter_drop_shadow_only_four_directions(ctx: &mut impl Renderer) {
    let rect = Rect::new(35.0, 35.0, 65.0, 65.0);
    let shadows = [
        (-20.0, -20.0, RED),
        (20.0, -20.0, GREEN),
        (-20.0, 20.0, BLUE),
        (20.0, 20.0, YELLOW),
    ];

    for (dx, dy, color) in shadows {
        let filter = Filter::from_primitive(FilterPrimitive::DropShadowOnly {
            dx,
            dy,
            std_deviation: 3.0,
            color,
            edge_mode: EdgeMode::None,
        });

        ctx.push_filter_layer(filter, Affine::IDENTITY);
        // Just to double-check that the existing color is ignored.
        ctx.fill(FillDraw::new(rect, BLUE));
        ctx.pop_layer();
    }
}

// Make sure drop shadows are not cut off at the top/left.
#[vello_test(skip_multithreaded, gpu_tolerance = 1, width = 100, height = 100)]
fn filter_drop_shadow_offscreen(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: 20.0,
        dy: 20.0,
        std_deviation: 5.0,
        color: AlphaColor::from_rgba8(128, 128, 128, 255),
        edge_mode: EdgeMode::None,
    });

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(-50.0, -50.0, 50.0, 50.0),
        AlphaColor::from_rgba8(0, 0, 255, 128),
    ));
    ctx.pop_layer();
}

// Make sure drop shadows don't fade out at the bottom/right edge of the viewport.
#[vello_test(skip_multithreaded, gpu_tolerance = 1, width = 100, height = 100)]
fn filter_drop_shadow_offscreen_bottom_right(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: 8.0,
        dy: 8.0,
        std_deviation: 2.0,
        color: AlphaColor::from_rgba8(128, 128, 128, 255),
        edge_mode: EdgeMode::None,
    });

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(50.0, 50.0, 150.0, 150.0),
        AlphaColor::from_rgba8(0, 0, 255, 128),
    ));
    ctx.pop_layer();
}

// Make sure drop shadows don't fade out at the top/left edge of the viewport.
#[vello_test(skip_multithreaded, gpu_tolerance = 1, width = 100, height = 100)]
fn filter_drop_shadow_offscreen_top_left(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: -8.0,
        dy: -8.0,
        std_deviation: 2.0,
        color: AlphaColor::from_rgba8(128, 128, 128, 255),
        edge_mode: EdgeMode::None,
    });

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(-50.0, -50.0, 50.0, 50.0),
        AlphaColor::from_rgba8(0, 0, 255, 128),
    ));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 1)]
fn filter_nested_offscreen_pulled_in(ctx: &mut impl Renderer) {
    ctx.push_filter_layer(
        Filter::from_primitive(FilterPrimitive::Offset { dx: -75.0, dy: 0.0 }),
        Affine::IDENTITY,
    );
    ctx.push_filter_layer(
        Filter::from_primitive(FilterPrimitive::DropShadow {
            dx: 0.0,
            dy: 10.0,
            std_deviation: 3.0,
            color: AlphaColor::from_rgba8(128, 128, 128, 255),
            edge_mode: EdgeMode::None,
        }),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(Rect::new(100.0, 25.0, 150.0, 65.0), BLUE));
    ctx.pop_layer();
    ctx.pop_layer();
}

/// Test drop shadow on a simple rectangle.
/// Verifies the offset pixel optimization works correctly with different offsets.
#[vello_test(skip_multithreaded)]
fn filter_drop_shadow_corners(ctx: &mut impl Renderer) {
    // Layout parameters
    let margin = 8.0;
    let size = 20.0;
    let shadow_offset = 6.0;
    let shadow_blur = 2.0;

    // Calculate positions for 3x3 grid
    let left = margin;
    let center_x = (100.0 - size) / 2.0;
    let right = 100.0 - margin - size;

    let top = margin;
    let center_y = (100.0 - size) / 2.0;
    let bottom = 100.0 - margin - size;

    // Top-left corner: shadow to upper-left
    let filter_tl = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: -shadow_offset,
        dy: -shadow_offset,
        std_deviation: shadow_blur,
        color: AlphaColor::from_rgba8(0, 0, 0, 180),
        edge_mode: EdgeMode::Duplicate,
    });
    ctx.push_filter_layer(filter_tl, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(left, top, left + size, top + size),
        ROYAL_BLUE,
    ));
    ctx.pop_layer();

    // Top center: shadow upward (dy only)
    let filter_tc = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: 0.0,
        dy: -shadow_offset,
        std_deviation: shadow_blur,
        color: AlphaColor::from_rgba8(0, 0, 0, 180),
        edge_mode: EdgeMode::Duplicate,
    });
    ctx.push_filter_layer(filter_tc, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(center_x, top, center_x + size, top + size),
        ROYAL_BLUE,
    ));
    ctx.pop_layer();

    // Top-right corner: shadow to upper-right
    let filter_tr = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: shadow_offset,
        dy: -shadow_offset,
        std_deviation: shadow_blur,
        color: AlphaColor::from_rgba8(0, 0, 0, 180),
        edge_mode: EdgeMode::Duplicate,
    });
    ctx.push_filter_layer(filter_tr, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(right, top, right + size, top + size),
        ROYAL_BLUE,
    ));
    ctx.pop_layer();

    // Left center: shadow leftward (dx only)
    let filter_lc = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: -shadow_offset,
        dy: 0.0,
        std_deviation: shadow_blur,
        color: AlphaColor::from_rgba8(0, 0, 0, 180),
        edge_mode: EdgeMode::Duplicate,
    });
    ctx.push_filter_layer(filter_lc, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(left, center_y, left + size, center_y + size),
        ROYAL_BLUE,
    ));
    ctx.pop_layer();

    // Center: shadow downward-right
    let filter_c = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: shadow_offset,
        dy: shadow_offset,
        std_deviation: shadow_blur,
        color: AlphaColor::from_rgba8(0, 0, 0, 180),
        edge_mode: EdgeMode::Duplicate,
    });
    ctx.push_filter_layer(filter_c, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(center_x, center_y, center_x + size, center_y + size),
        ROYAL_BLUE,
    ));
    ctx.pop_layer();

    // Right center: shadow rightward (dx only)
    let filter_rc = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: shadow_offset,
        dy: 0.0,
        std_deviation: shadow_blur,
        color: AlphaColor::from_rgba8(0, 0, 0, 180),
        edge_mode: EdgeMode::Duplicate,
    });
    ctx.push_filter_layer(filter_rc, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(right, center_y, right + size, center_y + size),
        ROYAL_BLUE,
    ));
    ctx.pop_layer();

    // Bottom-left corner: shadow to lower-left
    let filter_bl = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: -shadow_offset,
        dy: shadow_offset,
        std_deviation: shadow_blur,
        color: AlphaColor::from_rgba8(0, 0, 0, 180),
        edge_mode: EdgeMode::Duplicate,
    });
    ctx.push_filter_layer(filter_bl, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(left, bottom, left + size, bottom + size),
        ROYAL_BLUE,
    ));
    ctx.pop_layer();

    // Bottom center: shadow downward (dy only)
    let filter_bc = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: 0.0,
        dy: shadow_offset,
        std_deviation: shadow_blur,
        color: AlphaColor::from_rgba8(0, 0, 0, 180),
        edge_mode: EdgeMode::Duplicate,
    });
    ctx.push_filter_layer(filter_bc, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(center_x, bottom, center_x + size, bottom + size),
        ROYAL_BLUE,
    ));
    ctx.pop_layer();

    // Bottom-right corner: shadow to lower-right
    let filter_br = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: shadow_offset,
        dy: shadow_offset,
        std_deviation: shadow_blur,
        color: AlphaColor::from_rgba8(0, 0, 0, 180),
        edge_mode: EdgeMode::Duplicate,
    });
    ctx.push_filter_layer(filter_br, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(right, bottom, right + size, bottom + size),
        ROYAL_BLUE,
    ));
    ctx.pop_layer();
}

/// Applies filters to individual draws, each in its own filter layer.
#[vello_test(skip_multithreaded, gpu_tolerance = 2)]
fn filter_layer_per_draw(ctx: &mut impl Renderer) {
    let filter_drop_shadow = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: 2.0,
        dy: 2.0,
        std_deviation: 4.0,
        color: AlphaColor::from_rgba8(0, 0, 0, 255),
        edge_mode: EdgeMode::None,
    });
    let filter_gaussian_blur =
        Filter::from_primitive(FilterPrimitive::gaussian_blur(2.0, EdgeMode::None));

    let width = 32.;
    let overlap = 6.;
    let between = 20.;

    let x = 8.;
    let y = 8.;
    let mut left = x;
    let mut top = y;

    ctx.push_filter_layer(filter_gaussian_blur.clone(), Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::from_points((left, top), (left + width, top + width)),
        ROYAL_BLUE,
    ));
    ctx.pop_layer();

    left = x + width + between;
    top = y;
    ctx.push_filter_layer(filter_gaussian_blur, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::from_points((left, top), (left + width, top + width)),
        PURPLE,
    ));
    ctx.pop_layer();

    left = x + width - overlap;
    top = y + width - overlap;
    ctx.fill(FillDraw::new(
        Rect::from_points((left, top), (left + width, top + width)),
        TOMATO,
    ));

    left = x;
    top = y + width + between;
    ctx.push_filter_layer(filter_drop_shadow, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::from_points((left, top), (left + width, top + width)),
        VIOLET,
    ));
    ctx.pop_layer();

    left = x + width + between;
    top = y + width + between;
    ctx.fill(FillDraw::new(
        Rect::from_points((left, top), (left + width, top + width)),
        SEA_GREEN,
    ));
}

/// Test filter interactions with layers, clips, blend modes, and opacity.
/// 9 scenarios testing filters at various depths, with clips, opacity, blend modes, etc.
#[vello_test(skip_multithreaded, gpu_tolerance = 3)]
fn filter_varying_depths_clips_and_compositions(ctx: &mut impl Renderer) {
    let filter_drop_shadow = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: 2.0,
        dy: 2.0,
        std_deviation: 4.0,
        color: AlphaColor::from_rgba8(0, 0, 0, 255),
        edge_mode: EdgeMode::None,
    });
    let filter_gaussian_blur =
        Filter::from_primitive(FilterPrimitive::gaussian_blur(2.0, EdgeMode::None));

    let spacing = 32.;
    let width = 10.;
    let overlap = 2.;
    let between = 6.;

    // Test 1: Gaussian blur and drop shadow filters both applied at depth 3 within nested layers.
    // Tests that multiple different filters work correctly when deeply nested in layer hierarchy.
    let mut x = 4.;
    let mut y = 4.;
    let mut left = x;
    let mut top = y;
    {
        ctx.push_layer(Layer::default(), Affine::IDENTITY);
        ctx.fill(FillDraw::new(
            Rect::from_points((left, top), (left + width, top + width)),
            ROYAL_BLUE,
        ));
        {
            ctx.push_layer(Layer::default(), Affine::IDENTITY);
            left = x + width + between;
            top = y;
            ctx.fill(FillDraw::new(
                Rect::from_points((left, top), (left + width, top + width)),
                PURPLE,
            ));
            {
                ctx.push_layer(Layer::default(), Affine::IDENTITY);
                left = x + width - overlap;
                top = y + width - overlap;
                ctx.fill(FillDraw::new(
                    Rect::from_points((left, top), (left + width, top + width)),
                    TOMATO,
                ));
                {
                    ctx.push_filter_layer(filter_gaussian_blur.clone(), Affine::IDENTITY);
                    left = x;
                    top = y + width + between;
                    ctx.fill(FillDraw::new(
                        Rect::from_points((left, top), (left + width, top + width)),
                        VIOLET,
                    ));
                    ctx.pop_layer();
                }
                {
                    ctx.push_filter_layer(filter_drop_shadow.clone(), Affine::IDENTITY);
                    left = x + width + between;
                    top = y + width + between;
                    ctx.fill(FillDraw::new(
                        Rect::from_points((left, top), (left + width, top + width)),
                        SEA_GREEN,
                    ));
                    ctx.pop_layer();
                }
                ctx.pop_layer();
            }
            ctx.pop_layer();
        }
        ctx.pop_layer();
    }

    // Test 2: Drop shadow filter at depth 0, gaussian blur at depth 1, followed by nested layers.
    // Tests multiple filters at different depths with mixed layer types.
    x += spacing;
    left = x;
    top = y;
    {
        ctx.push_filter_layer(filter_drop_shadow.clone(), Affine::IDENTITY);
        ctx.fill(FillDraw::new(
            Rect::from_points((left, top), (left + width, top + width)),
            ROYAL_BLUE,
        ));
        {
            ctx.push_filter_layer(filter_gaussian_blur.clone(), Affine::IDENTITY);
            left = x + width + between;
            top = y;
            ctx.fill(FillDraw::new(
                Rect::from_points((left, top), (left + width, top + width)),
                PURPLE,
            ));
            {
                ctx.push_layer(Layer::default(), Affine::IDENTITY);
                left = x + width - overlap;
                top = y + width - overlap;
                ctx.fill(FillDraw::new(
                    Rect::from_points((left, top), (left + width, top + width)),
                    TOMATO,
                ));
                ctx.pop_layer();
            }
            ctx.pop_layer();
        }
        {
            ctx.push_layer(Layer::default(), Affine::IDENTITY);
            left = x;
            top = y + width + between;
            ctx.fill(FillDraw::new(
                Rect::from_points((left, top), (left + width, top + width)),
                VIOLET,
            ));
            {
                ctx.push_layer(Layer::default(), Affine::IDENTITY);
                left = x + width + between;
                top = y + width + between;
                ctx.fill(FillDraw::new(
                    Rect::from_points((left, top), (left + width, top + width)),
                    SEA_GREEN,
                ));
                ctx.pop_layer();
            }
            ctx.pop_layer();
        }
        ctx.pop_layer();
    }

    // Test 3: Gaussian blur filter at depth 0 with deeply nested plain layers inside.
    // Tests that filter applied to outermost layer correctly affects all nested content.
    x += spacing;
    left = x;
    top = y;
    {
        ctx.push_filter_layer(filter_gaussian_blur.clone(), Affine::IDENTITY);
        ctx.fill(FillDraw::new(
            Rect::from_points((left, top), (left + width, top + width)),
            ROYAL_BLUE,
        ));
        {
            ctx.push_layer(Layer::default(), Affine::IDENTITY);
            left = x + width + between;
            top = y;
            ctx.fill(FillDraw::new(
                Rect::from_points((left, top), (left + width, top + width)),
                PURPLE,
            ));
            {
                ctx.push_layer(Layer::default(), Affine::IDENTITY);
                left = x + width - overlap;
                top = y + width - overlap;
                ctx.fill(FillDraw::new(
                    Rect::from_points((left, top), (left + width, top + width)),
                    TOMATO,
                ));
                {
                    ctx.push_layer(Layer::default(), Affine::IDENTITY);
                    left = x;
                    top = y + width + between;
                    ctx.fill(FillDraw::new(
                        Rect::from_points((left, top), (left + width, top + width)),
                        VIOLET,
                    ));
                    {
                        ctx.push_layer(Layer::default(), Affine::IDENTITY);
                        left = x + width + between;
                        top = y + width + between;
                        ctx.fill(FillDraw::new(
                            Rect::from_points((left, top), (left + width, top + width)),
                            SEA_GREEN,
                        ));
                        ctx.pop_layer();
                    }
                    ctx.pop_layer();
                }
                ctx.pop_layer();
            }
            ctx.pop_layer();
        }
        ctx.pop_layer();
    }

    // Test 4: Drop shadow filter with circular clip path.
    // Tests filter interaction with clipping (circular mask).
    x = 4.;
    y += spacing;
    left = x;
    top = y;
    let mut circle_path = Circle::new((x + 13., y + 13.), 13.).to_path(0.1);
    {
        ctx.push_layer(
            Layer::default()
                .with_clip(&circle_path)
                .with_filter(filter_drop_shadow.clone()),
            Affine::IDENTITY,
        );
        ctx.fill(FillDraw::new(
            Rect::from_points((left, top), (left + width, top + width)),
            ROYAL_BLUE,
        ));
        {
            ctx.push_layer(Layer::default(), Affine::IDENTITY);
            left = x + width + between;
            top = y;
            ctx.fill(FillDraw::new(
                Rect::from_points((left, top), (left + width, top + width)),
                PURPLE,
            ));
            {
                ctx.push_layer(Layer::default(), Affine::IDENTITY);
                left = x + width - overlap;
                top = y + width - overlap;
                ctx.fill(FillDraw::new(
                    Rect::from_points((left, top), (left + width, top + width)),
                    TOMATO,
                ));
                {
                    ctx.push_layer(Layer::default(), Affine::IDENTITY);
                    left = x;
                    top = y + width + between;
                    ctx.fill(FillDraw::new(
                        Rect::from_points((left, top), (left + width, top + width)),
                        VIOLET,
                    ));
                    {
                        ctx.push_layer(Layer::default(), Affine::IDENTITY);
                        left = x + width + between;
                        top = y + width + between;
                        ctx.fill(FillDraw::new(
                            Rect::from_points((left, top), (left + width, top + width)),
                            SEA_GREEN,
                        ));
                        ctx.pop_layer();
                    }
                    ctx.pop_layer();
                }
                ctx.pop_layer();
            }
            ctx.pop_layer();
        }
        ctx.pop_layer();
    }

    // Test 5: Drop shadow filter with quadrilateral clip path.
    // Tests filter interaction with clipping (complex polygon mask).
    x += spacing;
    left = x;
    top = y;
    let mut quad_path = BezPath::new();
    quad_path.move_to((x, y));
    quad_path.line_to((x + 26., y + 5.));
    quad_path.line_to((x + 30., y + 21.));
    quad_path.line_to((x + 5., y + 30.));
    quad_path.close_path();
    {
        ctx.push_layer(
            Layer::default()
                .with_clip(&quad_path)
                .with_filter(filter_drop_shadow.clone()),
            Affine::IDENTITY,
        );
        ctx.fill(FillDraw::new(
            Rect::from_points((left, top), (left + width, top + width)),
            ROYAL_BLUE,
        ));
        {
            ctx.push_layer(Layer::default(), Affine::IDENTITY);
            left = x + width + between;
            top = y;
            ctx.fill(FillDraw::new(
                Rect::from_points((left, top), (left + width, top + width)),
                PURPLE,
            ));
            {
                ctx.push_layer(Layer::default(), Affine::IDENTITY);
                left = x + width - overlap;
                top = y + width - overlap;
                ctx.fill(FillDraw::new(
                    Rect::from_points((left, top), (left + width, top + width)),
                    TOMATO,
                ));
                {
                    ctx.push_layer(Layer::default(), Affine::IDENTITY);
                    left = x;
                    top = y + width + between;
                    ctx.fill(FillDraw::new(
                        Rect::from_points((left, top), (left + width, top + width)),
                        VIOLET,
                    ));
                    {
                        ctx.push_layer(Layer::default(), Affine::IDENTITY);
                        left = x + width + between;
                        top = y + width + between;
                        ctx.fill(FillDraw::new(
                            Rect::from_points((left, top), (left + width, top + width)),
                            SEA_GREEN,
                        ));
                        ctx.pop_layer();
                    }
                    ctx.pop_layer();
                }
                ctx.pop_layer();
            }
            ctx.pop_layer();
        }
        ctx.pop_layer();
    }

    // Test 6: Gaussian blur filter with circular clip path.
    // Tests gaussian blur interaction with clipping (different filter type than Test 4).
    x += spacing;
    left = x;
    top = y;
    circle_path = Circle::new((x + 13., y + 13.), 13.).to_path(0.1);
    {
        ctx.push_layer(
            Layer::default()
                .with_clip(&circle_path)
                .with_filter(filter_gaussian_blur.clone()),
            Affine::IDENTITY,
        );
        ctx.fill(FillDraw::new(
            Rect::from_points((left, top), (left + width, top + width)),
            ROYAL_BLUE,
        ));
        {
            ctx.push_layer(Layer::default(), Affine::IDENTITY);
            left = x + width + between;
            top = y;
            ctx.fill(FillDraw::new(
                Rect::from_points((left, top), (left + width, top + width)),
                PURPLE,
            ));
            {
                ctx.push_layer(Layer::default(), Affine::IDENTITY);
                left = x + width - overlap;
                top = y + width - overlap;
                ctx.fill(FillDraw::new(
                    Rect::from_points((left, top), (left + width, top + width)),
                    TOMATO,
                ));
                {
                    ctx.push_layer(Layer::default(), Affine::IDENTITY);
                    left = x;
                    top = y + width + between;
                    ctx.fill(FillDraw::new(
                        Rect::from_points((left, top), (left + width, top + width)),
                        VIOLET,
                    ));
                    {
                        ctx.push_layer(Layer::default(), Affine::IDENTITY);
                        left = x + width + between;
                        top = y + width + between;
                        ctx.fill(FillDraw::new(
                            Rect::from_points((left, top), (left + width, top + width)),
                            SEA_GREEN,
                        ));
                        ctx.pop_layer();
                    }
                    ctx.pop_layer();
                }
                ctx.pop_layer();
            }
            ctx.pop_layer();
        }
        ctx.pop_layer();
    }

    // Test 7: Filters nested within layer with opacity (0.5).
    // Tests that filters correctly interact with opacity settings.
    x = 4.;
    y += spacing;
    left = x;
    top = y;
    {
        ctx.push_layer(Layer::default().with_opacity(0.5), Affine::IDENTITY);
        ctx.fill(FillDraw::new(
            Rect::from_points((left, top), (left + width, top + width)),
            ROYAL_BLUE,
        ));
        {
            {
                ctx.push_filter_layer(filter_gaussian_blur.clone(), Affine::IDENTITY);
                left = x + width + between;
                top = y;
                ctx.fill(FillDraw::new(
                    Rect::from_points((left, top), (left + width, top + width)),
                    PURPLE,
                ));
                ctx.pop_layer();
            }
            {
                ctx.push_layer(Layer::default(), Affine::IDENTITY);
                left = x + width - overlap;
                top = y + width - overlap;
                ctx.fill(FillDraw::new(
                    Rect::from_points((left, top), (left + width, top + width)),
                    TOMATO,
                ));
                {
                    ctx.push_filter_layer(filter_gaussian_blur.clone(), Affine::IDENTITY);
                    left = x;
                    top = y + width + between;
                    ctx.fill(FillDraw::new(
                        Rect::from_points((left, top), (left + width, top + width)),
                        VIOLET,
                    ));
                    {
                        ctx.push_layer(Layer::default(), Affine::IDENTITY);
                        left = x + width + between;
                        top = y + width + between;
                        ctx.fill(FillDraw::new(
                            Rect::from_points((left, top), (left + width, top + width)),
                            SEA_GREEN,
                        ));
                        ctx.pop_layer();
                    }
                    ctx.pop_layer();
                }
                ctx.pop_layer();
            }
        }
        ctx.pop_layer();
    }

    // Test 8: Gaussian blur filter with DestOut blend mode.
    // Tests filter interaction with non-standard blend modes.
    x += spacing;
    left = x;
    top = y;
    {
        ctx.push_layer(Layer::default(), Affine::IDENTITY);
        ctx.fill(FillDraw::new(
            Rect::from_points((left, top), (left + width, top + width)),
            ROYAL_BLUE,
        ));
        {
            ctx.push_layer(Layer::default(), Affine::IDENTITY);
            left = x + width + between;
            top = y;
            ctx.fill(FillDraw::new(
                Rect::from_points((left, top), (left + width, top + width)),
                PURPLE,
            ));
            {
                ctx.push_layer(Layer::default(), Affine::IDENTITY);
                left = x;
                top = y + width + between;
                ctx.fill(FillDraw::new(
                    Rect::from_points((left, top), (left + width, top + width)),
                    VIOLET,
                ));
                {
                    ctx.push_layer(Layer::default(), Affine::IDENTITY);
                    left = x + width + between;
                    top = y + width + between;
                    ctx.fill(FillDraw::new(
                        Rect::from_points((left, top), (left + width, top + width)),
                        SEA_GREEN,
                    ));
                    ctx.pop_layer();
                }
                ctx.pop_layer();
            }
            ctx.pop_layer();
        }
        {
            ctx.push_layer(
                Layer::default()
                    .with_blend_mode(BlendMode::new(Mix::Normal, Compose::DestOut))
                    .with_filter(filter_gaussian_blur.clone()),
                Affine::IDENTITY,
            );
            left = x + width - overlap;
            top = y + width - overlap;
            ctx.fill(FillDraw::new(
                Rect::from_points((left, top), (left + width, top + width)),
                TOMATO,
            ));
            ctx.pop_layer();
        }
        ctx.pop_layer();
    }

    // Test 9: Five levels of nested gaussian blur filters.
    // Tests deeply nested filter layers and their cumulative effect.
    x += spacing;
    left = x;
    top = y;
    {
        ctx.push_filter_layer(
            Filter::from_primitive(FilterPrimitive::gaussian_blur(2.0, EdgeMode::None)),
            Affine::IDENTITY,
        );
        ctx.fill(FillDraw::new(
            Rect::from_points((left, top), (left + width, top + width)),
            ROYAL_BLUE,
        ));
        {
            ctx.push_filter_layer(
                Filter::from_primitive(FilterPrimitive::gaussian_blur(2.0, EdgeMode::None)),
                Affine::IDENTITY,
            );
            left = x + width + between;
            top = y;
            ctx.fill(FillDraw::new(
                Rect::from_points((left, top), (left + width, top + width)),
                PURPLE,
            ));
            {
                ctx.push_filter_layer(
                    Filter::from_primitive(FilterPrimitive::gaussian_blur(2.0, EdgeMode::None)),
                    Affine::IDENTITY,
                );
                left = x;
                top = y + width + between;
                ctx.fill(FillDraw::new(
                    Rect::from_points((left, top), (left + width, top + width)),
                    VIOLET,
                ));
                {
                    ctx.push_filter_layer(
                        Filter::from_primitive(FilterPrimitive::gaussian_blur(2.0, EdgeMode::None)),
                        Affine::IDENTITY,
                    );
                    left = x + width + between;
                    top = y + width + between;
                    ctx.fill(FillDraw::new(
                        Rect::from_points((left, top), (left + width, top + width)),
                        SEA_GREEN,
                    ));
                    {
                        ctx.push_filter_layer(
                            Filter::from_primitive(FilterPrimitive::gaussian_blur(
                                2.0,
                                EdgeMode::None,
                            )),
                            Affine::IDENTITY,
                        );
                        left = x + width - overlap;
                        top = y + width - overlap;
                        ctx.fill(FillDraw::new(
                            Rect::from_points((left, top), (left + width, top + width)),
                            TOMATO,
                        ));
                        ctx.pop_layer();
                    }
                    ctx.pop_layer();
                }
                ctx.pop_layer();
            }
            ctx.pop_layer();
        }
        ctx.pop_layer();
    }
}

/// Test that blur filters correctly expand bounds when the layer is rotated.
///
/// This verifies that the expansion calculation uses `transform_rect_bbox` to account for
/// the full transformation matrix (including rotation and shear), rather than just extracting
/// x/y scales separately. A 45-degree rotation should produce a diamond-shaped blur.
#[vello_test(skip_multithreaded, gpu_tolerance = 2)]
fn filter_rotated_blur(ctx: &mut impl Renderer) {
    let filter_gaussian_blur =
        Filter::from_primitive(FilterPrimitive::gaussian_blur(4.0, EdgeMode::None));
    let center = Point::new(50.0, 50.0);
    let transform = Affine::rotate_about(std::f64::consts::PI / 4.0, center);

    let width = 24.;
    let overlap = 6.;
    let between = 12.;

    let x = 21.;
    let y = 21.;
    let mut left = x;
    let mut top = y;

    let circle_path = Circle::new(center, 25.).to_path(0.1);
    {
        ctx.push_layer(
            Layer::default()
                .with_clip(&circle_path)
                .with_filter(filter_gaussian_blur.clone()),
            transform,
        );
        ctx.fill(
            FillDraw::new(
                Rect::from_points((left, top), (left + width, top + width)),
                ROYAL_BLUE,
            )
            .with_transform(transform),
        );
        {
            ctx.push_layer(Layer::default(), transform);
            left = x + width + between;
            top = y;
            ctx.fill(
                FillDraw::new(
                    Rect::from_points((left, top), (left + width, top + width)),
                    PURPLE,
                )
                .with_transform(transform),
            );
            {
                ctx.push_layer(Layer::default(), transform);
                left = x + width - overlap;
                top = y + width - overlap;
                ctx.fill(
                    FillDraw::new(
                        Rect::from_points((left, top), (left + width, top + width)),
                        TOMATO,
                    )
                    .with_transform(transform),
                );
                {
                    ctx.push_layer(Layer::default(), transform);
                    left = x;
                    top = y + width + between;
                    ctx.fill(
                        FillDraw::new(
                            Rect::from_points((left, top), (left + width, top + width)),
                            VIOLET,
                        )
                        .with_transform(transform),
                    );
                    {
                        ctx.push_layer(Layer::default(), transform);
                        left = x + width + between;
                        top = y + width + between;
                        ctx.fill(
                            FillDraw::new(
                                Rect::from_points((left, top), (left + width, top + width)),
                                SEA_GREEN,
                            )
                            .with_transform(transform),
                        );
                        ctx.pop_layer();
                    }
                    ctx.pop_layer();
                }
                ctx.pop_layer();
            }
            ctx.pop_layer();
        }
        ctx.pop_layer();
    }
}

/// Test that zero blur acts as identity (no-op).
#[vello_test(skip_multithreaded)]
fn filter_gaussian_blur_zero(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(0.0, EdgeMode::None));
    let rect = Rect::new(25.0, 25.0, 75.0, 75.0).to_path(0.1);

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect, REBECCA_PURPLE));
    ctx.pop_layer();
}

/// Test drop shadow with sub-pixel offsets.
#[vello_test(skip_multithreaded)]
fn filter_drop_shadow_fractional_offset(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: 2.5,
        dy: 3.7,
        std_deviation: 1.0,
        color: AlphaColor::from_rgba8(0, 0, 0, 180),
        edge_mode: EdgeMode::None,
    });
    let rect = Rect::new(30.0, 30.0, 70.0, 70.0).to_path(0.1);

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect, ROYAL_BLUE));
    ctx.pop_layer();
}

/// Test drop shadow with zero offset (shadow directly behind).
#[vello_test(skip_multithreaded, diff_pixels = 4)]
fn filter_drop_shadow_zero_offset(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: 0.0,
        dy: 0.0,
        std_deviation: 4.0,
        color: AlphaColor::from_rgba8(0, 0, 0, 180),
        edge_mode: EdgeMode::None,
    });
    let rect = Rect::new(30.0, 30.0, 70.0, 70.0).to_path(0.1);

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect, ROYAL_BLUE));
    ctx.pop_layer();
}

/// Test offset filter primitive.
///
/// This shifts content within a filter layer and should not clip content to the original bounds.
#[vello_test(skip_multithreaded)]
fn filter_offset(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::Offset {
        dx: 18.0,
        dy: -12.0,
    });
    let star_path = circular_star(Point::new(50.0, 50.0), 7, 10.0, 22.0);

    // Draw the unfiltered star as an outline at the original position.
    let stroke = Stroke::new(1.5);
    ctx.stroke(StrokeDraw::new(&star_path, &stroke, ROYAL_BLUE));

    // Draw a marker rect at a known coordinate.
    //
    // This avoids trying to reason about pixel movement from an anti-aliased stroke edge.
    let marker = Rect::new(49.0, 27.0, 53.0, 31.0);
    ctx.fill(FillDraw::new(marker, SEA_GREEN));

    // Draw the filtered (shifted) star as a fill and stroke, then draw the marker through the
    // filter layer as well.
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(&star_path, TOMATO));
    ctx.stroke(StrokeDraw::new(&star_path, &stroke, BLACK));
    // With (dx, dy) = (18, -12) this should land at (67, 15).
    ctx.fill(FillDraw::new(marker, VIOLET));
    ctx.pop_layer();
}

/// Test blur with various transforms (translate, rotate, scale, skew).
#[vello_test(skip_multithreaded, gpu_tolerance = 3, diff_pixels = 1)]
fn filter_transformed_blur(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(3.0, EdgeMode::None));

    let transform = Affine::translate((55.0, 5.0))
        * Affine::rotate(std::f64::consts::PI / 4.0)
        * Affine::scale(2.0)
        * Affine::skew(0.3, 0.2);
    let rect = Rect::new(0.0, 0.0, 20.0, 30.0).to_path(0.1);

    ctx.push_filter_layer(filter, transform);
    ctx.fill(FillDraw::new(&rect, REBECCA_PURPLE).with_transform(transform));
    ctx.pop_layer();
}

/// Test filter layer with no content drawn.
#[vello_test(skip_multithreaded)]
fn filter_empty_layers(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(4.0, EdgeMode::None));

    ctx.push_filter_layer(filter.clone(), Affine::IDENTITY);
    ctx.push_filter_layer(filter.clone(), Affine::IDENTITY);
    ctx.push_filter_layer(filter.clone(), Affine::IDENTITY);
    // Draw nothing
    ctx.pop_layer();
    ctx.pop_layer();
    ctx.pop_layer();
}

/// Test nested filter layers (blur inside drop shadow).
#[vello_test(skip_multithreaded, gpu_tolerance = 1)]
fn filter_nested_layers(ctx: &mut impl Renderer) {
    let blur = Filter::from_primitive(FilterPrimitive::gaussian_blur(2.0, EdgeMode::None));
    let shadow = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: 12.0,
        dy: 12.0,
        std_deviation: 4.0,
        color: AlphaColor::from_rgba8(0, 0, 0, 180),
        edge_mode: EdgeMode::None,
    });

    ctx.push_filter_layer(shadow, Affine::IDENTITY);
    ctx.push_filter_layer(blur, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(25.0, 25.0, 75.0, 75.0),
        REBECCA_PURPLE,
    ));
    ctx.pop_layer();
    ctx.pop_layer();
}

/// Test blur with very large `std_deviation`.
#[vello_test(skip_multithreaded, gpu_tolerance = 3)]
fn filter_extreme_blur(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(20.0, EdgeMode::None));
    let rect = Rect::new(25.0, 25.0, 75.0, 75.0).to_path(0.1);

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect, REBECCA_PURPLE));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 4, width = 400, height = 400)]
fn filter_extreme_blur_2(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(36.0, EdgeMode::None));
    let rect = Rect::new(100.0, 100.0, 300.0, 300.0).to_path(0.1);

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect, REBECCA_PURPLE));
    ctx.pop_layer();
}

/// Test filter on semi-transparent shapes.
#[vello_test(skip_multithreaded, gpu_tolerance = 1)]
fn filter_transparent_shapes(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(3.0, EdgeMode::None));

    // Fully opaque shape (left)
    let rect1 = Rect::new(10.0, 25.0, 40.0, 75.0).to_path(0.1);
    ctx.push_filter_layer(filter.clone(), Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect1, REBECCA_PURPLE));
    ctx.pop_layer();

    // Semi-transparent shape (right)
    let rect2 = Rect::new(60.0, 25.0, 90.0, 75.0).to_path(0.1);
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        &rect2,
        AlphaColor::from_rgba8(150, 100, 200, 128),
    ));
    ctx.pop_layer();
}

/// Test filter on stroked paths.
#[vello_test(skip_multithreaded, gpu_tolerance = 1)]
fn filter_stroked_paths(ctx: &mut impl Renderer) {
    use vello_common::kurbo::{Cap, Join, Stroke};

    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(2.0, EdgeMode::None));

    let stroke = Stroke {
        width: 4.0,
        join: Join::Round,
        miter_limit: 4.0,
        start_cap: Cap::Round,
        end_cap: Cap::Round,
        dash_pattern: Dashes::default(),
        dash_offset: 0.0,
    };

    let rect = Rect::new(25.0, 25.0, 75.0, 75.0);

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.stroke(StrokeDraw::new(rect, &stroke, REBECCA_PURPLE));
    ctx.pop_layer();
}

/// Test filter on shapes at canvas boundaries.
///
/// See: <https://github.com/linebender/vello/issues/1304>
#[vello_test(skip_multithreaded, gpu_tolerance = 3)]
fn issue_filter_canvas_boundaries(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(5.0, EdgeMode::None));

    // Top-left corner
    let rect_tl = Rect::new(-25.0, -25.0, 35.0, 35.0).to_path(0.1);
    ctx.push_filter_layer(filter.clone(), Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect_tl, REBECCA_PURPLE));
    ctx.pop_layer();

    // Top-right corner
    let rect_tr = Rect::new(65.0, -25.0, 125.0, 35.0).to_path(0.1);
    ctx.push_filter_layer(filter.clone(), Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect_tr, ROYAL_BLUE));
    ctx.pop_layer();

    // Bottom-left corner
    let rect_bl = Rect::new(-25.0, 65.0, 35.0, 125.0).to_path(0.1);
    ctx.push_filter_layer(filter.clone(), Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect_bl, TOMATO));
    ctx.pop_layer();

    // Bottom-right corner
    let rect_br = Rect::new(65.0, 65.0, 125.0, 125.0).to_path(0.1);
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect_br, VIOLET));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn filter_with_opacity(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(2.0, EdgeMode::None));
    let rect = Rect::new(20.0, 20.0, 80.0, 80.0).to_path(0.1);

    ctx.push_layer(
        Layer::default().with_opacity(0.5).with_filter(filter),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(&rect, REBECCA_PURPLE));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn filter_with_nested_opacity(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(2.0, EdgeMode::None));
    let rect = Rect::new(20.0, 20.0, 80.0, 80.0).to_path(0.1);

    ctx.push_layer(Layer::default().with_filter(filter), Affine::IDENTITY);
    ctx.push_layer(Layer::default().with_opacity(0.5), Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect, REBECCA_PURPLE));
    ctx.pop_layer();
    ctx.pop_layer();
}

// An RTX 4090 on Windows needs one level more GPU tolerance.
// See <https://github.com/linebender/vello/pull/1516>
#[vello_test(skip_multithreaded, windows(gpu_tolerance = 1))]
fn filter_in_nested_layer(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(2.0, EdgeMode::None));

    let rect = Rect::new(15.0, 15.0, 85.0, 85.0);

    ctx.push_layer(Layer::default(), Affine::IDENTITY);
    ctx.push_filter_layer(filter.clone(), Affine::IDENTITY);
    ctx.fill(FillDraw::new(rect, VIOLET));
    ctx.pop_layer();
    ctx.pop_layer();
}

// An RTX 4090 on Windows needs one level more GPU tolerance.
// See <https://github.com/linebender/vello/pull/1516>
#[vello_test(skip_multithreaded, windows(gpu_tolerance = 1))]
fn filter_in_double_nested_layer(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(2.0, EdgeMode::None));

    let rect = Rect::new(15.0, 15.0, 85.0, 85.0);

    ctx.push_layer(Layer::default(), Affine::IDENTITY);
    ctx.push_layer(Layer::default(), Affine::IDENTITY);
    ctx.push_filter_layer(filter.clone(), Affine::IDENTITY);
    ctx.fill(FillDraw::new(rect, VIOLET));
    ctx.pop_layer();
    ctx.pop_layer();
    ctx.pop_layer();
}

// This test uses `no_ref` because we don't care about the output, just that it doesn't panic.
#[vello_test(skip_multithreaded, no_ref)]
fn filter_on_right_of_viewport(ctx: &mut impl Renderer) {
    let offset = Filter::from_primitive(FilterPrimitive::Offset { dx: 0.0, dy: 0.0 });

    let x = 101.0;
    let y = 0.0;
    let size = 100.0;

    ctx.push_filter_layer(offset.clone(), Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::from_points((x, y), (x + size, y + size)),
        SEA_GREEN,
    ));
    ctx.pop_layer();
}

pub(crate) fn blur_with_edge_mode(ctx: &mut impl Renderer, edge_mode: EdgeMode) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(6.0, edge_mode));

    let step = 256.0 / 3.0;

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, step, 100.0), RED));
    ctx.fill(FillDraw::new(Rect::new(step, 0.0, 2.0 * step, 100.0), BLUE));
    ctx.fill(FillDraw::new(
        Rect::new(2.0 * step, 0.0, 3.0 * step, 100.0),
        GREEN,
    ));
    ctx.pop_layer();
}

// TODO: Change these tests back to 100x100 once edge modes are properly supported.
// These tests are currently ignored because support for edge modes has been temporarily disabled.

#[vello_test(ignore, width = 256, height = 100)]
fn filter_gaussian_blur_edge_mode_duplicate(ctx: &mut impl Renderer) {
    blur_with_edge_mode(ctx, EdgeMode::Duplicate);
}

#[vello_test(ignore, width = 256, height = 100)]
fn filter_gaussian_blur_edge_mode_wrap(ctx: &mut impl Renderer) {
    blur_with_edge_mode(ctx, EdgeMode::Wrap);
}

#[vello_test(ignore, width = 256, height = 100)]
fn filter_gaussian_blur_edge_mode_mirror(ctx: &mut impl Renderer) {
    blur_with_edge_mode(ctx, EdgeMode::Mirror);
}

// An RTX 3090 Ti on Windows needs one level more GPU tolerance, through wgpu and in WebGL.
// See <https://github.com/linebender/vello/issues/2084>
#[vello_test(
    skip_multithreaded,
    gpu_tolerance = 1,
    windows(gpu_tolerance = 2),
    wasm(gpu_tolerance = 2)
)]
fn filter_blur_with_image(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(4.0, EdgeMode::None));

    let image_source = ctx.get_image_source(load_image!("rgb_image_10x10"));

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    let paint = Paint::from(Image {
        image: image_source,
        sampler: ImageSampler {
            x_extend: Extend::Pad,
            y_extend: Extend::Pad,
            quality: ImageQuality::Low,
            alpha: 1.0,
        },
    })
    .with_transform(Affine::translate((45.0, 45.0)));
    ctx.fill(FillDraw::new(Rect::new(15.0, 15.0, 85.0, 85.0), &paint));
    ctx.pop_layer();
}

/// Draw a green background shape, then composite a filter layer on top.
///
/// Verifies that content drawn before a filter layer is preserved correctly
/// underneath the filtered result — in particular that fast-path strips
/// (used for the background rect) still work alongside the filter path.
fn filter_over_existing_content_inner<R: Renderer>(ctx: &mut R, draw_bg: impl FnOnce(&mut R)) {
    draw_bg(ctx);

    let filter = Filter::from_primitive(FilterPrimitive::Offset { dx: 0.0, dy: 0.0 });
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(30.0, 30.0, 70.0, 70.0),
        BLUE.with_alpha(0.2),
    ));
    ctx.pop_layer();
}

// Test the interaction between fast rect path and filter layers.
#[vello_test(skip_multithreaded)]
fn filter_over_existing_content_rect(ctx: &mut impl Renderer) {
    filter_over_existing_content_inner(ctx, |ctx| {
        ctx.fill(FillDraw::new(Rect::new(10.0, 10.0, 90.0, 90.0), GREEN));
    });
}

// Test the interaction between fast path and filter layers.
#[vello_test(skip_multithreaded)]
fn filter_over_existing_content_star(ctx: &mut impl Renderer) {
    filter_over_existing_content_inner(ctx, |ctx| {
        let star = circular_star(Point::new(50.0, 50.0), 5, 15.0, 35.0);
        ctx.fill(FillDraw::new(&star, GREEN));
    });
}

#[vello_test(skip_multithreaded)]
fn filter_interleaved_fast_path(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::Offset { dx: 0.0, dy: 0.0 });
    ctx.fill(FillDraw::new(Rect::new(10.0, 10.0, 40.0, 40.0), GREEN));

    ctx.push_filter_layer(filter.clone(), Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(60.0, 10.0, 90.0, 40.0), RED));
    ctx.pop_layer();

    ctx.fill(FillDraw::new(Rect::new(10.0, 60.0, 40.0, 90.0), BLUE));

    ctx.push_filter_layer(filter.clone(), Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(60.0, 60.0, 90.0, 90.0), YELLOW));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn filter_blending_in_layer(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::Offset { dx: 0.0, dy: 0.0 });

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    let rect1 = Rect::new(10.5, 10.5, 70.5, 70.5);
    ctx.fill(FillDraw::new(rect1, BLUE.with_alpha(0.5)));
    ctx.push_blend_layer(BlendMode::new(Mix::SoftLight, Compose::SrcOver));
    let rect2 = Rect::new(30.5, 30.5, 90.5, 90.5);
    ctx.fill(FillDraw::new(rect2, LIME.with_alpha(0.5)));
    ctx.pop_layer();
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, gpu_no_depth)]
fn filter_layer_with_blending(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::Offset { dx: 0.0, dy: 0.0 });

    let rect1 = Rect::new(10.5, 10.5, 70.5, 70.5);
    ctx.fill(FillDraw::new(rect1, BLUE.with_alpha(0.5)));
    ctx.push_layer(
        Layer::default()
            .with_blend_mode(BlendMode::new(Mix::SoftLight, Compose::SrcOver))
            .with_filter(filter),
        Affine::IDENTITY,
    );
    let rect2 = Rect::new(30.5, 30.5, 90.5, 90.5);
    ctx.fill(FillDraw::new(rect2, LIME.with_alpha(0.5)));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn filter_layer_with_blending_and_opacity(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::Offset { dx: 0.0, dy: 0.0 });

    let rect1 = Rect::new(10.5, 10.5, 70.5, 70.5);
    ctx.fill(FillDraw::new(rect1, BLUE.with_alpha(0.5)));
    ctx.push_layer(
        Layer::default()
            .with_blend_mode(BlendMode::new(Mix::SoftLight, Compose::SrcOver))
            .with_opacity(0.5)
            .with_filter(filter),
        Affine::IDENTITY,
    );
    let rect2 = Rect::new(30.5, 30.5, 90.5, 90.5);
    ctx.fill(FillDraw::new(rect2, LIME.with_alpha(0.5)));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 3)]
fn filter_clip_with_constrained_blur(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(16.0, EdgeMode::None));
    let clip = Rect::new(15.0, 15.0, 85.0, 85.0).to_path(0.1);

    ctx.push_clip_layer(&clip, Affine::IDENTITY);
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        Rect::new(25.0, 25.0, 75.0, 75.0),
        REBECCA_PURPLE,
    ));
    ctx.pop_layer();
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn filter_and_clip_combined_layer(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::Offset { dx: 5.0, dy: 5.0 });
    let clip = Rect::new(25.0, 25.0, 75.0, 75.0).to_path(0.1);

    ctx.push_layer(
        Layer::default().with_clip(&clip).with_filter(filter),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(Rect::new(15.0, 15.0, 75.0, 75.0), BLUE));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn filter_clip_blend_nested(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::Offset { dx: 0.0, dy: 0.0 });
    let clip = Rect::new(25.0, 25.0, 75.0, 75.0).to_path(0.1);

    ctx.fill(FillDraw::new(Rect::new(15.0, 15.0, 85.0, 85.0), GREEN));

    ctx.push_clip_layer(&clip, Affine::IDENTITY);
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(15.0, 15.0, 85.0, 85.0), BLUE));
    ctx.push_blend_layer(BlendMode::new(Mix::Multiply, Compose::SrcOver));
    ctx.fill(FillDraw::new(
        Rect::new(15.0, 15.0, 85.0, 85.0),
        RED.with_alpha(0.7),
    ));
    ctx.pop_layer();
    ctx.pop_layer();
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 3)]
fn filter_with_non_rect_clip(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(7.0, EdgeMode::None));
    let clip = Circle::new((50.0, 50.0), 30.0).to_path(0.1);

    ctx.push_clip_layer(&clip, Affine::IDENTITY);
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(25.0, 25.0, 75.0, 75.0), ROYAL_BLUE));
    ctx.pop_layer();
    ctx.pop_layer();
}

// An RTX 4090 on Windows needs one level more GPU tolerance.
// See <https://github.com/linebender/vello/pull/1608>
#[vello_test(skip_multithreaded, windows(gpu_tolerance = 1))]
fn filter_drop_shadow_inside_clip(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: 20.0,
        dy: 20.0,
        std_deviation: 3.0,
        color: BLACK,
        edge_mode: EdgeMode::default(),
    });
    let clip = Rect::new(15.0, 15.0, 85.0, 85.0).to_path(0.1);

    ctx.push_clip_layer(&clip, Affine::IDENTITY);
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(25.0, 25.0, 65.0, 65.0), PURPLE));
    ctx.pop_layer();
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn filter_sequential_clip_layers(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::Offset { dx: 0.0, dy: 0.0 });

    let clip1 = Rect::new(15.0, 15.0, 45.0, 45.0).to_path(0.1);
    ctx.push_clip_layer(&clip1, Affine::IDENTITY);
    ctx.push_filter_layer(filter.clone(), Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(15.0, 15.0, 45.0, 45.0), RED));
    ctx.pop_layer();
    ctx.pop_layer();

    let clip2 = Rect::new(55.0, 55.0, 85.0, 85.0).to_path(0.1);
    ctx.push_clip_layer(&clip2, Affine::IDENTITY);
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(55.0, 55.0, 85.0, 85.0), BLUE));
    ctx.pop_layer();
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn filter_with_out_of_bounds_clip(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(2.0, EdgeMode::None));
    let clip = Rect::new(-20.0, -20.0, 30.0, 30.0).to_path(0.1);

    ctx.push_clip_layer(&clip, Affine::IDENTITY);
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(15.0, 15.0, 85.0, 85.0), RED));
    ctx.pop_layer();
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 2)]
fn filter_with_inner_clip_layer(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(5.0, EdgeMode::None));
    let clip = Rect::new(30.0, 30.0, 70.0, 70.0).to_path(0.1);

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.push_clip_layer(&clip, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 100.0, 100.0), RED));
    ctx.pop_layer();
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn filter_with_inner_clip_shifted(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::Offset { dx: 0.0, dy: 0.0 });
    let clip = Rect::new(25.0, 25.0, 75.0, 75.0).to_path(0.1);

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.push_clip_layer(&clip, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(25.0, 25.0, 75.0, 75.0), BLUE));
    ctx.pop_layer();
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, width = 256, height = 100, gpu_tolerance = 2)]
fn filter_gaussian_blur_edge_mode_none(ctx: &mut impl Renderer) {
    blur_with_edge_mode(ctx, EdgeMode::None);
}

#[vello_test(skip_multithreaded, gpu_tolerance = 3)]
fn filter_with_outer_clip_path(ctx: &mut impl Renderer) {
    let clip_rect = Rect::new(25.0, 25.0, 75.0, 75.0);
    let rect = clip_rect.inflate(5.0, 5.0);
    let blur = Filter::from_primitive(FilterPrimitive::gaussian_blur(5.0, EdgeMode::None));

    ctx.push_clip(clip_rect, Affine::IDENTITY);
    ctx.push_filter_layer(blur, Affine::IDENTITY);
    ctx.fill(FillDraw::new(rect, RED));
    ctx.pop_layer();
    ctx.pop_clip();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 3)]
fn filter_with_outer_scaled_clip_rect(ctx: &mut impl Renderer) {
    let clip_rect = Rect::new(10.0, 20.0, 40.0, 80.0);
    let blur = Filter::from_primitive(FilterPrimitive::gaussian_blur(5.0, EdgeMode::None));

    ctx.push_clip(clip_rect, Affine::scale_non_uniform(2.0, 1.0));
    ctx.push_filter_layer(blur, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(15.0, 15.0, 85.0, 85.0), RED));
    ctx.pop_layer();
    ctx.pop_clip();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 3)]
fn filter_with_outer_rotated_clip_rect(ctx: &mut impl Renderer) {
    let clip_rect = Rect::new(25.0, 25.0, 75.0, 75.0);
    let rect = clip_rect.inflate(15.0, 15.0);
    let blur = Filter::from_primitive(FilterPrimitive::gaussian_blur(5.0, EdgeMode::None));

    ctx.push_clip(
        clip_rect,
        Affine::rotate_about(std::f64::consts::PI / 4.0, Point::new(50.0, 50.0)),
    );
    ctx.push_filter_layer(blur, Affine::IDENTITY);
    ctx.fill(FillDraw::new(rect, RED));
    ctx.pop_layer();
    ctx.pop_clip();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 3)]
fn filter_with_inner_clip_path(ctx: &mut impl Renderer) {
    let clip_rect = Rect::new(25.0, 25.0, 75.0, 75.0);
    let rect = clip_rect.inflate(5.0, 5.0);
    let blur = Filter::from_primitive(FilterPrimitive::gaussian_blur(5.0, EdgeMode::None));

    ctx.push_filter_layer(blur, Affine::IDENTITY);
    ctx.push_clip(clip_rect, Affine::IDENTITY);
    ctx.fill(FillDraw::new(rect, RED));
    ctx.pop_clip();
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 1)]
fn filter_nested_with_outer_clip_path(ctx: &mut impl Renderer) {
    let shape = Circle::new((40.0, 40.0), 20.0).to_path(0.1);
    let clip_rect = Rect::new(20.0, 20.0, 60.0, 60.0).to_path(0.1);
    let blur = Filter::from_primitive(FilterPrimitive::gaussian_blur(2.5, EdgeMode::None));
    let shadow = Filter::from_primitive(FilterPrimitive::DropShadow {
        dx: 20.0,
        dy: 20.0,
        std_deviation: 2.5,
        color: AlphaColor::from_rgba8(0, 0, 0, 255),
        edge_mode: EdgeMode::None,
    });

    ctx.push_clip(&clip_rect, Affine::IDENTITY);
    ctx.push_filter_layer(blur, Affine::IDENTITY);
    ctx.push_filter_layer(shadow, Affine::IDENTITY);
    ctx.fill(FillDraw::new(&shape, RED));
    ctx.pop_layer();
    ctx.pop_layer();
    ctx.pop_clip();
}

// An RTX 3090 Ti on Windows needs one level more GPU tolerance, through wgpu and in WebGL.
// See <https://github.com/linebender/vello/issues/2084>
#[vello_test(
    skip_multithreaded,
    windows(gpu_tolerance = 1),
    wasm(gpu_tolerance = 1)
)]
fn filter_with_clip_rects_outside_of_viewport(ctx: &mut impl Renderer) {
    // This test draws 100x100 rectangles at the border of each viewport side, with a drop
    // shadow that moves them into the viewport. Each is clipped to a 10x60 (or 60x10)
    // rectangle where its shadow lands, so the visible output depends on content outside the
    // viewport on all four sides.

    for (i, color) in [GREEN, BLUE, RED, YELLOW].into_iter().enumerate() {
        let horizontal = i % 2 == 0;
        let positive_side = i >= 2;
        let sign = if positive_side { 1.0 } else { -1.0 };
        let side0 = if positive_side { 100.0 } else { -100.0 };
        let side1 = if positive_side { 200.0 } else { 0.0 };
        let clip_center = 50.0 + sign * 100.0;
        let offset: f32 = if positive_side { -65.0 } else { 65.0 };
        let (rect, clip_rect, dx, dy) = if horizontal {
            (
                Rect::new(side0, 0.0, side1, 100.0),
                Rect::new(clip_center - 5.0, 20.0, clip_center + 5.0, 80.0),
                offset,
                0.0,
            )
        } else {
            (
                Rect::new(0.0, side0, 100.0, side1),
                Rect::new(20.0, clip_center - 5.0, 80.0, clip_center + 5.0),
                0.0,
                offset,
            )
        };
        let filter = Filter::from_primitive(FilterPrimitive::DropShadow {
            dx,
            dy,
            std_deviation: 2.0,
            color,
            edge_mode: EdgeMode::None,
        });
        let landing = clip_rect + Vec2::new(f64::from(dx), f64::from(dy));
        ctx.push_clip(landing, Affine::IDENTITY);
        ctx.push_filter_layer(filter, Affine::IDENTITY);
        ctx.fill(FillDraw::new(rect, BLACK));
        ctx.pop_layer();
        ctx.pop_clip();
    }
}

#[vello_test(
    skip_multithreaded,
    width = 600,
    height = 450,
    cpu_u8_tolerance = 1,
    gpu_tolerance = 2
)]
fn filter_expansion_grid(ctx: &mut impl Renderer) {
    #[derive(Clone, Copy)]
    enum ExpansionFilter {
        Blur {
            std_deviation: f32,
        },
        DropShadow {
            dx: f32,
            dy: f32,
            std_deviation: f32,
            shadow_only: bool,
        },
    }

    #[derive(Clone, Copy)]
    struct ExpansionCase {
        filter: ExpansionFilter,
        rotation_degrees: f64,
        scale: (f64, f64),
    }

    const fn expansion_blur(
        std_deviation: f32,
        rotation_degrees: f64,
        scale: (f64, f64),
    ) -> ExpansionCase {
        ExpansionCase {
            filter: ExpansionFilter::Blur { std_deviation },
            rotation_degrees,
            scale,
        }
    }

    const fn expansion_shadow(
        dx: f32,
        dy: f32,
        std_deviation: f32,
        shadow_only: bool,
        rotation_degrees: f64,
        scale: (f64, f64),
    ) -> ExpansionCase {
        ExpansionCase {
            filter: ExpansionFilter::DropShadow {
                dx,
                dy,
                std_deviation,
                shadow_only,
            },
            rotation_degrees,
            scale,
        }
    }

    fn draw_expansion_case(ctx: &mut impl Renderer, case: ExpansionCase, center: (f64, f64)) {
        const RADIUS: f64 = 16.0;
        const CONTENT_BOUNDS: Rect = Rect::new(-RADIUS, -RADIUS, RADIUS, RADIUS);

        let filter = match case.filter {
            ExpansionFilter::Blur { std_deviation } => Filter::from_primitive(
                FilterPrimitive::gaussian_blur(std_deviation, EdgeMode::None),
            ),
            ExpansionFilter::DropShadow {
                dx,
                dy,
                std_deviation,
                shadow_only,
            } => {
                let color = AlphaColor::from_rgba8(0, 0, 0, 180);
                let primitive = if shadow_only {
                    FilterPrimitive::DropShadowOnly {
                        dx,
                        dy,
                        std_deviation,
                        color,
                        edge_mode: EdgeMode::None,
                    }
                } else {
                    FilterPrimitive::DropShadow {
                        dx,
                        dy,
                        std_deviation,
                        color,
                        edge_mode: EdgeMode::None,
                    }
                };
                Filter::from_primitive(primitive)
            }
        };

        let transform = Affine::translate(center)
            * Affine::rotate(case.rotation_degrees.to_radians())
            * Affine::scale_non_uniform(case.scale.0, case.scale.1);

        let circle = Circle::new((0.0, 0.0), RADIUS).to_path(0.1);

        ctx.push_filter_layer(filter.clone(), transform);
        ctx.fill(FillDraw::new(&circle, ROYAL_BLUE).with_transform(transform));
        ctx.pop_layer();

        let content_bounds = transform.transform_rect_bbox(CONTENT_BOUNDS);
        let expand = |expansion: Rect| {
            Rect::new(
                content_bounds.x0 + expansion.x0,
                content_bounds.y0 + expansion.y0,
                content_bounds.x1 + expansion.x1,
                content_bounds.y1 + expansion.y1,
            )
        };
        let source_bounds = expand(filter.source_expansion(&transform));
        let filter_bounds = expand(filter.filter_expansion(&transform));

        let stroke = Stroke::new(0.75);
        ctx.stroke(StrokeDraw::new(&source_bounds.to_path(0.1), &stroke, RED));
        ctx.stroke(StrokeDraw::new(&filter_bounds.to_path(0.1), &stroke, GREEN));
    }

    const CASES: [ExpansionCase; 12] = [
        expansion_blur(1.0, 0.0, (1.0, 1.0)),
        expansion_blur(4.0, 0.0, (1.0, 1.0)),
        expansion_blur(8.0, 0.0, (1.0, 1.0)),
        expansion_shadow(0.0, 0.0, 4.0, false, 0.0, (1.0, 1.0)),
        expansion_shadow(16.0, 0.0, 2.0, false, 0.0, (1.0, 1.0)),
        expansion_shadow(0.0, 16.0, 4.0, false, 0.0, (1.0, 1.0)),
        expansion_shadow(-16.0, -12.0, 6.0, false, 0.0, (1.0, 1.0)),
        expansion_shadow(14.0, -14.0, 3.0, false, 0.0, (1.0, 1.0)),
        expansion_blur(5.0, 30.0, (1.0, 1.0)),
        expansion_shadow(16.0, 8.0, 4.0, false, 0.0, (1.35, 0.65)),
        expansion_shadow(-14.0, 12.0, 5.0, true, -30.0, (1.0, 1.0)),
        expansion_shadow(12.0, 16.0, 7.0, true, 45.0, (0.75, 1.25)),
    ];

    const COLUMNS: usize = 4;
    const CELL_WIDTH: f64 = 150.0;
    const CELL_HEIGHT: f64 = 150.0;

    for (index, case) in CASES.into_iter().enumerate() {
        let column = index % COLUMNS;
        let row = index / COLUMNS;
        let center = (
            (column as f64 + 0.5) * CELL_WIDTH,
            (row as f64 + 0.5) * CELL_HEIGHT,
        );
        draw_expansion_case(ctx, case, center);
    }
}

#[vello_test(skip_multithreaded, gpu_tolerance = 2)]
fn filter_with_clip_and_inner_clip(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::gaussian_blur(10.0, EdgeMode::None));
    let clip1 = Rect::new(25.0, 25.0, 75.0, 75.0).to_path(0.1);
    let clip2 = Rect::new(30.0, 30.0, 70.0, 70.0).to_path(0.1);

    ctx.push_layer(
        Layer::default().with_clip(&clip1).with_filter(filter),
        Affine::IDENTITY,
    );
    ctx.push_clip_layer(&clip2, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 100.0, 100.0), RED));
    ctx.pop_layer();
    ctx.pop_layer();
}

fn chain_drop_shadow(dx: f32, dy: f32, std_deviation: f32) -> FilterPrimitive {
    FilterPrimitive::DropShadow {
        dx,
        dy,
        std_deviation,
        color: BLACK.with_alpha(0.6),
        edge_mode: EdgeMode::None,
    }
}

#[vello_test(skip_multithreaded, gpu_tolerance = 1)]
fn filter_chain_offset_drop_shadow(ctx: &mut impl Renderer) {
    let filter = filter_chain([
        FilterPrimitive::Offset { dx: 12.0, dy: -8.0 },
        chain_drop_shadow(6.0, 6.0, 2.0),
    ]);

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(
        &circular_star(Point::new(40.0, 56.0), 5, 12.0, 28.0),
        TOMATO,
    ));
    ctx.pop_layer();
}

#[vello_test(width = 220, height = 110, skip_multithreaded, gpu_tolerance = 4)]
fn filter_chain_three_drop_shadows(ctx: &mut impl Renderer) {
    let font_size: f32 = 56_f32;
    let (font, glyphs) = layout_glyphs_roboto("Glow", font_size);
    let glow = |std_deviation| FilterPrimitive::DropShadow {
        dx: 0.0,
        dy: 0.0,
        std_deviation,
        color: DEEP_PINK,
        edge_mode: EdgeMode::None,
    };

    ctx.push_filter_layer(
        filter_chain([glow(1.5), glow(4.0), glow(8.0)]),
        Affine::IDENTITY,
    );
    ctx.glyph_run(&font, DEEP_PINK, Affine::translate((40.0, 74.0)))
        .font_size(font_size)
        .hint(true)
        .fill_glyphs(glyphs.into_iter())
        .unwrap();
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 1)]
fn filter_chain_offset_shadow_only_offset(ctx: &mut impl Renderer) {
    let filter = filter_chain([
        FilterPrimitive::Offset { dx: 4.0, dy: 4.0 },
        FilterPrimitive::DropShadowOnly {
            dx: 10.0,
            dy: 10.0,
            std_deviation: 3.0,
            color: PURPLE,
            edge_mode: EdgeMode::None,
        },
        FilterPrimitive::Offset { dx: -8.0, dy: 0.0 },
    ]);

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(24.0, 24.0, 60.0, 60.0), LIME));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 3)]
fn filter_chain_transformed(ctx: &mut impl Renderer) {
    let filter = filter_chain([
        FilterPrimitive::Offset { dx: 6.0, dy: 0.0 },
        FilterPrimitive::gaussian_blur(1.0, EdgeMode::None),
        chain_drop_shadow(4.0, 4.0, 1.0),
    ]);

    let transform = Affine::translate((46.0, 46.0))
        * Affine::rotate(std::f64::consts::PI / 6.0)
        * Affine::scale_non_uniform(1.5, 1.0);
    ctx.push_filter_layer(filter, transform);
    ctx.fill(FillDraw::new(Rect::new(-16.0, -12.0, 16.0, 12.0), TOMATO).with_transform(transform));
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 1)]
fn filter_in_clip_rect_drop_shadow_of_outside_source(ctx: &mut impl Renderer) {
    ctx.push_clip(Rect::new(40.0, 40.0, 80.0, 80.0), Affine::IDENTITY);
    ctx.push_filter_layer(
        Filter::from_primitive(FilterPrimitive::DropShadow {
            dx: 40.0,
            dy: 40.0,
            std_deviation: 2.0,
            color: ROYAL_BLUE,
            edge_mode: EdgeMode::None,
        }),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(Rect::new(5.0, 5.0, 25.0, 25.0), TOMATO));
    ctx.pop_layer();
    ctx.pop_clip();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 2)]
fn filter_layer_with_clip_path_in_clip_rect(ctx: &mut impl Renderer) {
    ctx.push_clip(Rect::new(0.0, 0.0, 60.0, 100.0), Affine::IDENTITY);
    ctx.push_layer(
        Layer::default()
            .with_clip(&Circle::new((50.0, 50.0), 35.0).to_path(0.1))
            .with_filter(Filter::from_primitive(FilterPrimitive::gaussian_blur(
                3.0,
                EdgeMode::None,
            ))),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(
        Rect::new(15.0, 15.0, 85.0, 85.0),
        REBECCA_PURPLE,
    ));
    ctx.pop_layer();
    ctx.pop_clip();
}

#[vello_test(skip_multithreaded)]
fn filter_layer_in_clip_outside_blend_layer_clip_path(ctx: &mut impl Renderer) {
    let triangle = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| {
        let mut path = BezPath::new();
        path.move_to(a);
        path.line_to(b);
        path.line_to(c);
        path.close_path();
        path
    };
    ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 100.0, 100.0), YELLOW));
    ctx.push_layer(
        Layer::default()
            .with_clip(&triangle((112.0, 63.0), (22.0, 0.0), (65.0, 14.0)))
            .with_blend_mode(BlendMode::new(Mix::Multiply, Compose::SrcOver)),
        Affine::IDENTITY,
    );
    ctx.push_clip(
        &Circle::new((-8.35, 41.42), 22.88).to_path(0.1),
        Affine::IDENTITY,
    );
    ctx.push_filter_layer(
        Filter::from_primitive(FilterPrimitive::gaussian_blur(2.0, EdgeMode::None)),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(
        &triangle((78.75, 19.23), (6.72, 80.3), (86.57, 51.61)),
        BLUE,
    ));
    ctx.pop_layer();
    ctx.pop_clip();
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn filter_in_fractional_clip_rect(ctx: &mut impl Renderer) {
    ctx.push_clip(Rect::new(10.5, 10.5, 50.5, 50.5), Affine::IDENTITY);
    ctx.push_filter_layer(
        Filter::from_primitive(FilterPrimitive::Offset { dx: 8.0, dy: 8.0 }),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(
        Rect::new(0.0, 0.0, 100.0, 100.0),
        REBECCA_PURPLE,
    ));
    ctx.pop_layer();
    ctx.pop_clip();
}

#[vello_test(skip_multithreaded)]
fn filter_in_clip_rect_partly_outside_viewport(ctx: &mut impl Renderer) {
    ctx.push_clip(Rect::new(-50.0, 20.0, 50.0, 80.0), Affine::IDENTITY);
    ctx.push_filter_layer(
        Filter::from_primitive(FilterPrimitive::Offset { dx: 32.0, dy: 0.0 }),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(Rect::new(-40.0, 30.0, 10.0, 70.0), TOMATO));
    ctx.pop_layer();
    ctx.pop_clip();
}

#[vello_test(skip_multithreaded, gpu_tolerance = 2)]
fn filter_transformed_in_clip_path(ctx: &mut impl Renderer) {
    ctx.push_clip(
        &Circle::new((50.0, 50.0), 35.0).to_path(0.1),
        Affine::IDENTITY,
    );
    let transform = Affine::scale(1.5);
    ctx.push_filter_layer(
        Filter::from_primitive(FilterPrimitive::gaussian_blur(2.0, EdgeMode::None)),
        transform,
    );
    ctx.fill(
        FillDraw::new(Rect::new(10.0, 10.0, 50.0, 50.0), REBECCA_PURPLE).with_transform(transform),
    );
    ctx.pop_layer();
    ctx.pop_clip();
}

fn disc_mask(x: f64, y: f64) -> vello_common::mask::Mask {
    let settings = vello_cpu::RenderSettings {
        level: vello_cpu::Level::baseline(),
        num_threads: 0,
    };
    let mut mask_ctx = vello_cpu::RenderContext::new_with(100, 100, settings);
    let mut mask_pix = vello_cpu::Pixmap::new(100, 100);
    mask_ctx.fill(FillDraw::new(
        &Circle::new((x, y), 20.0).to_path(0.1),
        BLACK,
    ));
    mask_ctx.render(&mut mask_pix, &mut vello_cpu::Resources::new());
    vello_common::mask::Mask::new_alpha(&mask_pix)
}

#[vello_test(skip_multithreaded)]
fn filter_nested_mask_layer(ctx: &mut impl Renderer) {
    let blur = Filter::from_primitive(FilterPrimitive::GaussianBlur {
        std_deviation_x: 1.0,
        std_deviation_y: 1.0,
        edge_mode: EdgeMode::None,
    });
    let offset = Filter::from_primitive(FilterPrimitive::Offset { dx: 10.0, dy: 5.0 });
    ctx.push_filter_layer(blur, Affine::IDENTITY);
    ctx.push_filter_layer(offset, Affine::IDENTITY);
    ctx.push_mask_layer(&disc_mask(40.0, 45.0));
    ctx.fill(FillDraw::new(
        Rect::from_center_size((40.0, 45.0), (50.0, 50.0)),
        RED,
    ));
    ctx.pop_layer();
    ctx.pop_layer();
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded)]
fn filter_masked_filter_layer_nested(ctx: &mut impl Renderer) {
    let blur = Filter::from_primitive(FilterPrimitive::GaussianBlur {
        std_deviation_x: 1.0,
        std_deviation_y: 1.0,
        edge_mode: EdgeMode::None,
    });
    let offset = Filter::from_primitive(FilterPrimitive::Offset { dx: 10.0, dy: 5.0 });
    let mask = disc_mask(50.0, 50.0);
    ctx.push_filter_layer(blur, Affine::IDENTITY);
    ctx.push_layer(
        Layer::default().with_filter(offset).with_mask(&mask),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(
        Rect::from_center_size((40.0, 45.0), (50.0, 50.0)),
        RED,
    ));
    ctx.pop_layer();
    ctx.pop_layer();
}

#[vello_test(skip_multithreaded, skip_gpu)]
fn filter_offset_mask_non_isolated(ctx: &mut impl Renderer) {
    let filter = Filter::from_primitive(FilterPrimitive::Offset { dx: 10.0, dy: 5.0 });
    let mask = disc_mask(40.0, 45.0);
    let gradient = Gradient {
        kind: LinearGradientPosition {
            start: Point::new(40.0, 20.0),
            end: Point::new(65.0, 20.0),
        }
        .into(),
        stops: stops_blue_green_red_yellow(),
        ..Default::default()
    };
    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(15.0, 20.0, 40.0, 70.0), RED).with_mask(&mask));
    ctx.fill(FillDraw::new(Rect::new(40.0, 20.0, 65.0, 70.0), &gradient).with_mask(&mask));
    ctx.pop_layer();
}

/// The colored shadow shows whether each matrix runs before or after the drop shadow.
#[vello_test(skip_multithreaded, gpu_tolerance = 1)]
fn filter_chain_color_matrix_drop_shadow(ctx: &mut impl Renderer) {
    let filter = filter_chain([
        // Rotates the color channels and adds red, which needs the unpremultiplied color.
        FilterPrimitive::ColorMatrix {
            matrix: [
                0.0, 1.0, 0.0, 0.0, 0.2, //
                0.0, 0.0, 1.0, 0.0, 0.0, //
                1.0, 0.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 1.0, 0.0,
            ],
        },
        FilterPrimitive::DropShadow {
            dx: 6.0,
            dy: 6.0,
            std_deviation: 2.0,
            color: ROYAL_BLUE.with_alpha(0.6),
            edge_mode: EdgeMode::None,
        },
        FilterPrimitive::ColorMatrix {
            matrix: matrices::SEPIA,
        },
    ]);

    ctx.push_filter_layer(filter, Affine::IDENTITY);
    ctx.fill(FillDraw::new(Rect::new(20.0, 20.0, 64.0, 64.0), TOMATO));
    ctx.pop_layer();
}
