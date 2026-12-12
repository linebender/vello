// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests for basic functionality.

use crate::renderer::Renderer;
use crate::util::default_stroke;
use crate::util::{
    circular_star, crossed_line_star, layout_glyphs_roboto, miter_stroke_2, stops_green_blue,
};
use std::f64::consts::PI;
use vello_common::blurred_rounded_rect::BlurredRoundedRect;
use vello_common::color::palette::css::{
    BEIGE, BLUE, DARK_BLUE, GREEN, LIME, MAROON, REBECCA_PURPLE, RED, TRANSPARENT,
};
use vello_common::draw::{BlurredRoundedRectDraw, Clip, FillDraw, StrokeDraw};
use vello_common::kurbo::{Affine, BezPath, Circle, Join, Point, Rect, Shape, Stroke};
use vello_common::peniko::{Fill, Gradient};
use vello_cpu::color::palette::css::BLACK;
use vello_cpu::peniko::LinearGradientPosition;
use vello_cpu::{
    Glyph, Level, Pixmap, RasterizerSettings, RenderContext, RenderMode, RenderSettings, TargetInit,
};
use vello_dev_macros::vello_test;

#[vello_test(width = 8, height = 8)]
fn full_cover_1(ctx: &mut impl Renderer) {
    ctx.fill(FillDraw::new(
        &Rect::new(0.0, 0.0, 8.0, 8.0).to_path(0.1),
        BEIGE,
    ));
}

#[vello_test(transparent)]
fn transparent_paint(ctx: &mut impl Renderer) {
    let path = {
        let mut path = BezPath::new();
        path.move_to((5.0, 5.0));
        path.line_to((95.0, 50.0));
        path.line_to((5.0, 95.0));
        path.close_path();

        path
    };

    ctx.fill(FillDraw::new(&path, TRANSPARENT));
    ctx.stroke(StrokeDraw::new(&path, &default_stroke(), TRANSPARENT));
}

#[vello_test]
fn filled_triangle(ctx: &mut impl Renderer) {
    let path = {
        let mut path = BezPath::new();
        path.move_to((5.0, 5.0));
        path.line_to((95.0, 50.0));
        path.line_to((5.0, 95.0));
        path.close_path();

        path
    };

    ctx.fill(FillDraw::new(&path, LIME));
}

#[vello_test]
fn stroked_triangle(ctx: &mut impl Renderer) {
    let path = {
        let mut path = BezPath::new();
        path.move_to((5.0, 5.0));
        path.line_to((95.0, 50.0));
        path.line_to((5.0, 95.0));
        path.close_path();

        path
    };

    ctx.stroke(StrokeDraw::new(&path, &Stroke::new(3.0), LIME));
}

#[vello_test(webgl_texture)]
fn filled_circle(ctx: &mut impl Renderer) {
    let circle = Circle::new((50.0, 50.0), 45.0);
    ctx.fill(FillDraw::new(&circle.to_path(0.1), LIME));
}

#[vello_test]
fn filled_overflowing_circle(ctx: &mut impl Renderer) {
    let circle = Circle::new((50.0, 50.0), 50.0 + 1.0);

    ctx.fill(FillDraw::new(&circle.to_path(0.1), LIME));
}

#[vello_test]
fn filled_fully_overflowing_circle(ctx: &mut impl Renderer) {
    let circle = Circle::new((50.0, 50.0), 80.0);

    ctx.fill(FillDraw::new(&circle.to_path(0.1), LIME));
}

#[vello_test]
fn filled_circle_with_opacity(ctx: &mut impl Renderer) {
    let circle = Circle::new((50.0, 50.0), 45.0);

    ctx.fill(FillDraw::new(
        &circle.to_path(0.1),
        REBECCA_PURPLE.with_alpha(0.5),
    ));
}

#[vello_test(cpu_u8_tolerance = 1, gpu_no_depth)]
fn filled_overlapping_circles(ctx: &mut impl Renderer) {
    for e in [(35.0, 35.0, RED), (65.0, 35.0, GREEN), (50.0, 65.0, BLUE)] {
        let circle = Circle::new((e.0, e.1), 30.0);
        ctx.fill(FillDraw::new(&circle.to_path(0.1), e.2.with_alpha(0.5)));
    }
}

#[vello_test]
fn stroked_circle(ctx: &mut impl Renderer) {
    let circle = Circle::new((50.0, 50.0), 45.0);
    let stroke = Stroke::new(3.0);

    ctx.stroke(StrokeDraw::new(&circle.to_path(0.1), &stroke, LIME));
}

/// Requires winding of the first row of tiles to be calculated correctly for vertical lines.
#[vello_test(width = 10, height = 10)]
fn rectangle_above_viewport(ctx: &mut impl Renderer) {
    let rect = Rect::new(2.0, -5.0, 8.0, 8.0);

    ctx.fill(FillDraw::new(rect, REBECCA_PURPLE.with_alpha(0.5)));
}

/// Requires winding of the first row of tiles to be calculated correctly for sloped lines.
#[vello_test(width = 10, height = 10)]
fn triangle_above_and_wider_than_viewport(ctx: &mut impl Renderer) {
    let path = {
        let mut path = BezPath::new();
        path.move_to((5.0, -5.0));
        path.line_to((14., 6.));
        path.line_to((-8., 6.));
        path.close_path();

        path
    };

    ctx.fill(FillDraw::new(&path, REBECCA_PURPLE.with_alpha(0.5)));
}

/// Requires winding and pixel coverage to be calculated correctly for tiles preceding the
/// viewport in scan direction.
#[vello_test(width = 10, height = 10)]
fn rectangle_left_of_viewport(ctx: &mut impl Renderer) {
    let rect = Rect::new(-4.0, 3.0, 1.0, 8.0);

    ctx.fill(FillDraw::new(rect, REBECCA_PURPLE.with_alpha(0.5)));
}

#[vello_test]
fn filling_nonzero_rule(ctx: &mut impl Renderer) {
    let star = crossed_line_star();

    ctx.fill(FillDraw::new(&star, MAROON));
}

#[vello_test]
fn filling_evenodd_rule(ctx: &mut impl Renderer) {
    let star = crossed_line_star();

    ctx.fill(FillDraw::new(&star, MAROON).with_fill_rule(Fill::EvenOdd));
}

#[vello_test(width = 30, height = 20)]
fn filled_aligned_rect(ctx: &mut impl Renderer) {
    let rect = Rect::new(1.0, 1.0, 29.0, 19.0);

    ctx.fill(FillDraw::new(rect, REBECCA_PURPLE.with_alpha(0.5)));
}

#[vello_test(width = 100, height = 100)]
fn filled_inverted_rect(ctx: &mut impl Renderer) {
    let rect = Rect::new(80.0, 80.0, 20.0, 20.0);

    ctx.fill(FillDraw::new(rect, REBECCA_PURPLE));
}

#[vello_test(width = 100, height = 100)]
fn filled_inverted_rect_gradient(ctx: &mut impl Renderer) {
    // Gradient paint should not be affected by the rect inversion.
    let rect = Rect::new(80.0, 80.0, 20.0, 20.0);
    let gradient = Gradient {
        kind: LinearGradientPosition {
            start: Point::new(20.0, 20.0),
            end: Point::new(80.0, 20.0),
        }
        .into(),
        stops: stops_green_blue(),
        ..Default::default()
    };

    ctx.fill(FillDraw::new(rect, &gradient));
}

#[vello_test(width = 100, height = 100)]
fn filled_inverted_rect_rotated(ctx: &mut impl Renderer) {
    let rect = Rect::new(80.0, 80.0, 20.0, 20.0);

    ctx.fill(
        FillDraw::new(rect, REBECCA_PURPLE).with_transform(Affine::rotate_about(
            45.0 * PI / 180.0,
            Point::new(50.0, 50.0),
        )),
    );
}

#[vello_test(width = 30, height = 30)]
fn stroked_unaligned_rect(ctx: &mut impl Renderer) {
    let rect = Rect::new(5.0, 5.0, 25.0, 25.0);
    let stroke = Stroke {
        width: 1.0,
        join: Join::Miter,
        ..Default::default()
    };

    ctx.stroke(StrokeDraw::new(
        rect,
        &stroke,
        REBECCA_PURPLE.with_alpha(0.5),
    ));
}

#[vello_test(width = 30, height = 30)]
fn stroked_unaligned_rect_as_path(ctx: &mut impl Renderer) {
    let rect = Rect::new(5.0, 5.0, 25.0, 25.0).to_path(0.1);
    let stroke = Stroke {
        width: 1.0,
        join: Join::Miter,
        ..Default::default()
    };

    ctx.stroke(StrokeDraw::new(
        &rect,
        &stroke,
        REBECCA_PURPLE.with_alpha(0.5),
    ));
}

#[vello_test(width = 30, height = 30)]
fn stroked_aligned_rect(ctx: &mut impl Renderer) {
    let rect = Rect::new(5.0, 5.0, 25.0, 25.0);
    let stroke = miter_stroke_2();

    ctx.stroke(StrokeDraw::new(
        rect,
        &stroke,
        REBECCA_PURPLE.with_alpha(0.5),
    ));
}

#[vello_test(width = 30, height = 30)]
fn overflowing_stroked_rect(ctx: &mut impl Renderer) {
    let rect = Rect::new(12.5, 12.5, 17.5, 17.5);
    let stroke = Stroke {
        width: 5.0,
        join: Join::Miter,
        ..Default::default()
    };

    ctx.stroke(StrokeDraw::new(
        rect,
        &stroke,
        REBECCA_PURPLE.with_alpha(0.5),
    ));
}

#[vello_test(width = 30, height = 30)]
fn round_stroked_rect(ctx: &mut impl Renderer) {
    let rect = Rect::new(5.0, 5.0, 25.0, 25.0);
    let stroke = Stroke::new(3.0);

    ctx.stroke(StrokeDraw::new(
        rect,
        &stroke,
        REBECCA_PURPLE.with_alpha(0.5),
    ));
}

#[vello_test(width = 30, height = 30)]
fn bevel_stroked_rect(ctx: &mut impl Renderer) {
    let rect = Rect::new(5.0, 5.0, 25.0, 25.0);
    let stroke = Stroke {
        width: 3.0,
        join: Join::Bevel,
        ..Default::default()
    };

    ctx.stroke(StrokeDraw::new(
        rect,
        &stroke,
        REBECCA_PURPLE.with_alpha(0.5),
    ));
}

#[vello_test(width = 30, height = 20)]
fn filled_unaligned_rect(ctx: &mut impl Renderer) {
    let rect = Rect::new(1.5, 1.5, 28.5, 18.5);

    ctx.fill(FillDraw::new(rect, REBECCA_PURPLE.with_alpha(0.5)));
}

#[vello_test(width = 48, height = 48, gpu_no_depth)]
fn filled_rect_fractional_edges(ctx: &mut impl Renderer) {
    // Edges less than half an alpha step inside the pixel grid.
    for (x, y) in [(1.0, 1.0), (4.0, 1.0), (1.0, 4.0), (4.0, 4.0)] {
        let rect = Rect::new(x + 0.0019, y + 0.0019, x + 0.9981, y + 0.9981);
        ctx.fill(FillDraw::new(rect, BLACK));
    }
    ctx.fill(FillDraw::new(Rect::new(8.25, 1.5, 14.875, 6.125), BLACK));
    ctx.fill(FillDraw::new(Rect::new(17.3, 1.0, 17.7, 6.625), BLACK));
    // Large enough to be split into five parts.
    ctx.fill(FillDraw::new(Rect::new(3.125, 9.5, 44.625, 45.75), BLACK));
}

#[vello_test(width = 30, height = 30)]
fn filled_transformed_rect_1(ctx: &mut impl Renderer) {
    let rect = Rect::new(0.0, 0.0, 10.0, 10.0);

    ctx.fill(
        FillDraw::new(rect, REBECCA_PURPLE.with_alpha(0.5))
            .with_transform(Affine::translate((10.0, 10.0))),
    );
}

#[vello_test(width = 30, height = 30)]
fn filled_transformed_rect_2(ctx: &mut impl Renderer) {
    let rect = Rect::new(5.0, 5.0, 10.0, 10.0);

    ctx.fill(
        FillDraw::new(rect, REBECCA_PURPLE.with_alpha(0.5)).with_transform(Affine::scale(2.0)),
    );
}

#[vello_test(width = 30, height = 30)]
fn filled_transformed_rect_3(ctx: &mut impl Renderer) {
    let rect = Rect::new(0.0, 0.0, 10.0, 10.0);

    ctx.fill(
        FillDraw::new(rect, REBECCA_PURPLE.with_alpha(0.5))
            .with_transform(Affine::new([2.0, 0.0, 0.0, 2.0, 5.0, 5.0])),
    );
}

#[vello_test(width = 30, height = 30)]
fn filled_transformed_rect_4(ctx: &mut impl Renderer) {
    let rect = Rect::new(10.0, 10.0, 20.0, 20.0);

    ctx.fill(
        FillDraw::new(rect, REBECCA_PURPLE.with_alpha(0.5)).with_transform(Affine::rotate_about(
            45.0 * PI / 180.0,
            Point::new(15.0, 15.0),
        )),
    );
}

#[vello_test(width = 100, height = 100)]
fn blurred_rounded_rect_inverted(ctx: &mut impl Renderer) {
    let rect = Rect::new(80.0, 80.0, 20.0, 20.0);

    ctx.fill_blurred_rounded_rect(BlurredRoundedRectDraw::new(BlurredRoundedRect {
        rect,
        radius: 10.0,
        std_dev: 2.0,
        color: REBECCA_PURPLE,
    }));
}

#[vello_test(width = 30, height = 30)]
fn stroked_transformed_rect_1(ctx: &mut impl Renderer) {
    let rect = Rect::new(0.0, 0.0, 10.0, 10.0);
    let stroke = miter_stroke_2();

    ctx.stroke(
        StrokeDraw::new(rect, &stroke, REBECCA_PURPLE.with_alpha(0.5))
            .with_transform(Affine::translate((10.0, 10.0))),
    );
}

#[vello_test(width = 30, height = 30)]
fn stroked_transformed_rect_2(ctx: &mut impl Renderer) {
    let rect = Rect::new(5.0, 5.0, 10.0, 10.0);
    let stroke = miter_stroke_2();

    ctx.stroke(
        StrokeDraw::new(rect, &stroke, REBECCA_PURPLE.with_alpha(0.5))
            .with_transform(Affine::scale(2.0)),
    );
}

#[vello_test(width = 30, height = 30)]
fn stroked_transformed_rect_3(ctx: &mut impl Renderer) {
    let rect = Rect::new(0.0, 0.0, 10.0, 10.0);
    let stroke = miter_stroke_2();

    ctx.stroke(
        StrokeDraw::new(rect, &stroke, REBECCA_PURPLE.with_alpha(0.5))
            .with_transform(Affine::new([2.0, 0.0, 0.0, 2.0, 5.0, 5.0])),
    );
}

#[vello_test(width = 30, height = 30)]
fn stroked_transformed_rect_4(ctx: &mut impl Renderer) {
    let rect = Rect::new(10.0, 10.0, 20.0, 20.0);
    let stroke = miter_stroke_2();

    ctx.stroke(
        StrokeDraw::new(rect, &stroke, REBECCA_PURPLE.with_alpha(0.5)).with_transform(
            Affine::rotate_about(45.0 * PI / 180.0, Point::new(15.0, 15.0)),
        ),
    );
}

#[vello_test(width = 30, height = 20)]
fn strip_inscribed_rect(ctx: &mut impl Renderer) {
    let rect = Rect::new(1.5, 9.5, 28.5, 11.5);

    ctx.fill(FillDraw::new(rect, REBECCA_PURPLE.with_alpha(0.5)));
}

#[vello_test(width = 5, height = 8)]
fn filled_vertical_hairline_rect(ctx: &mut impl Renderer) {
    let rect = Rect::new(2.25, 0.0, 2.75, 8.0);

    ctx.fill(FillDraw::new(rect, REBECCA_PURPLE.with_alpha(0.5)));
}

#[vello_test(width = 10, height = 10)]
fn filled_vertical_hairline_rect_2(ctx: &mut impl Renderer) {
    let rect = Rect::new(4.5, 0.5, 5.5, 9.5);

    ctx.fill(FillDraw::new(rect, REBECCA_PURPLE.with_alpha(0.5)));
}

#[vello_test]
fn oversized_star(ctx: &mut impl Renderer) {
    // Create a star path that extends beyond the render context boundaries
    // Center it in the middle of the viewport
    let star_path = circular_star(Point::new(50., 50.), 10, 30., 90.);

    ctx.fill(FillDraw::new(&star_path, REBECCA_PURPLE));

    let stroke = Stroke::new(2.0);
    ctx.stroke(StrokeDraw::new(&star_path, &stroke, DARK_BLUE));
}

#[vello_test]
fn filled_gently_s_shaped_cubic(ctx: &mut impl Renderer) {
    // The middle quadratic of this cubic is straight as far as `f32` can tell.
    let mut path = BezPath::new();
    path.move_to((30.0, 10.0));
    path.curve_to((23.0, 40.0), (19.0, 50.0), (12.0, 80.0));
    path.line_to((85.0, 80.0));
    path.line_to((85.0, 10.0));
    path.close_path();

    ctx.fill(FillDraw::new(&path, REBECCA_PURPLE));
}

#[vello_test]
fn no_anti_aliasing(ctx: &mut impl Renderer) {
    let rect = Rect::new(30.0, 30.0, 70.0, 70.0);

    ctx.fill(
        FillDraw::new(rect, REBECCA_PURPLE.with_alpha(0.5))
            .with_transform(Affine::rotate_about(
                45.0 * PI / 180.0,
                Point::new(50.0, 50.0),
            ))
            .with_aliasing_threshold(128),
    );
}

#[vello_test]
fn no_anti_aliasing_clip_path(ctx: &mut impl Renderer) {
    let rect = Rect::new(0.0, 0.0, 100.0, 100.0);
    let star_path = crossed_line_star();

    ctx.push_clip_layer(
        Clip::new(&star_path).with_aliasing_threshold(128),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(rect, REBECCA_PURPLE).with_aliasing_threshold(128));
    ctx.pop_layer();
}

#[vello_test]
fn no_anti_aliasing_mixed_with_anti_aliasing(ctx: &mut impl Renderer) {
    let aliased = Circle::new((28.0, 50.0), 20.0).to_path(0.1);
    let anti_aliased = Circle::new((72.0, 50.0), 20.0).to_path(0.1);

    ctx.fill(FillDraw::new(&aliased, REBECCA_PURPLE).with_aliasing_threshold(128));
    ctx.fill(FillDraw::new(&anti_aliased, REBECCA_PURPLE));
}

#[vello_test]
fn no_anti_aliasing_stroke(ctx: &mut impl Renderer) {
    let circle = Circle::new((50.0, 50.0), 35.0).to_path(0.1);

    ctx.stroke(
        StrokeDraw::new(&circle, &Stroke::new(3.0), REBECCA_PURPLE).with_aliasing_threshold(128),
    );
}

#[vello_test]
fn no_anti_aliasing_non_isolated_clip(ctx: &mut impl Renderer) {
    let rect = Rect::new(0.0, 0.0, 100.0, 100.0);
    let star_path = crossed_line_star();

    ctx.push_clip(
        Clip::new(&star_path).with_aliasing_threshold(128),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(rect, REBECCA_PURPLE));
    ctx.pop_clip();
}

#[vello_test(diff_pixels = 1)]
fn stroke_scaled(ctx: &mut impl Renderer) {
    let mut path = BezPath::new();
    path.move_to((0.0, 0.0));
    path.curve_to((0.25, 1.0), (0.75, 1.0), (1.0, 0.0));

    // This path should be more or less completely covered.
    let mut stroke = Stroke::new(10.0);
    ctx.stroke(StrokeDraw::new(
        &(Affine::scale(100.0) * path.clone()),
        &stroke,
        RED,
    ));

    stroke = Stroke::new(0.1);
    ctx.stroke(StrokeDraw::new(&path, &stroke, LIME).with_transform(Affine::scale(100.0)));
}

// Subpaths without an explicit `MoveTo` after a `ClosePath` should start at the initial point of
// the previous subpath, and unclosed subpaths should get correctly closed.
#[vello_test(width = 30, height = 30)]
fn implicit_subpaths(ctx: &mut impl Renderer) {
    let mut path = BezPath::new();

    path.move_to((15., 5.));
    path.line_to((25., 5.));
    path.line_to((25., 15.));
    path.close_path();

    // Second subpath: again starts at (10., 10.), as it doesn't have an initial `MoveTo`. We don't
    // close it, instead we move to a new point. It should get automatically closed.
    path.line_to((15., 15.));
    path.line_to((5., 15.));

    // Third subpath: it's closed implicitly.
    path.move_to((5., 18.));
    path.line_to((25., 18.));
    path.line_to((25., 28.));

    ctx.fill(FillDraw::new(&path, LIME));
}

/// Test compositing a single glyph to a specific region of a larger spritesheet pixmap using `vello_cpu`.
///
/// This demonstrates the glyph caching workflow:
/// 1. Create a small `RenderContext` sized for a single glyph
/// 2. Render the glyph into that context
/// 3. Render it with `TargetInit::SrcOver` and an offset into a larger spritesheet
#[test]
fn render_src_over_with_offset() {
    let settings = RenderSettings {
        level: Level::try_detect().unwrap_or(Level::baseline()),
        num_threads: 0,
    };
    let rasterizer_settings = RasterizerSettings {
        render_mode: RenderMode::OptimizeQuality,
        ..Default::default()
    };
    let spritesheet_width: u16 = 100;
    let spritesheet_height: u16 = 100;
    let mut spritesheet = Pixmap::new(spritesheet_width, spritesheet_height);

    // Layout a single character to get glyph metrics
    let font_size: f32 = 50.0;
    let (font, glyphs) = layout_glyphs_roboto("B", font_size);
    let glyph = &glyphs[0];

    // For simplicity, use a fixed glyph size
    let max_glyph_size: u16 = 55;
    // Create a small `RenderContext` sized for the glyph
    let mut glyph_renderer = RenderContext::new_with(max_glyph_size, max_glyph_size, settings);
    let mut glyph_resources = vello_cpu::Resources::new();

    glyph_renderer
        .glyph_run(
            &mut glyph_resources,
            &font,
            BLACK,
            Affine::translate((0.0, f64::from(font_size))),
            None,
        )
        .font_size(font_size)
        .hint(true)
        .fill_glyphs(std::iter::once(Glyph {
            id: glyph.id,
            x: 0.0,
            y: 0.0,
        }))
        .unwrap();
    glyph_renderer.flush();

    // Positions where we'll blit the glyph
    let positions: [(u16, u16); 3] = [(15, 15), (30, 30), (0, 0)];

    for (dst_x, dst_y) in positions {
        glyph_renderer.render_with(
            &mut spritesheet,
            &mut glyph_resources,
            RasterizerSettings {
                render_mode: RenderMode::OptimizeQuality,
                target_init: TargetInit::SrcOver,
                offset: (dst_x.into(), dst_y.into()),
                ..Default::default()
            },
        );
    }

    // Now render the glyphs directly at the same positions to a reference pixmap
    // to verify that the glyphs are rendered correctly at the same positions.
    let mut reference_renderer =
        RenderContext::new_with(spritesheet_width, spritesheet_height, settings);
    let mut reference_resources = vello_cpu::Resources::new();

    for (dst_x, dst_y) in positions {
        // The glyph in glyph_renderer was rendered at (0, font_size).
        // When blitted to (dst_x, dst_y), it appears at (dst_x + 0, dst_y + font_size).
        // So we need to render at transform (dst_x, dst_y + font_size) in the reference.
        let transform =
            Affine::translate((f64::from(dst_x), f64::from(dst_y) + f64::from(font_size)));
        reference_renderer
            .glyph_run(&mut reference_resources, &font, BLACK, transform, None)
            .font_size(font_size)
            .hint(true)
            .fill_glyphs(std::iter::once(Glyph {
                id: glyph.id,
                x: 0.0,
                y: 0.0,
            }))
            .unwrap();
    }
    reference_renderer.flush();

    let mut reference_pixmap = Pixmap::new(spritesheet_width, spritesheet_height);
    reference_renderer.render_with(
        &mut reference_pixmap,
        &mut reference_resources,
        rasterizer_settings,
    );

    // Uncomment to save the spritesheet as PNG for visual inspection
    // let diffs_path =
    //     std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("diffs");
    // let _ = std::fs::create_dir_all(&diffs_path);
    // let png_data = spritesheet.clone().into_png().unwrap();
    // std::fs::write(diffs_path.join("render_src_over_with_offset.png"), png_data).unwrap();

    // Compare the two pixmaps
    assert_eq!(
        spritesheet.data_as_u8_slice(),
        reference_pixmap.data_as_u8_slice(),
        "render result should match direct rendering"
    );
}

#[vello_test(width = 30, height = 60)]
fn left_cull_fully_left_combined(ctx: &mut impl Renderer) {
    let rect_top = Rect::new(-40.0, -10.0, -10.0, 20.0);
    ctx.fill(
        FillDraw::new(rect_top, REBECCA_PURPLE).with_transform(Affine::rotate_about(
            15.0 * PI / 180.0,
            Point::new(-25.0, 5.0),
        )),
    );

    let rect_bot = Rect::new(-40.0, 40.0, -10.0, 70.0);
    ctx.fill(
        FillDraw::new(rect_bot, REBECCA_PURPLE).with_transform(Affine::rotate_about(
            -15.0 * PI / 180.0,
            Point::new(-25.0, 55.0),
        )),
    );
}

#[vello_test(width = 30, height = 100)]
fn left_cull_cross_left_combined(ctx: &mut impl Renderer) {
    let rect_top = Rect::new(-15.0, -15.0, 15.0, 15.0);
    ctx.fill(
        FillDraw::new(rect_top, REBECCA_PURPLE).with_transform(Affine::rotate_about(
            10.0 * PI / 180.0,
            Point::new(0.0, 0.0),
        )),
    );

    let rect_mid = Rect::new(-20.0, 35.0, 20.0, 55.0);
    ctx.fill(
        FillDraw::new(rect_mid, REBECCA_PURPLE).with_transform(Affine::rotate_about(
            5.0 * PI / 180.0,
            Point::new(0.0, 45.0),
        )),
    );

    let rect_bot = Rect::new(-15.0, 75.0, 15.0, 105.0);
    ctx.fill(
        FillDraw::new(rect_bot, REBECCA_PURPLE).with_transform(Affine::rotate_about(
            -10.0 * PI / 180.0,
            Point::new(0.0, 90.0),
        )),
    );
}

#[vello_test(width = 30, height = 60)]
fn left_cull_triangle_expands_below_viewport(ctx: &mut impl Renderer) {
    let mut path = BezPath::new();
    path.move_to((15.0, 2.0));
    path.line_to((52.0, 72.0));
    path.line_to((-22.0, 72.0));
    path.close_path();

    ctx.fill(FillDraw::new(&path, REBECCA_PURPLE));
}

#[vello_test(width = 30, height = 30)]
fn left_cull_encloses_viewport(ctx: &mut impl Renderer) {
    let rect = Rect::new(-50.0, -50.0, 80.0, 80.0);

    ctx.fill(
        FillDraw::new(rect, REBECCA_PURPLE).with_transform(Affine::rotate_about(
            7.0 * PI / 180.0,
            Point::new(15.0, 15.0),
        )),
    );
}

#[vello_test(width = 30, height = 100)]
fn left_cull_mask_cross_combined(ctx: &mut impl Renderer) {
    let transform = Affine::new([0.9848077, 0.17364818, -0.17364818, 0.9848077, 0.0, 0.0]);
    let rect_path = Rect::new(0.0, 0.0, 30.0, 100.0).to_path(0.1);

    let mut clip_path = BezPath::new();
    clip_path.move_to((0.0, 100.0));
    clip_path.line_to((30.0, 100.0));
    clip_path.line_to((30.0, 0.0));
    clip_path.line_to((0.0, 0.0));
    clip_path.close_path();

    let mut mask_clip = BezPath::new();

    mask_clip.move_to((-10.0, -10.0));
    mask_clip.line_to((15.0, -10.0));
    mask_clip.line_to((20.0, 25.0));
    mask_clip.line_to((-15.0, 25.0));
    mask_clip.close_path();

    mask_clip.move_to((-2.4334785, 31.524632));
    mask_clip.line_to((12.338636, 34.129355));
    mask_clip.line_to((6.0873017, 69.58243));
    mask_clip.line_to((-8.6848135, 66.97771));
    mask_clip.close_path();

    mask_clip.move_to((-15.0, 75.0));
    mask_clip.line_to((20.0, 75.0));
    mask_clip.line_to((15.0, 115.0));
    mask_clip.line_to((-10.0, 115.0));
    mask_clip.close_path();

    ctx.push_clip(&clip_path, Affine::IDENTITY);
    ctx.push_clip(&mask_clip, Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect_path, GREEN).with_transform(transform));
    ctx.pop_clip();
    ctx.pop_clip();
}

#[vello_test(width = 30, height = 30)]
fn left_cull_mask_encloses_viewport(ctx: &mut impl Renderer) {
    let transform = Affine::new([0.9848077, 0.17364818, -0.17364818, 0.9848077, 0.0, 0.0]);
    let rect_path = Rect::new(-20.0, -20.0, 50.0, 50.0).to_path(0.1);

    let mut clip_path = BezPath::new();
    clip_path.move_to((0.0, 30.0));
    clip_path.line_to((30.0, 30.0));
    clip_path.line_to((30.0, 0.0));
    clip_path.line_to((0.0, 0.0));
    clip_path.close_path();

    let mut mask_clip = BezPath::new();
    mask_clip.move_to((-40.0, -40.0));
    mask_clip.line_to((70.0, -40.0));
    mask_clip.line_to((70.0, 70.0));
    mask_clip.line_to((-40.0, 70.0));
    mask_clip.close_path();

    ctx.push_clip(&clip_path, Affine::IDENTITY);
    ctx.push_clip(&mask_clip, Affine::IDENTITY);
    ctx.fill(FillDraw::new(&rect_path, GREEN).with_transform(transform));
    ctx.pop_clip();
    ctx.pop_clip();
}
