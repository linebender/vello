// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests for coverage transfers on fills.

use crate::renderer::Renderer;
use std::f64::consts::PI;
use vello_common::color::palette::css::REBECCA_PURPLE;
use vello_common::draw::FillDraw;
use vello_common::kurbo::{Affine, Circle, Point, Rect, Shape};
use vello_common::strip_generator::CoverageTransfer;
use vello_dev_macros::vello_test;

const THICKEN: CoverageTransfer = CoverageTransfer::new(0.0, 1.5);
const RECT: Rect = Rect::new(2.3, 2.6, 27.7, 17.2);

/// A rectangle with a transfer is filled as a path, so this matches
/// `coverage_transfer_rect_as_path`.
#[vello_test(width = 30, height = 20)]
fn coverage_transfer_rect(ctx: &mut impl Renderer) {
    ctx.fill(FillDraw::new(RECT, REBECCA_PURPLE).with_coverage_transfer(THICKEN));
}

#[vello_test(width = 30, height = 20)]
fn coverage_transfer_rect_as_path(ctx: &mut impl Renderer) {
    ctx.fill(FillDraw::new(&RECT.to_path(0.1), REBECCA_PURPLE).with_coverage_transfer(THICKEN));
}

#[vello_test(width = 30, height = 20)]
fn coverage_transfer_rect_identity(ctx: &mut impl Renderer) {
    ctx.fill(
        FillDraw::new(RECT, REBECCA_PURPLE).with_coverage_transfer(CoverageTransfer::IDENTITY),
    );
}

#[vello_test(width = 30, height = 30)]
fn coverage_transfer_rect_rotated(ctx: &mut impl Renderer) {
    ctx.fill(
        FillDraw::new(Rect::new(8.3, 8.6, 21.7, 21.2), REBECCA_PURPLE)
            .with_transform(Affine::rotate_about(PI / 6.0, Point::new(15.0, 15.0)))
            .with_coverage_transfer(THICKEN),
    );
}

/// The transfer maps the coverage of each rectangle before an axis-aligned clip (left) and a
/// path clip (right) cut it.
#[vello_test(width = 60, height = 30)]
fn coverage_transfer_rect_clipped(ctx: &mut impl Renderer) {
    ctx.push_clip(Rect::new(0.0, 0.0, 20.5, 30.0), Affine::IDENTITY);
    ctx.fill(
        FillDraw::new(Rect::new(2.3, 2.6, 27.7, 27.2), REBECCA_PURPLE)
            .with_coverage_transfer(THICKEN),
    );
    ctx.pop_clip();

    let circle = Circle::new((45.0, 15.0), 13.0).to_path(0.1);
    ctx.push_clip(&circle, Affine::IDENTITY);
    ctx.fill(
        FillDraw::new(Rect::new(32.3, 2.6, 57.7, 27.2), REBECCA_PURPLE)
            .with_coverage_transfer(THICKEN),
    );
    ctx.pop_clip();
}

/// The scene of `no_anti_aliasing` with a transfer, which has no effect with an aliasing
/// threshold, so the two references are the same image.
#[vello_test]
fn coverage_transfer_aliased(ctx: &mut impl Renderer) {
    let rect = Rect::new(30.0, 30.0, 70.0, 70.0);

    ctx.fill(
        FillDraw::new(rect, REBECCA_PURPLE.with_alpha(0.5))
            .with_transform(Affine::rotate_about(
                45.0 * PI / 180.0,
                Point::new(50.0, 50.0),
            ))
            .with_aliasing_threshold(128)
            .with_coverage_transfer(THICKEN),
    );
}
