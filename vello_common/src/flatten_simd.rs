// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! This is a temporary module that contains a SIMD version of flattening of cubic curves, as
//! well as some code that was copied from kurbo, which is needed to reimplement the
//! full `flatten` method.

#[cfg(not(feature = "std"))]
use crate::kurbo::common::FloatFuncs as _;
use crate::kurbo::{CubicBez, Line, ParamCurve, ParamCurveNearest, PathEl, Point, QuadBez};
use crate::{
    flatten::{SQRT_TOL, TOL_2},
    geometry::RectU16,
    kurbo::Affine,
    tile::Tile,
};
use fearless_simd::*;

mod cubic;

/// The element of a path made of lines.
///
/// Each subpath must start with a `MoveTo`. Closing of subpaths is not supported, and subpaths are
/// not closed implicitly when a new subpath (with `MoveTo`) is started. It is expected that closed
/// subpaths are watertight in the sense that the last `LineTo` matches exactly with the first
/// `MoveTo`.
///
/// This intentionally allows for non-watertight subpaths, as, e.g., lines that are fully outside
/// of the viewport do not need to be drawn.
///
/// See [`PathEl`] for a more general-purpose path element type.
pub(crate) enum LinePathEl {
    MoveTo(Point),
    LineTo(Point),
}

// Unlike kurbo, which takes a closure with a callback for outputting the lines, we use a trait
// instead. The reason is that this way the callback can be inlined, which is not possible with
// a closure and turned out to have a noticeable overhead.
pub(crate) trait Callback {
    fn callback(&mut self, el: LinePathEl);
}

/// See the docs for the kurbo implementation of flattening:
/// <https://docs.rs/kurbo/latest/kurbo/fn.flatten.html>
///
/// This version works using a similar approach but using f32x4/f32x8 SIMD instead.
#[inline(always)]
pub(crate) fn flatten<S: Simd>(
    simd: S,
    path: impl IntoIterator<Item = PathEl>,
    // Note: we explicitly pass the `Affine` here instead of using `map` on
    // the iterator because it seems like the `map` function isn't always inlined
    // properly, even when annotating the closure with `#[inline(always)]`.
    // See https://github.com/linebender/vello/pull/1600.
    affine: Affine,
    callback: &mut impl Callback,
    flatten_ctx: &mut FlattenCtx,
    cull_bbox: RectU16,
) {
    // For the culling performed here to be correct, the top y coordinate of the cull bbox must be
    // aligned to strip row boundaries. Consider the alternative: for example, a strip row starting
    // at y=8, a cull bbox starting at y=10, and (nearly) horizontal geometry at y=9 that does not
    // cross into the cull bbox and does not extend above y=8 (and note this is all in a y-down
    // coordinate space).
    //
    // The culling performed here would remove that geometry. However, as it does not extend above
    // the strip row, it does not add coarse winding to the strip, and does not produce a sparse
    // fill. Yet, if this is the top part of, say, a rectangle that is partially visible, the
    // geometry is necessary for tiling to emit intermediate tiles that are necessary for the
    // bottom part of the strip to get filled.
    //
    // Therefore, we align `top` to strip row boundaries, such that all intermediate tiles are
    // produced.
    //
    // This is not necessary for the bottom. Consider a path where a segment extends just below the
    // cull bbox, but remains in the same strip row. The path is closed, so if anything is to be
    // rendered at all, there will be other geometry above that edge of the cull bbox. If that
    // geometry extends above the row, there will be coarse winding for a sparse fill. If not, it
    // there will be geometry to generate the intermediate tiles.
    let left = cull_bbox.x0 as f64;
    let top = ((cull_bbox.y0 / Tile::HEIGHT) * Tile::HEIGHT) as f64;
    let right = cull_bbox.x1 as f64;
    let bottom = cull_bbox.y1 as f64;

    let is_culled = {
        #[inline(always)]
        |pts: &[Point]| {
            pts.iter().all(|p| p.x > right)
                || pts.iter().all(|p| p.y < top)
                || pts.iter().all(|p| p.y > bottom)
        }
    };

    let mut path = path.into_iter();
    let Some(first_el) = path.next() else {
        return;
    };
    let first_el = affine * first_el;
    let PathEl::MoveTo(start_pt) = first_el else {
        debug_assert!(
            matches!(first_el, PathEl::MoveTo(_)),
            "Non-empty paths must begin with `PathEl::MoveTo`, got {first_el:?}"
        );
        return;
    };

    let mut start_pt = start_pt;
    let mut last_pt = start_pt;
    let mut callback = cubic::Batcher::new(simd, &mut flatten_ctx.cubics, callback);
    callback.callback(LinePathEl::MoveTo(start_pt));

    for el in path {
        match affine * el {
            PathEl::MoveTo(p) => {
                if last_pt != start_pt && !is_culled(&[last_pt, start_pt]) {
                    callback.callback(LinePathEl::LineTo(start_pt));
                }
                last_pt = p;
                start_pt = p;
                callback.callback(LinePathEl::MoveTo(p));
            }
            PathEl::LineTo(p) => {
                if is_culled(&[last_pt, p]) {
                    callback.callback(LinePathEl::MoveTo(p));
                } else {
                    callback.callback(LinePathEl::LineTo(p));
                }
                last_pt = p;
            }
            PathEl::QuadTo(p1, p2) => {
                let p0 = last_pt;
                let line = Line::new(p0, p2);
                // If the quadratic Bézier is fully to the right, top, or bottom of the culling
                // bbox, it does not impact pixel coverage or winding. We can ignore it. The
                // following checks that conservatively by checking whether the bounding box of the
                // Bézier's control points is fully outside the culling bbox.
                if is_culled(&[p0, p1, p2]) {
                    callback.callback(LinePathEl::MoveTo(p2));
                }
                // The following checks two things. First, if the quadratic Bézier is fully to the
                // left of the culling bbox, it may affect pixel coverage and winding, but its
                // exact shape does not matter. It can be emitted as a line segment [p0, p2].
                //
                // Second, an upper bound on the shortest distance of any point on the quadratic
                // Bézier curve to the line segment [p0, p2] is 1/2 of the control-point-to-line-segment
                // distance.
                //
                // The derivation is similar to that for the cubic Bézier (see below). In
                // short:
                //
                // q(t) = B0(t) p0 + B1(t) p1 + B2(t) p2
                // dist(q(t), [p0, p1]) <= B1(t) dist(p1, [p0, p1])
                //                       = 2 (1-t)t dist(p1, [p0, p1]).
                //
                // The maximum occurs at t=1/2, hence
                // max(dist(q(t), [p0, p1] <= 1/2 dist(p1, [p0, p1])).
                //
                // The following takes the square to elide the square root of the Euclidean
                // distance.
                else if [p0, p1, p2].into_iter().all(|p| p.x < left)
                    || line.nearest(p1, 0.).distance_sq <= 4. * TOL_2
                {
                    callback.callback(LinePathEl::LineTo(p2));
                } else {
                    let q = QuadBez::new(p0, p1, p2);
                    let params = q.estimate_subdiv(SQRT_TOL);
                    let n = ((0.5 / SQRT_TOL * params.val).ceil() as usize).max(1);
                    let step = 1.0 / (n as f64);
                    for i in 1..n {
                        let u = (i as f64) * step;
                        let t = q.determine_subdiv_t(&params, u);
                        let p = q.eval(t);
                        callback.callback(LinePathEl::LineTo(p));
                    }
                    callback.callback(LinePathEl::LineTo(p2));
                }
                last_pt = p2;
            }
            PathEl::CurveTo(p1, p2, p3) => {
                let p0 = last_pt;
                let line = Line::new(p0, p3);
                // If the cubic Bézier is fully to the right, top, or bottom of the culling bbox,
                // it does not impact pixel coverage or winding. We can ignore it. The following
                // checks that conservatively by checking whether the bounding box of the Bézier's
                // control points is fully outside the culling bbox.
                if is_culled(&[p0, p1, p2, p3]) {
                    callback.callback(LinePathEl::MoveTo(p3));
                }
                // The following checks two things. First, if the cubic Bézier is fully to the left
                // of the culling bbox, it may affect pixel coverage and winding, but its exact
                // shape does not matter. It can be emitted as a line segment [p0, p3].
                //
                // Second, an upper bound on the shortest distance of any point on the cubic Bézier
                // curve to the line segment [p0, p3] is 3/4 of the maximum of the
                // control-point-to-line-segment distances.
                //
                // With Bernstein weights Bi(t), we have
                // c(t) = B0(t) p0 + B1(t) p1 + B2(t) p2 + B3(t) p3
                // with t from 0 to 1 (inclusive).
                //
                // Through convexivity of the Euclidean distance function and the line segment,
                // we have
                // dist(c(t), [p0, p3]) <= B1(t) dist(p1, [p0, p3]) + B2(t) dist(p2, [p0, p3])
                //                      <= (B1(t) + B2(t)) max(dist(p1, [p0, p3]), dist(p2, [p0, p3]))
                //                       = 3 ((1-t)t^2 + (1-t)^2t) max(dist(p1, [p0, p3]), dist(p2, [p0, p3])).
                //
                // The inner polynomial has its maximum of 1/4 at t=1/2, hence
                // max(dist(c(t), [p0, p3])) <= 3/4 max(dist(p1, [p0, p3]), dist(p2, [p0, p3])).
                //
                // The following takes the square to elide the square root of the Euclidean
                // distance.
                else if [p0, p1, p2, p3].into_iter().all(|p| p.x < left)
                    || f64::max(
                        line.nearest(p1, 0.).distance_sq,
                        line.nearest(p2, 0.).distance_sq,
                    ) <= 16. / 9. * TOL_2
                {
                    callback.callback(LinePathEl::LineTo(p3));
                } else {
                    // The cubic is flattened in `f32`, which has too little precision far away
                    // from the origin, so we flatten it relative to its start point instead. This
                    // way, the same curve is flattened the same way regardless of its position.
                    let origin = p0.to_vec2();
                    let c = CubicBez::new(p0 - origin, p1 - origin, p2 - origin, p3 - origin);
                    callback.cubic(c, origin, p3);
                }
                last_pt = p3;
            }
            PathEl::ClosePath => {
                if last_pt != start_pt {
                    if is_culled(&[last_pt, start_pt]) {
                        callback.callback(LinePathEl::MoveTo(start_pt));
                    } else {
                        callback.callback(LinePathEl::LineTo(start_pt));
                    }

                    // Kurbo says: "If `quad_to` [or another drawing op] is called immediately
                    // after `close_path` then the current subpath starts at the initial point of
                    // the previous subpath."
                    //
                    // Hence, we set `last_pt` back to the just-closed subpath's `start_pt`.
                    last_pt = start_pt;
                }
            }
        }
    }

    if last_pt != start_pt && !is_culled(&[last_pt, start_pt]) {
        callback.callback(LinePathEl::LineTo(start_pt));
    }
    callback.finish();
}

// The below methods are copied from kurbo and needed to implement flattening of normal quad curves.

/// An approximation to $\int (1 + 4x^2) ^ -0.25 dx$
///
/// This is used for flattening curves.
fn approx_parabola_integral(x: f64) -> f64 {
    const D: f64 = 0.67;
    x / (1.0 - D + (D.powi(4) + 0.25 * x * x).sqrt().sqrt())
}

/// An approximation to the inverse parabola integral.
fn approx_parabola_inv_integral(x: f64) -> f64 {
    const B: f64 = 0.39;
    x * (1.0 - B + (B * B + 0.25 * x * x).sqrt())
}

impl FlattenParamsExt for QuadBez {
    #[inline(always)]
    fn estimate_subdiv(&self, sqrt_tol: f64) -> FlattenParams {
        // Determine transformation to $y = x^2$ parabola.
        let d01 = self.p1 - self.p0;
        let d12 = self.p2 - self.p1;
        let dd = d01 - d12;
        let cross = (self.p2 - self.p0).cross(dd);
        let x0 = d01.dot(dd) * cross.recip();
        let x2 = d12.dot(dd) * cross.recip();
        let scale = (cross / (dd.hypot() * (x2 - x0))).abs();

        // Compute number of subdivisions needed.
        let a0 = approx_parabola_integral(x0);
        let a2 = approx_parabola_integral(x2);
        let val = if scale.is_finite() {
            let da = (a2 - a0).abs();
            let sqrt_scale = scale.sqrt();
            if x0.signum() == x2.signum() {
                da * sqrt_scale
            } else {
                // Handle cusp case (segment contains curvature maximum)
                let xmin = sqrt_tol / sqrt_scale;
                sqrt_tol * da / approx_parabola_integral(xmin)
            }
        } else {
            0.0
        };
        let u0 = approx_parabola_inv_integral(a0);
        let u2 = approx_parabola_inv_integral(a2);
        let uscale = (u2 - u0).recip();
        FlattenParams {
            a0,
            a2,
            u0,
            uscale,
            val,
        }
    }

    #[inline(always)]
    fn determine_subdiv_t(&self, params: &FlattenParams, x: f64) -> f64 {
        let a = params.a0 + (params.a2 - params.a0) * x;
        let u = approx_parabola_inv_integral(a);
        (u - params.u0) * params.uscale
    }
}

trait FlattenParamsExt {
    fn estimate_subdiv(&self, sqrt_tol: f64) -> FlattenParams;
    fn determine_subdiv_t(&self, params: &FlattenParams, x: f64) -> f64;
}

struct FlattenParams {
    a0: f64,
    a2: f64,
    u0: f64,
    uscale: f64,
    /// The number of `subdivisions * 2 * sqrt_tol`.
    val: f64,
}

/// The context needed for flattening curves.
#[derive(Default, Debug)]
pub struct FlattenCtx {
    cubics: cubic::Batch,
}

#[cfg(test)]
mod tests {
    use crate::fearless_simd::Level;
    use crate::flatten::{self, FlattenCtx, Line, Point};
    use crate::geometry::RectU16;
    use crate::kurbo::{Affine, BezPath};
    use alloc::vec::Vec;

    fn p(x: f32, y: f32) -> Point {
        Point::new(x, y)
    }

    fn flatten_lines(path: &BezPath, cull_bbox: RectU16) -> Vec<(Point, Point)> {
        let mut lines = Vec::new();
        flatten::fill(
            Level::baseline(),
            path,
            Affine::IDENTITY,
            &mut lines,
            &mut FlattenCtx::default(),
            cull_bbox,
        );
        lines.iter().map(|l| (l.p0, l.p1)).collect()
    }

    #[test]
    fn lines_outside_cull_bbox_are_culled() {
        // The top edge is not aligned to strip rows, so culling uses the row boundary at y=20.
        let cull_bbox = RectU16::new(20, 22, 60, 60);

        let mut path = BezPath::new();
        path.move_to((10.0, 70.0));
        // Left of the bbox: kept, it contributes winding.
        path.line_to((10.0, 10.0));
        // Above the strip row of the bbox's top edge: culled.
        path.line_to((80.0, 10.0));
        // Right of the bbox: culled.
        path.line_to((80.0, 21.0));
        // Above the bbox, but within the strip row of its top edge: kept.
        path.line_to((40.0, 21.0));
        // Crossing the bbox: kept.
        path.line_to((40.0, 70.0));
        // Below the bbox: culled, as is the closing line.
        path.line_to((90.0, 70.0));
        path.close_path();
        // Continues from the start point of the closed subpath.
        path.line_to((30.0, 40.0));

        // Implicitly closed subpaths right of the bbox, the second one at the end of the path.
        path.move_to((70.0, 30.0));
        path.line_to((75.0, 50.0));
        path.move_to((70.0, 55.0));
        path.line_to((75.0, 58.0));

        assert_eq!(
            flatten_lines(&path, cull_bbox),
            [
                (p(10.0, 70.0), p(10.0, 10.0)),
                (p(80.0, 21.0), p(40.0, 21.0)),
                (p(40.0, 21.0), p(40.0, 70.0)),
                (p(10.0, 70.0), p(30.0, 40.0)),
                (p(30.0, 40.0), p(10.0, 70.0)),
            ]
        );
    }

    fn flatten_translated(path: &BezPath, dy: f64) -> Vec<Line> {
        let mut lines = Vec::new();
        flatten::fill(
            Level::baseline(),
            path.iter(),
            Affine::translate((0.0, dy)),
            &mut lines,
            &mut FlattenCtx::default(),
            RectU16::new(0, 0, u16::MAX, u16::MAX),
        );
        lines
    }

    #[test]
    fn cubic_flattening_does_not_depend_on_position() {
        let mut path = BezPath::new();
        path.move_to((21.0, 45.0));
        path.curve_to((42.0, 38.0), (8.0, 12.0), (41.0, 39.0));
        path.close_path();

        let at_origin = flatten_translated(&path, 0.0);

        for dy in [2048.0, 4000.0, 16000.0, 60000.0] {
            let translated = flatten_translated(&path, dy);
            assert_eq!(at_origin.len(), translated.len());

            for (a, b) in at_origin.iter().zip(&translated) {
                for (pa, pb) in [(a.p0, b.p0), (a.p1, b.p1)] {
                    // Only rounding the translated points to `f32` remains.
                    assert!((pa.x - pb.x).abs() <= 1e-2, "{a:?} vs {b:?} at {dy}");
                    assert!(
                        (pa.y - (pb.y - dy as f32)).abs() <= 1e-2,
                        "{a:?} vs {b:?} at {dy}"
                    );
                }
            }
        }
    }

    #[test]
    fn gently_s_shaped_cubics_flatten_to_finite_lines() {
        // The middle quadratic of each of these cubics is straight as far as `f32` can tell.
        let cubics = [
            [(100.0, 100.0), (93.0, 130.0), (89.0, 140.0), (82.0, 170.0)],
            [(0.0, 0.0), (0.0, 6.0), (4.0, 17.0), (4.0, 23.0)],
            [(0.0, 0.0), (1.0, 10.0), (4.0, 17.0), (5.0, 27.0)],
        ];

        for level in [Level::baseline(), Level::new()] {
            for [p0, p1, p2, p3] in cubics {
                let mut path = BezPath::new();
                path.move_to(p0);
                path.curve_to(p1, p2, p3);
                path.close_path();

                let mut lines = Vec::new();
                flatten::fill(
                    level,
                    &path,
                    Affine::IDENTITY,
                    &mut lines,
                    &mut FlattenCtx::default(),
                    RectU16::new(0, 0, u16::MAX, u16::MAX),
                );

                assert!(!lines.is_empty(), "{path:?} at {level:?}");
                for l in &lines {
                    assert!(
                        [l.p0.x, l.p0.y, l.p1.x, l.p1.y]
                            .iter()
                            .all(|v| v.is_finite()),
                        "{path:?} at {level:?}"
                    );
                }
            }
        }
    }
}
