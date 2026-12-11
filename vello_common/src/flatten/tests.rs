// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Accuracy and robustness tests for flattening a single cubic Bézier.
//!
//! Each cubic is flattened through [`fill`], and the polyline is compared against the exact curve
//! in `f64`. The checks hold for any flattening algorithm, so they apply unchanged when the
//! algorithm behind [`fill`] is replaced.
//!
//! [`report`] prints the segment count and errors of each case, for comparing algorithms.

use super::{FlattenCtx, TOL, fill};
use crate::geometry::RectU16;
use crate::kurbo::{
    Affine, BezPath, CubicBez, Line as KurboLine, ParamCurve, ParamCurveNearest, Point, Vec2,
};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use fearless_simd::Level;

mod report;

/// Flattening estimates the error rather than bounding it, so it can exceed [`TOL`] a little.
/// No case may exceed this.
const MAX_OUTLIER_ERR: f64 = 2.5 * TOL;

/// At most [`MAX_OVER_FRACTION`] of the cases in a set may exceed this.
const OVER_ERR: f64 = 1.25 * TOL;

const MAX_OVER_FRACTION: f64 = 0.01;

/// Where the named cases are placed: the minimum corner of their control point bounding box.
///
/// Flattening culls or simplifies geometry outside the cull box, so all cases are kept inside it.
const PLACEMENT: Point = Point::new(8.0, 8.0);

const CULL_BBOX: RectU16 = RectU16::new(0, 0, u16::MAX, u16::MAX);

struct Case {
    name: String,
    c: CubicBez,
}

impl Case {
    fn new(name: impl Into<String>, pts: [(f64, f64); 4]) -> Self {
        Self::placed(
            name,
            CubicBez::new(pts[0], pts[1], pts[2], pts[3]),
            PLACEMENT,
        )
    }

    fn placed(name: impl Into<String>, c: CubicBez, min: Point) -> Self {
        let pts = [c.p0, c.p1, c.p2, c.p3];
        let x0 = pts.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
        let y0 = pts.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
        Self {
            name: name.into(),
            c: Affine::translate(min - Point::new(x0, y0)) * c,
        }
    }
}

/// Curves that have broken flattening algorithms, or that are likely to.
fn named_cases() -> Vec<Case> {
    let mut cases = Vec::new();

    // A cusp at t = 1/2: both derivatives are zero there.
    for s in [1.0, 3.0, 10.0, 30.0, 100.0, 1000.0] {
        cases.push(Case::new(
            format!("cusp x{s}"),
            [(0., 0.), (s, s), (0., s), (s, 0.)],
        ));
    }

    // Near-cusps: a tight turn where the curve doubles back on itself.
    cases.push(Case::new(
        "near-cusp a",
        [
            (0., 0.),
            (36.5624, 48.5446),
            (787.099, 702.654),
            (245.025, 228.634),
        ],
    ));
    cases.push(Case::new(
        "near-cusp b",
        [
            (0., 0.),
            (91.0095, 69.5429),
            (142.145, 113.638),
            (23.0969, 15.3432),
        ],
    ));
    cases.push(Case::new(
        "near-cusp c",
        [
            (0., 0.),
            (31.7639, 34.5667),
            (22.7032, 23.8436),
            (4.63279, 5.99170),
        ],
    ));
    cases.push(Case::new(
        "near-collinear spike",
        [(0., 0.), (200., 0.5), (-100., 0.5), (100., 0.)],
    ));
    cases.push(Case::new(
        "collinear, doubling back",
        [(0., 0.), (200., 0.), (-100., 0.), (100., 0.)],
    ));
    cases.push(Case::new(
        "collinear, past both ends",
        [(0., 0.), (-100., 0.), (200., 0.), (100., 0.)],
    ));

    // Coincident control points, where the derivative vanishes at an end.
    cases.push(Case::new(
        "p0 == p1",
        [(0., 0.), (0., 0.), (100., 100.), (100., 0.)],
    ));
    cases.push(Case::new(
        "p2 == p3",
        [(0., 0.), (0., 100.), (100., 0.), (100., 0.)],
    ));
    cases.push(Case::new(
        "p1 == p2",
        [(0., 0.), (50., 100.), (50., 100.), (100., 0.)],
    ));
    cases.push(Case::new(
        "p0 == p1, p2 == p3",
        [(0., 0.), (0., 0.), (100., 50.), (100., 50.)],
    ));
    cases.push(Case::new("single point", [(5., 5.); 4]));
    cases.push(Case::new(
        "closed, p0 == p3",
        [(0., 0.), (300., 300.), (-300., 300.), (0., 0.)],
    ));

    // Lower-degree curves written as cubics.
    cases.push(Case::new(
        "line, uneven parametrization",
        [(0., 0.), (90., 45.), (100., 50.), (200., 100.)],
    ));
    cases.push(Case::new(
        "degree-elevated quadratic",
        [
            (0., 0.),
            (200. / 3., 400. / 3.),
            (400. / 3., 400. / 3.),
            (200., 0.),
        ],
    ));

    // Loops, inflections, and the gently S-shaped cubics from #2104.
    cases.push(Case::new(
        "loop",
        [(0., 0.), (400., 300.), (-100., 300.), (300., 0.)],
    ));
    cases.push(Case::new(
        "s-curve",
        [(0., 0.), (200., 300.), (100., -200.), (300., 100.)],
    ));
    cases.push(Case::new(
        "gently s-shaped a",
        [(100., 100.), (93., 130.), (89., 140.), (82., 170.)],
    ));
    cases.push(Case::new(
        "gently s-shaped b",
        [(0., 0.), (0., 6.), (4., 17.), (4., 23.)],
    ));
    cases.push(Case::new(
        "gently s-shaped c",
        [(0., 0.), (1., 10.), (4., 17.), (5., 27.)],
    ));

    // Sizes: sub-pixel, and quarter circles that need many segments.
    cases.push(Case::new(
        "sub-pixel",
        [(0., 0.), (0.1, 0.3), (0.2, -0.1), (0.3, 0.)],
    ));
    for r in [100.0, 1000.0, 30000.0] {
        let k = 0.5523 * r;
        cases.push(Case::new(
            format!("quarter circle r={r}"),
            [(r, 0.), (r, k), (k, r), (0., r)],
        ));
    }

    // Far from the origin, where `f32` coordinates are coarse.
    cases.push(Case::placed(
        "far from origin",
        CubicBez::new((0., 0.), (0., 120.), (100., 100.), (100., 0.)),
        Point::new(65000.0, 65000.0),
    ));

    cases
}

/// A small, deterministic xorshift generator, so failures are reproducible.
struct Rng(u64);

impl Rng {
    /// A uniform value in `[0, 1)`.
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// A value whose logarithm is uniform in `[log10(lo), log10(hi))`.
    fn log_uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo * (hi / lo).powf(self.next())
    }
}

/// Cubics with control points spread uniformly over squares of many sizes.
fn random_cases(count: usize) -> Vec<Case> {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    (0..count)
        .map(|i| {
            let s = rng.log_uniform(1.0, 2000.0);
            let mut pt = || (rng.next() * s, rng.next() * s);
            Case::new(format!("random {i}"), [pt(), pt(), pt(), pt()])
        })
        .collect()
}

/// Cusps under random affine maps, with their inner control points nudged.
///
/// A cusp stays a cusp under any affine map. Nudging it gives either a tiny loop or a tight turn.
fn perturbed_cusps(count: usize) -> Vec<Case> {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    (0..count)
        .map(|i| {
            let scale = rng.log_uniform(1.0, 1000.0);
            let angle = rng.next() * core::f64::consts::TAU;
            let shear = rng.next() * 2.0 - 1.0;
            let squash = rng.log_uniform(0.1, 1.0);
            let a = Affine::rotate(angle)
                * Affine::new([1.0, 0.0, shear, squash, 0.0, 0.0])
                * Affine::scale(scale);
            let eps = rng.log_uniform(1e-5, 1e-1);
            let mut nudge = || Vec2::new(rng.next() - 0.5, rng.next() - 0.5) * eps;
            let c = CubicBez::new(
                Point::new(0., 0.),
                Point::new(1., 1.) + nudge(),
                Point::new(0., 1.) + nudge(),
                Point::new(1., 0.),
            );
            Case::placed(format!("perturbed cusp {i}"), a * c, PLACEMENT)
        })
        .collect()
}

/// Cubics with a near-cusp at a random parameter, whose minimum speed is about `3 gap`.
///
/// The hodograph is `(t - t_cusp)(a + b t)`, with `3 gap` added in a random direction. Unlike
/// [`perturbed_cusps`], the cusp is not at `t = 1/2`, which would favor midpoint subdivision.
/// This follows the near-cusp family in kurbo's offset tests.
fn near_cusps(count: usize, gap: f64) -> Vec<Case> {
    let mut rng = Rng(0x0dd_ba11_cafe_f00d);
    (0..count)
        .map(|i| {
            let t_cusp = 0.15 + 0.7 * rng.next();
            let mut vector = || Vec2::new(rng.next() * 300.0 - 150.0, rng.next() * 300.0 - 150.0);
            let (a, b) = (vector(), vector());
            let dir = Vec2::new(rng.next() - 0.5, rng.next() - 0.5).normalize();
            let scale = rng.log_uniform(0.1, 10.0);
            let (pow2, pow1, pow0) = (b, a - b * t_cusp, 3.0 * gap * dir - a * t_cusp);
            let (q0, q1, q2) = (pow0, pow0 + 0.5 * pow1, pow0 + pow1 + pow2);
            let p0 = Point::ZERO;
            let p1 = p0 + q0 / 3.0;
            let p2 = p1 + q1 / 3.0;
            let c = CubicBez::new(p0, p1, p2, p2 + q2 / 3.0);
            Case::placed(
                format!("near cusp {gap:e} {i}"),
                Affine::scale(scale) * c,
                PLACEMENT,
            )
        })
        .collect()
}

/// Hairpins: cubics whose inner control points lie well beyond their nearby endpoints.
///
/// This follows the hairpin family in kurbo's offset tests.
fn hairpins(count: usize) -> Vec<Case> {
    let mut rng = Rng(0x5eed_1234_abcd_0042);
    (0..count)
        .map(|i| {
            let scale = rng.log_uniform(0.1, 10.0);
            let p3 = Point::new(rng.next() * 2.0 - 1.0, rng.next() * 2.0 - 1.0);
            let far = Vec2::new(40.0 + rng.next() * 40.0, rng.next() * 20.0);
            let spread = Vec2::new(rng.next() - 0.5, rng.next() - 0.5) * 0.2;
            let c = CubicBez::new(
                Point::ZERO,
                p3 + far + spread,
                Point::ZERO + far - spread,
                p3,
            );
            Case::placed(format!("hairpin {i}"), Affine::scale(scale) * c, PLACEMENT)
        })
        .collect()
}

/// Flatten `c` through [`fill`] into a polyline, checking that it is watertight.
fn fill_polyline(level: Level, c: CubicBez) -> Result<Vec<Point>, String> {
    let mut path = BezPath::new();
    path.move_to(c.p0);
    path.curve_to(c.p1, c.p2, c.p3);
    let mut lines = Vec::new();
    fill(
        level,
        &path,
        Affine::IDENTITY,
        &mut lines,
        &mut FlattenCtx::default(),
        CULL_BBOX,
    );
    // Drop the line that closes the subpath.
    if c.p3 != c.p0 {
        lines.pop();
    }
    let (Some(first), Some(last)) = (lines.first(), lines.last()) else {
        return Err("no lines".into());
    };
    if first.p0 != to_f32(c.p0) || last.p1 != to_f32(c.p3) {
        return Err(format!(
            "runs from {:?} to {:?} instead of from p0 to p3",
            first.p0, last.p1
        ));
    }
    if let Some(i) = lines.windows(2).position(|w| w[0].p1 != w[1].p0) {
        return Err(format!("gap after line {i}"));
    }
    Ok(core::iter::once(first.p0)
        .chain(lines.iter().map(|l| l.p1))
        .map(to_kurbo)
        .collect())
}

fn to_kurbo(p: super::Point) -> Point {
    Point::new(p.x.into(), p.y.into())
}

fn to_f32(p: Point) -> super::Point {
    p.into()
}

fn dist_to_polyline(p: Point, polyline: &[Point]) -> f64 {
    polyline
        .windows(2)
        .map(|w| KurboLine::new(w[0], w[1]).nearest(p, 0.0).distance_sq)
        .fold(f64::INFINITY, f64::min)
        .sqrt()
}

struct Measurement {
    segments: usize,
    /// The Hausdorff distance between the curve and the polyline, estimated by sampling both.
    err: f64,
}

/// Measure how far `polyline`, which runs from `c.p0` to `c.p3`, is from `c`.
fn measure(c: CubicBez, polyline: &[Point]) -> Result<Measurement, String> {
    if let Some(p) = polyline.iter().find(|p| !p.is_finite()) {
        return Err(format!("non-finite point {p:?}"));
    }
    let segments = polyline.len().saturating_sub(1);

    // From the curve to the polyline. Uniform steps in t are densest where the curve is slow,
    // which includes the tips of near-cusps.
    let n = (32 * segments).max(4096);
    let mut err = (0..=n)
        .map(|i| dist_to_polyline(c.eval(i as f64 / n as f64), polyline))
        .fold(0.0, f64::max);

    // From the polyline to the curve.
    for w in polyline.windows(2) {
        for i in 0..8 {
            let p = w[0].lerp(w[1], i as f64 / 8.0);
            err = err.max(c.nearest(p, 1e-9).distance_sq.sqrt());
        }
    }

    Ok(Measurement { segments, err })
}

fn levels() -> [Level; 2] {
    [Level::baseline(), Level::new()]
}

/// Flatten every case through [`fill`] at every SIMD level, and panic with a list of all
/// failures.
///
/// A case fails if its polyline is malformed or its error exceeds [`MAX_OUTLIER_ERR`]. The set
/// fails if more than [`MAX_OVER_FRACTION`] of its cases exceed [`OVER_ERR`].
fn check_all(cases: &[Case]) {
    let mut failures = Vec::new();
    for level in levels() {
        let mut over = Vec::new();
        for case in cases {
            let result = fill_polyline(level, case.c).and_then(|pl| measure(case.c, &pl));
            let failure = match result {
                Ok(m) if m.err <= OVER_ERR => continue,
                Ok(m) if m.err <= MAX_OUTLIER_ERR => {
                    over.push(&case.name);
                    continue;
                }
                Ok(m) => format!("error {:.4} over {} segments", m.err, m.segments),
                Err(e) => e,
            };
            failures.push(format!(
                "{} at {level:?}: {failure}\n    {:?}",
                case.name, case.c
            ));
        }
        if over.len() as f64 > MAX_OVER_FRACTION * cases.len() as f64 {
            failures.push(format!(
                "{} of {} cases at {level:?} have an error over {OVER_ERR}: {over:?}",
                over.len(),
                cases.len()
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn named_cubics_flatten_within_tolerance() {
    check_all(&named_cases());
}

#[test]
fn random_cubics_flatten_within_tolerance() {
    check_all(&random_cases(1000));
}

#[test]
fn perturbed_cusps_flatten_within_tolerance() {
    check_all(&perturbed_cusps(500));
}

#[test]
fn near_cusps_flatten_within_tolerance() {
    for gap in [1e-2, 1e-6, 0.0] {
        check_all(&near_cusps(200, gap));
    }
}

#[test]
fn hairpins_flatten_within_tolerance() {
    check_all(&hairpins(500));
}

/// Cubics with non-finite or huge coordinates must not hang, or flatten to non-finite or
/// unboundedly many lines.
#[test]
fn degenerate_coordinates_flatten_to_bounded_finite_lines() {
    let mut cases = Vec::new();
    for v in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1e10,
        1e20,
        1e30,
        1e300,
    ] {
        cases.push(CubicBez::new((10., 10.), (v, 20.), (80., 80.), (90., 10.)));
        cases.push(CubicBez::new((10., 10.), (20., v), (80., 80.), (90., 10.)));
    }
    // A cubic with a control point at 1e20 currently flattens to over 10^5 lines, almost all of
    // them outside the cull box.
    const MAX_LINES: usize = 1 << 20;
    for level in levels() {
        for c in &cases {
            let mut path = BezPath::new();
            path.move_to(c.p0);
            path.curve_to(c.p1, c.p2, c.p3);
            let mut lines = Vec::new();
            fill(
                level,
                &path,
                Affine::IDENTITY,
                &mut lines,
                &mut FlattenCtx::default(),
                CULL_BBOX,
            );
            assert!(
                lines.len() <= MAX_LINES,
                "{} lines for {c:?} at {level:?}",
                lines.len()
            );
            assert!(
                lines.iter().all(|l| {
                    [l.p0.x, l.p0.y, l.p1.x, l.p1.y]
                        .iter()
                        .all(|v| v.is_finite())
                }),
                "non-finite lines for {c:?} at {level:?}"
            );
        }
    }
}
