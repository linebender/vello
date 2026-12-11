// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Flattening of cubic Béziers, with all subdivision points on the curve.
//!
//! A chord of arc length `s` on a curve of curvature `κ` has sagitta `κ s² / 8`, so a sagitta of
//! `tol` requires `sqrt(|κ| / (8 tol))` segments per unit of arc length. As a density in the
//! parameter `t`, with `D = B' / 3` and `E = B'' / 6`, that is
//!
//! ```text
//! sqrt(|κ| / (8 tol)) |B'| = sqrt(0.75 |E × D| / (tol |D|))
//! ```
//!
//! The density is integrated numerically (midpoint rule). The subdivision points are at equal
//! increments of the integral, located by inverse linear interpolation of its cumulative sum.
//!
//! The density is a local estimate, exact only for constant curvature, so every segment is then
//! validated. The deviation of a cubic from a chord at the parametric midpoint has a closed form,
//! and a bound on the backward travel along the chord detects cusps and loops. If any segment of
//! a cubic fails, the cubic takes a scalar slow path, which recursively subdivides the failing
//! segments.
//!
//! Each stage is a serial dependency chain within a cubic, but cubics are independent of each
//! other. Path elements are therefore queued, and each stage runs over all cubics of a batch
//! before the next stage starts, so that out-of-order execution overlaps the chains of
//! different cubics.

use super::{Callback, LinePathEl};
use crate::flatten::TOL;
#[cfg(not(feature = "std"))]
use crate::kurbo::common::FloatFuncs as _;
use crate::kurbo::{CubicBez, Point, Vec2};
use alloc::vec::Vec;
use fearless_simd::*;

/// Upper bound on the integration steps of one cubic.
///
/// It is only reached by cubics far larger than any viewport.
const MAX_STEPS: usize = 1 << 16;

const TOL_F: f32 = TOL as f32;

/// The sagitta that the density targets. The margin absorbs the error of the density estimate
/// where curvature varies along a segment.
const DENSITY_TOL: f32 = 0.9 * TOL_F;

/// The ratio of integration steps to the segment count of Wang's formula, `sqrt(TOL /
/// DENSITY_TOL)`.
///
/// The density is at most `sqrt(0.75 max |E| / DENSITY_TOL)`, which is this ratio times Wang's
/// count, so the integral increases by at most 1 per step.
const STEP_SCALE: f32 = 1.054_092_6;

/// A segment fails validation if its sagitta exceeds this.
const SPLIT_TOL: f32 = TOL_F;

/// A segment fails validation if the bound on the backward travel of the curve along its chord
/// exceeds this.
const TURN_TOL: f32 = 0.25 * TOL_F;

/// The deviation at the sample points that the slow path subdivides to. The margin covers the
/// deviation between the samples.
const REFINE_TOL: f32 = 0.9 * TOL_F;

/// The batch is flushed when it has this many path elements.
const MAX_JOBS: usize = 64;

/// The batch is flushed when its cubics have this many integration steps in total.
const MAX_BATCH_STEPS: usize = 1024;

/// The power basis `[d0, e0, f]` of a cubic with `B(0) = 0`:
/// `B(t) = 3 d0 t + 3 e0 t² + f t³`, `D(t) = d0 + 2 e0 t + f t²`, and `E(t) = e0 + f t`.
type Coeffs = [[f32; 2]; 3];

#[inline(always)]
fn dot(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

#[inline(always)]
fn cross(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[1] - a[1] * b[0]
}

/// A queued path element.
#[derive(Clone, Copy, Debug)]
enum Job {
    Move(Point),
    Line(Point),
    /// The cubic at this index in [`Batch::cubics`].
    Cubic(u32),
}

/// A queued cubic.
///
/// Its intermediate values are in the buffers of [`Batch`], starting at index `at`.
#[derive(Clone, Copy, Debug)]
struct Cubic {
    coeffs: Coeffs,
    /// The translation from the coordinates of `coeffs` to those of the path.
    origin: Vec2,
    /// The exact end point, in the coordinates of the path.
    end: Point,
    at: u32,
    /// The number of integration steps, a multiple of 4.
    steps: u32,
    /// `1 / steps`.
    dt: f32,
    /// The number of segments, at most `steps`.
    segs: u32,
    /// Whether any segment failed validation.
    flagged: bool,
}

/// The queue of path elements, and the scratch buffers for flattening its cubics.
#[derive(Default, Debug)]
pub(super) struct Batch {
    jobs: Vec<Job>,
    cubics: Vec<Cubic>,
    /// The total number of integration steps of `cubics`.
    sums_len: usize,
    /// For each integration step, the cumulative sum of the density integral.
    sums: Vec<f32>,
    /// For each segment, the parameter of its end point.
    ts: Vec<f32>,
    /// For each segment, the coordinates of its end point, interleaved.
    pts: Vec<f32>,
    /// The interior points of a cubic that took the slow path.
    refined: Vec<[f32; 2]>,
}

/// A [`Callback`] adapter that flattens cubics in batches.
///
/// While cubics are queued, other path elements are queued behind them, which preserves the
/// order of the output.
pub(super) struct Batcher<'a, S, C> {
    simd: S,
    batch: &'a mut Batch,
    callback: &'a mut C,
}

impl<S: Simd, C: Callback> Callback for Batcher<'_, S, C> {
    #[inline(always)]
    fn callback(&mut self, el: LinePathEl) {
        if self.batch.jobs.is_empty() {
            self.callback.callback(el);
        } else {
            self.push(match el {
                LinePathEl::MoveTo(p) => Job::Move(p),
                LinePathEl::LineTo(p) => Job::Line(p),
            });
        }
    }
}

impl<'a, S: Simd, C: Callback> Batcher<'a, S, C> {
    #[inline(always)]
    pub(super) fn new(simd: S, batch: &'a mut Batch, callback: &'a mut C) -> Self {
        // The queue is only non-empty here if a callback panicked during an earlier path.
        batch.jobs.clear();
        batch.cubics.clear();
        batch.sums_len = 0;
        Self {
            simd,
            batch,
            callback,
        }
    }

    /// Emit all queued path elements.
    #[inline(always)]
    pub(super) fn finish(&mut self) {
        if !self.batch.jobs.is_empty() {
            self.flush();
        }
    }

    #[inline(always)]
    fn push(&mut self, job: Job) {
        self.batch.jobs.push(job);
        if self.batch.jobs.len() >= MAX_JOBS || self.batch.sums_len >= MAX_BATCH_STEPS {
            self.flush();
        }
    }

    /// Queue the cubic `c + origin`, whose exact end point is `end`.
    ///
    /// `c` is flattened in `f32`, so `c.p0` should be the origin.
    #[inline(always)]
    pub(super) fn cubic(&mut self, c: CubicBez, origin: Vec2, end: Point) {
        let p1 = [c.p1.x as f32, c.p1.y as f32];
        let p2 = [c.p2.x as f32, c.p2.y as f32];
        let p3 = [c.p3.x as f32, c.p3.y as f32];
        let sub = |a: [f32; 2], b: [f32; 2]| [a[0] - b[0], a[1] - b[1]];
        let d0 = p1;
        let d1 = sub(p2, p1);
        let d2 = sub(p3, p2);
        let e0 = sub(d1, d0);
        let e1 = sub(d2, d1);
        let f = sub(e1, e0);

        // Wang's formula: `n = sqrt(0.75 max |E| / tol)` uniform segments are within `tol`. This
        // is `n⁴`.
        let e_max_2 = dot(e0, e0).max(dot(e1, e1));
        let n_wang_4 = (0.75 / TOL_F) * (0.75 / TOL_F) * e_max_2;
        // A cubic with non-finite coordinates has no meaningful flattening.
        if n_wang_4 <= 1.0 || !n_wang_4.is_finite() {
            self.callback(LinePathEl::LineTo(end));
            return;
        }
        const FOUR_STEPS: f32 = (4.0 / STEP_SCALE) * (4.0 / STEP_SCALE);
        let steps = if n_wang_4 <= FOUR_STEPS * FOUR_STEPS {
            4
        } else {
            ((n_wang_4.sqrt().sqrt() * STEP_SCALE).ceil() as usize)
                .min(MAX_STEPS)
                .next_multiple_of(4)
        };
        let index = self.batch.cubics.len() as u32;
        self.batch.cubics.push(Cubic {
            coeffs: [d0, e0, f],
            origin,
            end,
            at: self.batch.sums_len as u32,
            steps: steps as u32,
            dt: 1.0 / steps as f32,
            segs: 0,
            flagged: false,
        });
        self.batch.sums_len += steps;
        self.push(Job::Cubic(index));
    }

    /// Flatten the queued cubics, and emit the queue.
    #[inline(always)]
    fn flush(&mut self) {
        let simd = self.simd;
        let Batch {
            jobs,
            cubics,
            sums_len,
            sums,
            ts,
            pts,
            refined,
        } = &mut *self.batch;
        // The inversion writes up to 4 parameters past the last integration step of a cubic.
        let len = *sums_len + 4;
        if sums.len() < len {
            sums.resize(len, 0.0);
            ts.resize(len, 0.0);
            pts.resize(2 * len, 0.0);
        }
        let zero = f32x4::splat(simd, 0.0);
        let iota = f32x4::from_slice(simd, &[0.0, 1.0, 2.0, 3.0]);
        let slide = |a: f32x4<S>, b: f32x4<S>| simd.slide_f32x4::<3>(a, b);

        // Stage 1: the cumulative sum of the density integral.
        for c in cubics.iter() {
            let mut total = 0.0;
            let sums = sums[c.at as usize..][..c.steps as usize].as_chunks_mut::<4>();
            for (i, sums) in sums.0.iter_mut().enumerate() {
                (integrate(simd, c.coeffs, c.dt, i) + total).store_slice(sums);
                total = sums[3];
            }
        }

        // Stage 2: the parameters of the subdivision points, by inverting the cumulative sum,
        // which is interpolated linearly within a step.
        for c in cubics.iter_mut() {
            let (at, steps) = (c.at as usize, c.steps as usize);
            let total = sums[at + steps - 1];
            let n = (total.ceil() as usize).max(1);
            c.segs = n as u32;
            let ts = &mut ts[at..];
            if n >= 2 {
                // Point `k` is where the integral reaches `k u`. A step increases the integral by
                // at most 1, and `u > 1/2`, so a step contains at most two points.
                let u = total / n as f32;
                let inv_u = n as f32 / total;
                let dt = c.dt;
                let (mut prev_sum, mut prev_count) = (zero, zero);
                for (i, sums) in sums[at..at + steps].as_chunks::<4>().0.iter().enumerate() {
                    let sum = f32x4::from_slice(simd, sums);
                    // The number of interior points before the end of each step, and before
                    // its start.
                    let count = ((sum * inv_u).ceil() - 1.0).max(0.0).min((n - 1) as f32);
                    let before = slide(prev_count, count);
                    let sum_before = slide(prev_sum, sum);
                    let dt_per_sum = dt / (sum - sum_before);
                    let first = before.mul_add(u, u) - sum_before;
                    let t_first = first.mul_add(dt_per_sum, (iota + (4 * i) as f32) * dt);
                    let t_second = t_first + dt_per_sum * u;
                    let (mut index, mut t) = ([0; 4], [0.0; 8]);
                    simd.cvt_u32_f32x4(before).store_slice(&mut index);
                    simd.combine_f32x4(t_first.zip_low(t_second), t_first.zip_high(t_second))
                        .store_slice(&mut t);
                    // Both candidates are stored unconditionally. Those of a step with fewer than
                    // two points are overwritten by the following steps.
                    for (index, t) in index.iter().zip(t.as_chunks::<2>().0) {
                        ts[*index as usize..][..2].copy_from_slice(t);
                    }
                    (prev_sum, prev_count) = (sum, count);
                }
            }
            // The last segment ends at `t = 1`, as do the degenerate segments that pad its
            // group of 4.
            ts[n - 1..n + 3].copy_from_slice(&[1.0; 4]);
        }

        // Stage 3: the subdivision points, and the validation of the segments.
        for c in cubics.iter_mut() {
            let at = c.at as usize;
            let mut carry = [zero; 3];
            let mut bad = zero;
            for i in (at..at + c.segs as usize).step_by(4) {
                let tb = f32x4::from_slice(simd, &ts[i..i + 4]);
                let pts = &mut pts[2 * i..2 * i + 8];
                bad = bad.max(segments(simd, c.coeffs, tb, &mut carry, pts));
            }
            c.flagged = bad.reduce_max() > 0.0;
        }

        for job in jobs.iter() {
            match *job {
                Job::Move(p) => self.callback.callback(LinePathEl::MoveTo(p)),
                Job::Line(p) => self.callback.callback(LinePathEl::LineTo(p)),
                Job::Cubic(index) => {
                    let c = &cubics[index as usize];
                    let (at, n) = (c.at as usize, c.segs as usize);
                    let points = if c.flagged {
                        subdivide(c, &ts[at..at + n], &pts[2 * at..2 * (at + n)], refined);
                        refined.as_slice()
                    } else {
                        pts[2 * at..2 * (at + n - 1)].as_chunks::<2>().0
                    };
                    for p in points {
                        let p = Point::new(p[0] as f64, p[1] as f64) + c.origin;
                        self.callback.callback(LinePathEl::LineTo(p));
                    }
                    // Emit the end point exactly, so that the subpath stays watertight.
                    self.callback.callback(LinePathEl::LineTo(c.end));
                }
            }
        }
        jobs.clear();
        cubics.clear();
        *sums_len = 0;
    }
}

/// The cumulative sum of the density integral over integration steps `4 i..4 i + 4`, starting
/// from zero.
#[inline(always)]
fn integrate<S: Simd>(simd: S, [d0, e0, f]: Coeffs, dt: f32, i: usize) -> f32x4<S> {
    // E(t) × D(t) = (e0 + f t) × (d0 + 2 e0 t + f t²) = e0 × d0 + (f × d0) t + (f × e0) t².
    let c0 = cross(e0, d0);
    let c1 = cross(f, d0);
    let c2 = cross(f, e0);

    let zero = f32x4::splat(simd, 0.0);
    let half_iota = f32x4::from_slice(simd, &[0.5, 1.5, 2.5, 3.5]);
    let t = (half_iota + (4 * i) as f32) * dt;
    let dx = t.mul_add(f[0], 2.0 * e0[0]).mul_add(t, d0[0]);
    let dy = t.mul_add(f[1], 2.0 * e0[1]).mul_add(t, d0[1]);
    let speed_2 = dy.mul_add(dy, dx * dx);
    let ed = t.mul_add(c2, c1).mul_add(t, c0).abs();
    let inc = (ed / speed_2.sqrt() * (0.75 / DENSITY_TOL * dt * dt)).sqrt();
    // The density is unbounded at a cusp. The clamp also maps the NaN of `0 / 0` to 1.
    let inc = inc.min_precise(1.0);
    // Prefix sum.
    let s = inc + simd.slide_f32x4::<3>(zero, inc);
    s + simd.slide_f32x4::<2>(zero, s)
}

/// Evaluate the end points of four consecutive segments, at the parameters `tb`, into `pts`,
/// and validate the segments. Returns 1 in the lanes of segments that failed, and 0 otherwise.
///
/// `carry` holds the parameters and coordinates of the end points of the previous four segments.
/// A degenerate segment, with equal start and end parameters, passes.
#[inline(always)]
fn segments<S: Simd>(
    simd: S,
    [d0, e0, f]: Coeffs,
    tb: f32x4<S>,
    carry: &mut [f32x4<S>; 3],
    pts: &mut [f32],
) -> f32x4<S> {
    let slide = |a: f32x4<S>, b: f32x4<S>| simd.slide_f32x4::<3>(a, b);
    let bx = tb.mul_add(f[0], 3.0 * e0[0]).mul_add(tb, 3.0 * d0[0]) * tb;
    let by = tb.mul_add(f[1], 3.0 * e0[1]).mul_add(tb, 3.0 * d0[1]) * tb;
    let (ta, ax, ay) = (
        slide(carry[0], tb),
        slide(carry[1], bx),
        slide(carry[2], by),
    );
    *carry = [tb, bx, by];
    simd.combine_f32x4(bx.zip_low(by), bx.zip_high(by))
        .store_slice(pts);

    // With `h = tb - ta` and `t_mid = (ta + tb) / 2`, the curve at `t_mid` minus the midpoint of
    // the chord is exactly `m = -3/4 h² E(t_mid)`. The sagitta is its component normal to the
    // chord.
    let (chx, chy) = (bx - ax, by - ay);
    let h = tb - ta;
    let k = h * h * -0.75;
    let t_mid = (ta + tb) * 0.5;
    let mx = t_mid.mul_add(f[0], e0[0]) * k;
    let my = t_mid.mul_add(f[1], e0[1]) * k;
    let len_2 = chy.mul_add(chy, chx * chx);
    let inv_len = 1.0 / len_2.sqrt();
    let sag = chx.mul_add(my, -(chy * mx)) * inv_len;

    // The velocity along the chord is `3 q(t) / len`, with `q(t) = D(t) · chord`, a quadratic.
    // Its Bernstein coefficients over `[ta, tb]` are `q0`, `q1` and `q2`, and their minimum is
    // a lower bound on `q`. The integral of `q` is positive, as the curve ends at the end of
    // the chord, which limits the integral of its negative part to `h / 2` times that minimum.
    // The backward travel is thus at most `3/2 h |min q| / len`.
    let a2 = chy.mul_add(f[1], chx * f[0]);
    let b2 = chy.mul_add(e0[1], chx * e0[0]);
    let c2 = chy.mul_add(d0[1], chx * d0[0]);
    let q0 = ta.mul_add(a2, b2 + b2).mul_add(ta, c2);
    let q1 = (ta * tb).mul_add(a2, (ta + tb).mul_add(b2, c2));
    let q2 = tb.mul_add(a2, b2 + b2).mul_add(tb, c2);
    let back = q0.min(q1).min(q2) * h * inv_len;

    // If `|m|` exceeds the chord length, as in a loop, the midpoint is not representative of
    // the deviation.
    let off = my.mul_add(my, mx * mx);
    let bad = sag.abs().simd_gt(SPLIT_TOL) | back.simd_lt(-TURN_TOL / 1.5) | off.simd_gt(len_2);
    bad.select(f32x4::splat(simd, 1.0), f32x4::splat(simd, 0.0))
}

/// The slow path: write the interior points of a cubic to `out`, with the segments that need
/// it subdivided further.
///
/// `ts` and `pts` hold the parameters and coordinates of the end points of its segments.
#[inline(never)]
fn subdivide(c: &Cubic, ts: &[f32], pts: &[f32], out: &mut Vec<[f32; 2]>) {
    out.clear();
    let mut a = (0.0, [0.0; 2]);
    for (i, (&t, p)) in ts.iter().zip(pts.as_chunks::<2>().0).enumerate() {
        refine(c.coeffs, a, (t, *p), 0, out);
        if i + 1 < ts.len() {
            out.push(*p);
        }
        a = (t, *p);
    }
}

/// Recursively subdivide the segment from `pa = B(ta)` to `pb = B(tb)`, pushing the new points
/// to `out`, until each piece is within [`REFINE_TOL`] of the curve at its sample points: the
/// parametric midpoint, or the turning points of the curve along the chord and the midpoints
/// between them.
fn refine(
    coeffs @ [d0, e0, f]: Coeffs,
    (ta, pa): (f32, [f32; 2]),
    (tb, pb): (f32, [f32; 2]),
    depth: usize,
    out: &mut Vec<[f32; 2]>,
) {
    const MAX_DEPTH: usize = 10;
    let h = tb - ta;
    if depth > MAX_DEPTH || h <= 1e-6 {
        return;
    }
    let eval = |t: f32| {
        [
            ((f[0] * t + 3.0 * e0[0]) * t + 3.0 * d0[0]) * t,
            ((f[1] * t + 3.0 * e0[1]) * t + 3.0 * d0[1]) * t,
        ]
    };
    // Wang's bound: the whole piece is within `3/4 h² max |E|` of the chord.
    let ea = [e0[0] + f[0] * ta, e0[1] + f[1] * ta];
    let eb = [e0[0] + f[0] * tb, e0[1] + f[1] * tb];
    let bound = 0.75 * h * h;
    if bound * bound * dot(ea, ea).max(dot(eb, eb)) <= REFINE_TOL * REFINE_TOL {
        return;
    }
    let ch = [pb[0] - pa[0], pb[1] - pa[1]];
    let len_2 = dot(ch, ch);
    // The squared distance from `B(t)` to the chord (as a segment), times `len_2`. For a
    // zero-length chord, the squared distance to `pa`, with `limit` scaled to match.
    let dist = |t: f32| {
        let p = eval(t);
        let p = [p[0] - pa[0], p[1] - pa[1]];
        let along = dot(p, ch);
        let beyond = (-along).max(along - len_2).max(0.0);
        let across = cross(p, ch);
        if len_2 > 0.0 {
            beyond * beyond + across * across
        } else {
            dot(p, p)
        }
    };
    let limit = REFINE_TOL * REFINE_TOL * if len_2 > 0.0 { len_2 } else { 1.0 };
    let t_mid = 0.5 * (ta + tb);
    // The turning points along the chord are the roots of `q(t) = D(t) · chord`.
    let (qa, qb, qc) = (dot(f, ch), 2.0 * dot(e0, ch), dot(d0, ch));
    let disc = qb * qb - 4.0 * qa * qc;
    // The common case has no root in `(ta, tb)`: `q` is non-negative at both ends, and has no
    // interior minimum below zero.
    let forwards = (qa * ta + qb) * ta + qc >= 0.0 && (qa * tb + qb) * tb + qc >= 0.0;
    let dips = 2.0 * qa * ta + qb < 0.0 && 2.0 * qa * tb + qb > 0.0 && disc > 0.0;
    let mut turns = [f32::NAN; 2];
    if !forwards || dips {
        if qa != 0.0 && disc >= 0.0 {
            let q = -0.5 * (qb + disc.sqrt().copysign(qb));
            turns = [(q / qa).min(qc / q), (q / qa).max(qc / q)];
        } else if qa == 0.0 && qb != 0.0 {
            turns = [-qc / qb; 2];
        }
    }
    let inside = |r: f32| r > ta && r < tb;
    let (split, far) = match (inside(turns[0]), inside(turns[1])) {
        (false, false) => (t_mid, dist(t_mid)),
        (first, second) => {
            // The curve is monotonic along the chord between the turning points, so each such
            // part is sampled at its parametric midpoint, in addition to the turning points.
            let r0 = if first { turns[0] } else { turns[1] };
            let r1 = if second { turns[1] } else { turns[0] };
            let far = dist(r0)
                .max(dist(r1))
                .max(dist(0.5 * (ta + r0)))
                .max(dist(0.5 * (r0 + r1)))
                .max(dist(0.5 * (r1 + tb)));
            (r0, far)
        }
    };
    if far <= limit {
        return;
    }
    let mid = (split, eval(split));
    refine(coeffs, (ta, pa), mid, depth + 1, out);
    out.push(mid.1);
    refine(coeffs, mid, (tb, pb), depth + 1, out);
}
