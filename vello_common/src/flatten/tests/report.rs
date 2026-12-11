// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! A report of the segment count and errors of every case, through [`fill`](super::fill) and
//! through kurbo, for comparing flattening algorithms. Run it with
//! `cargo test -p vello_common --release --features pico_svg flatten::tests::report -- --ignored
//! --nocapture`. Without `pico_svg`, it leaves out the curves of the Ghostscript tiger.

#[cfg(feature = "pico_svg")]
use super::{Case, PLACEMENT};
use super::{
    Measurement, TOL, fill_polyline, hairpins, measure, named_cases, near_cusps, perturbed_cusps,
    random_cases,
};
use crate::kurbo::{BezPath, CubicBez, ParamCurve, Point};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use fearless_simd::Level;

type Flattener = fn(CubicBez) -> Result<Vec<Point>, String>;

/// The distance and coverage errors of `c` flattened with `flatten`.
fn measure_both(flatten: Flattener, c: CubicBez) -> Result<(Measurement, f64), String> {
    let polyline = flatten(c)?;
    let m = measure(c, &polyline)?;
    let coverage = coverage_err(c, &polyline, (32 * m.segments).max(4096));
    Ok((m, coverage))
}

/// The cubics of the Ghostscript tiger at `scale`: those of its fills, and of its strokes after
/// stroke expansion.
#[cfg(feature = "pico_svg")]
fn tiger_cases(scale: f64) -> Vec<Case> {
    use crate::kurbo::{Affine, PathSeg, Stroke, StrokeCtx};
    use crate::pico_svg::{Item, PicoSvg};

    fn walk(items: &[Item], affine: Affine, scale: f64, out: &mut Vec<CubicBez>) {
        let mut stroke_ctx = StrokeCtx::default();
        for item in items {
            match item {
                Item::Fill(fill) => {
                    out.extend((affine * fill.path.clone()).segments().filter_map(
                        |seg| match seg {
                            PathSeg::Cubic(c) => Some(c),
                            _ => None,
                        },
                    ));
                }
                Item::Stroke(stroke) => {
                    let style = Stroke::new(stroke.width * scale);
                    crate::flatten::expand_stroke(
                        (affine * stroke.path.clone()).iter(),
                        &style,
                        TOL,
                        &mut stroke_ctx,
                    );
                    out.extend(stroke_ctx.output().segments().filter_map(|seg| match seg {
                        PathSeg::Cubic(c) => Some(c),
                        _ => None,
                    }));
                }
                Item::Group(group) => walk(&group.children, affine * group.affine, scale, out),
            }
        }
    }

    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../assets/Ghostscript_Tiger.svg"
    );
    let svg = PicoSvg::load(&std::fs::read_to_string(path).unwrap(), 1.0).unwrap();
    let mut cubics = Vec::new();
    walk(&svg.items, Affine::scale(scale), scale, &mut cubics);
    cubics
        .into_iter()
        .enumerate()
        .map(|(i, c)| Case::placed(format!("tiger x{scale} {i}"), c, PLACEMENT))
        .collect()
}

/// Flatten `c` with kurbo, in `f64`, as a baseline for the report.
fn kurbo_polyline(c: CubicBez) -> Result<Vec<Point>, String> {
    use crate::kurbo::PathEl;

    let mut path = BezPath::new();
    path.move_to(c.p0);
    path.curve_to(c.p1, c.p2, c.p3);
    let mut polyline = Vec::new();
    crate::kurbo::flatten(&path, TOL, |el| {
        if let PathEl::MoveTo(p) | PathEl::LineTo(p) = el {
            polyline.push(p);
        }
    });
    Ok(polyline)
}

/// Add the signed area that the line from `p0` to `p1` covers in each pixel to `acc`, keyed by
/// `(row, column)`.
///
/// Summing a row of `acc` from left to right gives the coverage of each pixel in that row, as in
/// an accumulation rasterizer.
fn accumulate_line(acc: &mut BTreeMap<(i64, i64), f64>, p0: Point, p1: Point) {
    if p0.y == p1.y {
        return;
    }
    let (dir, p0, p1) = if p0.y < p1.y {
        (1.0, p0, p1)
    } else {
        (-1.0, p1, p0)
    };
    let mut add = |y: i64, x: i64, v: f64| *acc.entry((y, x)).or_insert(0.0) += v;
    let dxdy = (p1.x - p0.x) / (p1.y - p0.y);
    let mut x = p0.x;
    for y in (p0.y.floor() as i64)..(p1.y.ceil() as i64) {
        let dy = ((y + 1) as f64).min(p1.y) - (y as f64).max(p0.y);
        let x_next = x + dxdy * dy;
        let d = dy * dir;
        let (x0, x1) = if x < x_next { (x, x_next) } else { (x_next, x) };
        let x0_floor = x0.floor();
        let x0i = x0_floor as i64;
        let x1_ceil = x1.ceil();
        let x1i = x1_ceil as i64;
        if x1i <= x0i + 1 {
            let x_mid = 0.5 * (x + x_next) - x0_floor;
            add(y, x0i, d - d * x_mid);
            add(y, x0i + 1, d * x_mid);
        } else {
            let s = (x1 - x0).recip();
            let x0f = x0 - x0_floor;
            let a0 = 0.5 * s * (1.0 - x0f) * (1.0 - x0f);
            let x1f = x1 - x1_ceil + 1.0;
            let am = 0.5 * s * x1f * x1f;
            add(y, x0i, d * a0);
            if x1i == x0i + 2 {
                add(y, x0i + 1, d * (1.0 - a0 - am));
            } else {
                let a1 = s * (1.5 - x0f);
                add(y, x0i + 1, d * (a1 - a0));
                for xi in x0i + 2..x1i - 1 {
                    add(y, xi, d * s);
                }
                let a2 = a1 + (x1i - x0i - 3) as f64 * s;
                add(y, x1i - 1, d * (1.0 - a2 - am));
            }
            add(y, x1i, d * am);
        }
        x = x_next;
    }
}

/// The largest difference in pixel coverage between filling with the curve and with the
/// polyline.
///
/// The region between the two is rasterized exactly, with the curve itself approximated by
/// `samples` uniform steps in t. Unlike the distance, this ignores excursions that cover no area,
/// such as a collinear cubic that runs past its end points and back. Where the curve passes
/// through a pixel more than once, as at a near-cusp, the errors of each pass add up.
fn coverage_err(c: CubicBez, polyline: &[Point], samples: usize) -> f64 {
    let mut acc = BTreeMap::new();
    let curve = (0..=samples).map(|i| c.eval(i as f64 / samples as f64));
    let mut prev = c.p0;
    for p in curve.chain(polyline.iter().rev().copied()).chain([c.p0]) {
        accumulate_line(&mut acc, prev, p);
        prev = p;
    }
    let (mut row, mut sum, mut worst) = (i64::MIN, 0.0, 0.0_f64);
    for (&(y, _), &v) in &acc {
        if y != row {
            (row, sum) = (y, 0.0);
        }
        sum += v;
        worst = worst.max(sum.abs());
    }
    worst
}

/// Print the segment count and errors of every case, through [`fill`] and through kurbo, for
/// comparing flattening algorithms.
#[test]
#[ignore = "prints a report instead of checking anything"]
#[expect(clippy::print_stdout, reason = "the report is the output of this test")]
fn report() {
    use std::println;

    let flatteners: [(&str, Flattener); 2] = [
        ("fill", |c| fill_polyline(Level::new(), c)),
        ("kurbo", kurbo_polyline),
    ];

    println!("{:<30} {:>24} {:>24}", "", "fill", "kurbo (f64)");
    println!(
        "{:<30} {:>8}{:>8}{:>8} {:>8}{:>8}{:>8}",
        "case", "segs", "dist", "cov", "segs", "dist", "cov"
    );
    for case in named_cases() {
        let mut row = format!("{:<30}", case.name);
        for (_, flatten) in flatteners {
            match measure_both(flatten, case.c) {
                Ok((m, coverage)) => {
                    row += &format!(" {:>8}{:>8.3}{coverage:>8.3}", m.segments, m.err / TOL);
                }
                Err(e) => row += &format!(" {e:>24}"),
            }
        }
        println!("{row}");
    }
    println!("(dist is the distance in units of the tolerance, cov the coverage error in a pixel)");

    let mut sets = vec![
        (String::from("random"), random_cases(10_000)),
        (String::from("perturbed cusps"), perturbed_cusps(10_000)),
        (String::from("hairpins"), hairpins(5_000)),
    ];
    for gap in [1e-2, 1e-4, 1e-6, 0.0] {
        sets.push((format!("near cusps, gap {gap:e}"), near_cusps(2_500, gap)));
    }
    #[cfg(feature = "pico_svg")]
    for scale in [1.0, 4.0, 16.0] {
        sets.push((format!("tiger x{scale}"), tiger_cases(scale)));
    }
    for (set, cases) in sets {
        for (name, flatten) in flatteners {
            let (mut segments, mut malformed) = (0, 0);
            let mut over = [0; 4];
            let (mut worst, mut worst_coverage) = ((0.0_f64, ""), (0.0_f64, ""));
            for case in &cases {
                match measure_both(flatten, case.c) {
                    Ok((m, coverage)) => {
                        segments += m.segments;
                        for (count, ratio) in over.iter_mut().zip([1.0, 1.25, 1.5, 2.0]) {
                            *count += usize::from(m.err > TOL * ratio);
                        }
                        if m.err > worst.0 {
                            worst = (m.err, &case.name);
                        }
                        if coverage > worst_coverage.0 {
                            worst_coverage = (coverage, &case.name);
                        }
                    }
                    Err(_) => malformed += 1,
                }
            }
            println!(
                "{set} x{} with {name}: {segments} segments, {malformed} malformed\n  \
                 distance: max {:.3} tol ({}), over 1/1.25/1.5/2 tol: {over:?}\n  \
                 coverage: max {:.3} ({})",
                cases.len(),
                worst.0 / TOL,
                worst.1,
                worst_coverage.0,
                worst_coverage.1,
            );
        }
    }
}
