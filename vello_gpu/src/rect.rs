// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Helpers for decomposing rectangles used by the rectangle fast path.

use vello_common::geometry::RectU16;
use vello_common::kurbo::Rect;

/// The threshold of the rectangle size after which a rectangle should be split up
/// into multiple smaller ones.
const LARGE_RECT_SPLIT_THRESHOLD: u16 = 32;

/// Integer rectangle geometry and the alphas of its boundary pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RectPart {
    /// Pixel-aligned bounds of this rectangle part.
    pub(crate) rect: RectU16,
    /// Alphas of the left column, top row, right column and bottom row.
    pub(crate) alphas: [u8; 4],
}

impl RectPart {
    /// A part whose pixels are all fully covered.
    pub(crate) fn full(rect: RectU16) -> Self {
        Self {
            rect,
            alphas: [255; 4],
        }
    }

    pub(crate) fn is_full(&self) -> bool {
        self.alphas == [255; 4]
    }

    pub(crate) fn shift(self, shift: (i32, i32)) -> Self {
        Self {
            rect: self.rect.shift(shift),
            ..self
        }
    }
}

/// The edges of `rect` as `f32`, which `vello_common::rect` works on too, or `None` if they
/// coincide.
#[expect(
    clippy::cast_possible_truncation,
    reason = "recorded rect coordinates are clipped to the u16 viewport domain"
)]
#[inline(always)]
pub(crate) fn f32_edges(rect: &Rect) -> Option<[f32; 4]> {
    let edges = [rect.x0, rect.y0, rect.x1, rect.y1].map(|edge| edge as f32);
    let [x0, y0, x1, y1] = edges;
    (x0 < x1 && y0 < y1).then_some(edges)
}

/// The pixel bounds of a rect whose edges all lie on the pixel grid.
#[expect(
    clippy::cast_possible_truncation,
    reason = "recorded rect coordinates are clipped to the u16 viewport domain"
)]
#[inline(always)]
pub(crate) fn pixel_bounds(edges: [f32; 4]) -> Option<RectU16> {
    let pixels = edges.map(|edge| edge as u16);
    (pixels.map(f32::from) == edges)
        .then(|| RectU16::new(pixels[0], pixels[1], pixels[2], pixels[3]))
}

/// A decomposed rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SplitRect {
    /// Main rectangle interior, or the complete rectangle when it is not split.
    pub(crate) main: RectPart,
    /// Top antialiased strip, if required.
    pub(crate) top: Option<RectPart>,
    /// Bottom antialiased strip, if required.
    pub(crate) bottom: Option<RectPart>,
    /// Left antialiased strip between the top and bottom strips, if required.
    pub(crate) left: Option<RectPart>,
    /// Right antialiased strip between the top and bottom strips, if required.
    pub(crate) right: Option<RectPart>,
}

/// Decompose a rect with edges off the pixel grid into pixel-aligned parts.
///
/// The edges are those of [`f32_edges`]. The alphas are the ones `vello_common::rect`, which draws
/// rects under clip paths, gives the same columns and rows.
#[inline(always)]
pub(crate) fn split_rect([x0, y0, x1, y1]: [f32; 4]) -> SplitRect {
    let ([x, last_x], columns) = edge_pixels(x0, x1);
    let ([y, last_y], rows) = edge_pixels(y0, y1);
    let width = last_x - x + 1;
    let height = last_y - y + 1;
    let [left, right] = columns.map(coverage_to_alpha);
    let [top, bottom] = rows.map(coverage_to_alpha);

    // There's a balance to strike between reducing work in the fragment shader by splitting
    // out the inner part of the rectangle without anti-aliasing, and additional overhead
    // that arises from rendering 5 rectangles instead of just one. While the exact threshold
    // will obviously depend on the device, some experiments on a low-tier tablet showed that
    // `LARGE_RECT_SPLIT_THRESHOLD` seems to be a a reasonable value.
    if x1 - x0 < f32::from(LARGE_RECT_SPLIT_THRESHOLD)
        || y1 - y0 < f32::from(LARGE_RECT_SPLIT_THRESHOLD)
    {
        return SplitRect {
            main: RectPart {
                rect: RectU16::new(x, y, x + width, y + height),
                alphas: [left, top, right, bottom],
            },
            top: None,
            bottom: None,
            left: None,
            right: None,
        };
    }

    let has_left_aa = columns[0] < 1.0;
    let has_top_aa = rows[0] < 1.0;
    let has_right_aa = columns[1] < 1.0;
    let has_bottom_aa = rows[1] < 1.0;
    let has_top_strip = has_top_aa || has_left_aa || has_right_aa;
    let has_bottom_strip = has_bottom_aa || has_left_aa || has_right_aa;
    let left_inset = u16::from(has_left_aa);
    let right_inset = u16::from(has_right_aa);
    let top_inset = u16::from(has_top_strip);
    let bottom_inset = u16::from(has_bottom_strip);
    let inner_x = x + left_inset;
    let inner_y = y + top_inset;
    // Can't underflow because rectangles have at least `LARGE_RECT_SPLIT_THRESHOLD` in each
    // direction, which is larger than 2.
    let inner_width = width - left_inset - right_inset;
    let inner_height = height - top_inset - bottom_inset;

    // The top and bottom strips are one pixel high, and the left and right strips one pixel wide.
    SplitRect {
        main: RectPart::full(RectU16::new(
            inner_x,
            inner_y,
            inner_x + inner_width,
            inner_y + inner_height,
        )),
        top: has_top_strip.then_some(RectPart {
            rect: RectU16::new(x, y, x + width, y + 1),
            alphas: [left, top, right, top],
        }),
        bottom: has_bottom_strip.then_some(RectPart {
            rect: RectU16::new(x, y + height - 1, x + width, y + height),
            alphas: [left, bottom, right, bottom],
        }),
        left: has_left_aa.then_some(RectPart {
            rect: RectU16::new(x, inner_y, x + 1, inner_y + inner_height),
            alphas: [left, 255, left, 255],
        }),
        right: has_right_aa.then_some(RectPart {
            rect: RectU16::new(x + width - 1, inner_y, x + width, inner_y + inner_height),
            alphas: [right, 255, right, 255],
        }),
    }
}

/// The first and last pixel that the span from `lo` to `hi` touches, and their coverage as
/// `vello_common::rect` computes it.
///
/// `lo` must not be negative and must be less than `hi`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "recorded rect coordinates are clipped to the u16 viewport domain"
)]
fn edge_pixels(lo: f32, hi: f32) -> ([u16; 2], [f32; 2]) {
    // Truncating a non-negative value floors it.
    let first = lo as u16;
    let end = hi as u16;
    let last = if f32::from(end) < hi { end } else { end - 1 };
    let coverage = |pixel: u16| {
        let pixel = f32::from(pixel);
        (hi.min(pixel + 1.0) - lo.max(pixel)).clamp(0.0, 1.0)
    };
    ([first, last], [coverage(first), coverage(last)])
}

/// Quantize the coverage of a pixel to an alpha, as `vello_common::rect` does.
#[expect(
    clippy::cast_possible_truncation,
    reason = "coverage is between 0 and 1"
)]
fn coverage_to_alpha(coverage: f32) -> u8 {
    (coverage * 255.0 + 0.5) as u8
}

#[cfg(test)]
mod tests {
    use super::{RectPart, SplitRect, f32_edges, pixel_bounds, split_rect};

    use alloc::vec;
    use alloc::vec::Vec;
    use vello_common::fearless_simd::Level;
    use vello_common::geometry::RectU16;
    use vello_common::kurbo::Rect;
    use vello_common::strip::visit_strip_fill_segments;
    use vello_common::tile::Tile;

    fn part(x: u16, y: u16, width: u16, height: u16, alphas: [u8; 4]) -> RectPart {
        RectPart {
            rect: RectU16::new(x, y, x + width, y + height),
            alphas,
        }
    }

    fn edges(rect: &Rect) -> [f32; 4] {
        f32_edges(rect).unwrap()
    }

    #[test]
    fn splitter_keeps_small_rect_whole() {
        let rect = Rect::new(10.25, 20.5, 25.75, 35.25);
        let split = split_rect(edges(&rect));

        assert_eq!(
            split,
            SplitRect {
                main: part(10, 20, 16, 16, [191, 128, 191, 64]),
                top: None,
                bottom: None,
                left: None,
                right: None,
            }
        );
    }

    #[test]
    fn splitter_keeps_subpixel_rect_inside_one_pixel() {
        let rect = Rect::new(10.125, 20.25, 10.875, 20.75);
        let split = split_rect(edges(&rect));

        assert_eq!(
            split,
            SplitRect {
                main: part(10, 20, 1, 1, [191, 128, 191, 128]),
                top: None,
                bottom: None,
                left: None,
                right: None,
            }
        );
    }

    #[test]
    fn splitter_keeps_subpixel_rect_spanning_two_pixels_in_width() {
        let rect = Rect::new(10.75, 20.125, 11.25, 20.875);
        let split = split_rect(edges(&rect));

        assert_eq!(
            split,
            SplitRect {
                main: part(10, 20, 2, 1, [64, 191, 64, 191]),
                top: None,
                bottom: None,
                left: None,
                right: None,
            }
        );
    }

    #[test]
    fn splitter_keeps_subpixel_rect_spanning_two_pixels_in_height() {
        let rect = Rect::new(10.125, 20.75, 10.875, 21.25);
        let split = split_rect(edges(&rect));

        assert_eq!(
            split,
            SplitRect {
                main: part(10, 20, 1, 2, [191, 64, 191, 64]),
                top: None,
                bottom: None,
                left: None,
                right: None,
            }
        );
    }

    #[test]
    fn splitter_keeps_multi_pixel_width_rect_within_one_pixel_height() {
        let rect = Rect::new(10.25, 20.125, 14.75, 20.875);
        let split = split_rect(edges(&rect));

        assert_eq!(
            split,
            SplitRect {
                main: part(10, 20, 5, 1, [191; 4]),
                top: None,
                bottom: None,
                left: None,
                right: None,
            }
        );
    }

    #[test]
    fn splitter_keeps_multi_pixel_height_rect_within_one_pixel_width() {
        let rect = Rect::new(10.125, 20.25, 10.875, 24.75);
        let split = split_rect(edges(&rect));

        assert_eq!(
            split,
            SplitRect {
                main: part(10, 20, 1, 5, [191; 4]),
                top: None,
                bottom: None,
                left: None,
                right: None,
            }
        );
    }

    #[test]
    fn splitter_splits_large_rect_into_five_parts() {
        let rect = Rect::new(10.25, 20.5, 42.75, 52.75);
        let split = split_rect(edges(&rect));

        assert_eq!(
            split,
            SplitRect {
                main: part(11, 21, 31, 31, [255; 4]),
                top: Some(part(10, 20, 33, 1, [191, 128, 191, 128])),
                bottom: Some(part(10, 52, 33, 1, [191; 4])),
                left: Some(part(10, 21, 1, 31, [191, 255, 191, 255])),
                right: Some(part(42, 21, 1, 31, [191, 255, 191, 255])),
            }
        );
    }

    #[test]
    fn splitter_omits_unneeded_edge_parts() {
        let rect = Rect::new(10.0, 20.5, 42.0, 53.0);
        let split = split_rect(edges(&rect));

        assert_eq!(
            split,
            SplitRect {
                main: part(10, 21, 32, 32, [255; 4]),
                top: Some(part(10, 20, 32, 1, [255, 128, 255, 128])),
                bottom: None,
                left: None,
                right: None,
            }
        );
    }

    #[test]
    fn splitter_handles_large_rect_with_only_vertical_aa() {
        let rect = Rect::new(5.0, 2.25, 37.0, 34.75);
        let split = split_rect(edges(&rect));

        assert_eq!(
            split,
            SplitRect {
                main: part(5, 3, 32, 31, [255; 4]),
                top: Some(part(5, 2, 32, 1, [255, 191, 255, 191])),
                bottom: Some(part(5, 34, 32, 1, [255, 191, 255, 191])),
                left: None,
                right: None,
            }
        );
    }

    #[test]
    fn splitter_keeps_large_aligned_rect_as_single_main_rect() {
        let rect = Rect::new(10.0, 20.0, 42.0, 60.0);
        let split = split_rect(edges(&rect));

        assert_eq!(
            split,
            SplitRect {
                main: part(10, 20, 32, 40, [255; 4]),
                top: None,
                bottom: None,
                left: None,
                right: None,
            }
        );
    }

    #[test]
    fn splitter_skips_an_edge_that_f32_rounds_to_the_pixel_grid() {
        // `f32` rounds the left edge to 60000, so it needs no left strip.
        let split = split_rect(edges(&Rect::new(60000.0001, 0.5, 60040.0, 40.5)));
        assert_eq!(split.left, None);
        assert!(split.top.is_some());
    }

    #[test]
    fn edges_that_coincide_in_f32_have_no_pixels() {
        assert_eq!(f32_edges(&Rect::new(4300.3001, 1.0, 4300.3002, 2.0)), None);
    }

    #[test]
    fn pixel_bounds_need_every_edge_on_the_grid() {
        let bounds = |rect: Rect| pixel_bounds(f32_edges(&rect).unwrap());
        assert_eq!(
            bounds(Rect::new(10.0, 20.0, 42.0, 60.0)),
            Some(RectU16::new(10, 20, 42, 60))
        );
        assert_eq!(bounds(Rect::new(10.0, 20.0, 42.0, 60.5)), None);
        // `f32` rounds this edge to the pixel grid.
        assert_eq!(
            bounds(Rect::new(60000.0001, 0.0, 60010.0, 4.0)),
            Some(RectU16::new(60000, 0, 60010, 4))
        );
    }

    /// The parts that `push_rect` draws for `rect`.
    fn parts(rect: &Rect) -> Vec<RectPart> {
        let Some(edges) = f32_edges(rect) else {
            return Vec::new();
        };
        if let Some(pixels) = pixel_bounds(edges) {
            return vec![RectPart::full(pixels)];
        }
        let split = split_rect(edges);
        [
            Some(split.main),
            split.top,
            split.bottom,
            split.left,
            split.right,
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// The SIMD levels this machine supports.
    fn simd_levels() -> Vec<Level> {
        #[cfg_attr(
            not(any(target_arch = "x86", target_arch = "x86_64")),
            expect(unused_mut, reason = "only x86 has more than one level")
        )]
        let mut levels = vec![Level::baseline()];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Some(level) = Level::try_detect() {
            levels.extend(level.as_sse4_2().map(Level::Sse4_2));
            levels.extend(level.as_avx2().map(Level::Avx2));
            levels.extend(level.as_avx512().map(Level::Avx512));
        }
        levels
    }

    /// A tile-aligned window around `rect`.
    #[expect(clippy::cast_possible_truncation, reason = "test rects are within u16")]
    fn window(rect: &Rect) -> RectU16 {
        let tile_x = |x: f64| x as u16 / Tile::WIDTH * Tile::WIDTH;
        let tile_y = |y: f64| y as u16 / Tile::HEIGHT * Tile::HEIGHT;
        RectU16::new(
            tile_x(rect.x0),
            tile_y(rect.y0),
            tile_x(rect.x1) + Tile::WIDTH,
            tile_y(rect.y1) + Tile::HEIGHT,
        )
    }

    fn index(window: RectU16, x: u16, y: u16) -> usize {
        assert!(
            x >= window.x0 && x < window.x1 && y >= window.y0 && y < window.y1,
            "({x}, {y}) is outside {window:?}"
        );
        usize::from(y - window.y0) * usize::from(window.width()) + usize::from(x - window.x0)
    }

    /// The alphas `vello_common::rect` gives the pixels of `window`.
    fn strip_alphas(level: Level, rect: Rect, window: RectU16) -> Vec<u8> {
        let mut strips = Vec::new();
        let mut alphas = Vec::new();
        vello_common::rect::render(level, rect, &mut strips, &mut alphas);

        let mut image = vec![0; usize::from(window.width()) * usize::from(window.height())];
        let tile_bounds = RectU16::new(
            window.x0 / Tile::WIDTH,
            window.y0 / Tile::HEIGHT,
            window.x1 / Tile::WIDTH,
            window.y1 / Tile::HEIGHT,
        );
        visit_strip_fill_segments(
            &strips,
            tile_bounds,
            &mut image,
            |image, segment| {
                for (column, x) in (segment.x0()..segment.x1()).enumerate() {
                    for row in 0..Tile::HEIGHT {
                        let alpha_idx = segment.alpha_idx as usize
                            + column * usize::from(Tile::HEIGHT)
                            + usize::from(row);
                        image[index(window, x, segment.y() + row)] = alphas[alpha_idx];
                    }
                }
            },
            |image, segment| {
                for x in segment.x0()..segment.x1() {
                    for row in 0..Tile::HEIGHT {
                        image[index(window, x, segment.y() + row)] = 255;
                    }
                }
            },
        );
        image
    }

    /// The alphas the shader gives the pixels of `window` for `parts`, and which of them are
    /// corners of the rect the parts make up.
    ///
    /// Also checks that a part is full exactly when all of its pixels are fully covered.
    fn part_alphas(parts: &[RectPart], window: RectU16) -> (Vec<u8>, Vec<bool>) {
        let mut image = vec![0; usize::from(window.width()) * usize::from(window.height())];
        let mut corners = vec![false; image.len()];
        let mut drawn = vec![false; image.len()];
        // The rect's own corners, where the alphas may be one level off.
        let first_x = parts.iter().map(|part| part.rect.x0).min().unwrap_or(0);
        let first_y = parts.iter().map(|part| part.rect.y0).min().unwrap_or(0);
        let last_x = parts.iter().map(|part| part.rect.x1 - 1).max().unwrap_or(0);
        let last_y = parts.iter().map(|part| part.rect.y1 - 1).max().unwrap_or(0);
        for part in parts {
            let [left, top, right, bottom] = part.alphas;
            let RectU16 { x0, y0, x1, y1 } = part.rect;
            let mut covered = true;
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = index(window, x, y);
                    assert!(!drawn[i], "pixel ({x}, {y}) is drawn twice");
                    drawn[i] = true;
                    let column = if x == x0 {
                        Some(left)
                    } else {
                        (x == x1 - 1).then_some(right)
                    };
                    let row = if y == y0 {
                        Some(top)
                    } else {
                        (y == y1 - 1).then_some(bottom)
                    };
                    corners[i] = (x == first_x || x == last_x) && (y == first_y || y == last_y);
                    let product = u16::from(column.unwrap_or(255)) * u16::from(row.unwrap_or(255));
                    image[i] = u8::try_from((product + 127) / 255).unwrap();
                    covered &= image[i] == 255;
                }
            }
            assert_eq!(part.is_full(), covered, "{part:?}");
        }
        (image, corners)
    }

    /// Rects with edges on a 1/16 grid or less than half an alpha step from the pixel grid, from
    /// slivers to sizes around the split threshold, near the origin and at large coordinates on
    /// one or both axes, and rects whose coverage times 255 is within a few `f32` steps of
    /// k + 0.5.
    fn rects() -> Vec<Rect> {
        let mut rects = Vec::new();
        let offsets = (0..16)
            .map(|i| f64::from(i) / 16.0)
            .chain([0.001, 0.0019, 0.001955, 0.998045, 0.999, 0.9981]);
        let sizes = [
            (0.3, 0.7),
            (0.75, 9.5),
            (1.0, 1.0),
            (1.4, 2.6),
            (9.5, 31.9),
            (31.9, 32.0),
            (32.0, 40.7),
            (32.1, 32.1),
            (40.7, 0.4),
        ];
        for (x, y) in [
            (3.0, 5.0),
            (4093.0, 5.0),
            (60001.0, 5.0),
            (60001.0, 60001.0),
        ] {
            for dx in offsets.clone() {
                for dy in offsets.clone() {
                    for (width, height) in sizes {
                        let (x0, y0) = (x + dx, y + dy);
                        rects.push(Rect::new(x0, y0, x0 + width, y0 + height));
                    }
                }
            }
        }

        #[expect(
            clippy::cast_possible_truncation,
            reason = "rounding to f32 on purpose"
        )]
        let nudge = |edge: f64, steps: i32| {
            f64::from(f32::from_bits(
                (edge as f32).to_bits().wrapping_add_signed(steps),
            ))
        };
        for k in 0..=255 {
            let tie = (f64::from(k) + 0.5) / 255.0;
            for steps in -2..=2 {
                rects.push(Rect::new(nudge(2.0 - tie, steps), 3.0, 9.0, 12.0));
                rects.push(Rect::new(1.0, 3.0, nudge(7.0 + tie, steps), 12.0));
                rects.push(Rect::new(3.0, nudge(2.0 - tie, steps), 12.0, 9.0));
                rects.push(Rect::new(3.0, 1.0, 12.0, nudge(7.0 + tie, steps)));
                if tie < 0.5 {
                    rects.push(Rect::new(nudge(2.0 - 2.0 * tie, steps), 3.5, 9.0, 12.0));
                    rects.push(Rect::new(3.5, nudge(2.0 - 2.0 * tie, steps), 12.0, 9.0));
                }
            }
        }

        rects.push(Rect::new(60000.001955, 60000.001955, 60010.0, 60010.0));
        rects.push(Rect::new(65520.3, 65520.6, 65527.0, 65527.0));
        rects.push(Rect::new(65480.3, 65480.6, 65531.7, 65531.7));
        rects.push(Rect::new(10.001, 10.001, 50.0, 50.0));
        rects.push(Rect::new(4300.3001, 1.0, 4300.3002, 2.0));
        rects
    }

    #[test]
    fn rect_parts_have_the_edge_alphas_of_the_strip_renderer() {
        let rects = rects();
        for level in simd_levels() {
            for rect in &rects {
                let window = window(rect);
                let expected = strip_alphas(level, *rect, window);
                let (actual, corners) = part_alphas(&parts(rect), window);
                for (i, (&expected, &actual)) in expected.iter().zip(&actual).enumerate() {
                    // The product of two quantized alphas can be one level off the quantized
                    // product of the coverages.
                    let tolerance = u8::from(corners[i]);
                    if expected.abs_diff(actual) > tolerance {
                        let width = usize::from(window.width());
                        panic!(
                            "{rect:?} at {level:?}: pixel ({}, {}) has alpha {actual}, \
                             the strip renderer {expected}",
                            usize::from(window.x0) + i % width,
                            usize::from(window.y0) + i / width,
                        );
                    }
                }
            }
        }
    }
}
