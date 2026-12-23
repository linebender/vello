// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! High-precision (f32) rendering kernel implementation.
//!
//! This module implements the fine rasterization stage using 32-bit floating-point
//! values for color components. This provides maximum precision and color accuracy,
//! at the cost of higher memory bandwidth and potentially slower performance compared
//! to the low-precision u8 kernel.
//!
//! The f32 kernel is particularly useful for:
//! - Scenes requiring high precision (e.g., gradients with subtle color transitions)
//! - Debugging and reference implementations
//! - Platforms where SIMD f32 operations are well-optimized

use crate::filter::context::ScratchBuffer;
use crate::filter::filter_highp;
use crate::fine::FineKernel;
use crate::fine::{COLOR_COMPONENTS, Painter, Splat4thExt, StripMask, TILE_HEIGHT_COMPONENTS};
use crate::peniko::BlendMode;
use crate::region::Region;
use fearless_simd_macros::simd;
use vello_common::fearless_simd::*;
use vello_common::filter_effects::Filter;
use vello_common::kurbo::Affine;
use vello_common::mask::OwnedMask;
use vello_common::paint::{PremulColor, Tint, TintMode};
use vello_common::pixmap::Pixmap;
use vello_common::tile::Tile;

pub(crate) mod blend;
pub(crate) mod compose;

/// The kernel for doing rendering using f32.
#[derive(Clone, Copy, Debug)]
pub struct F32Kernel;

/// Converts 16 `f32` values via `(value * 255.0 + 0.5) as u8`.
///
/// Multiply and add are kept separate (rather than FMA) so rounding matches
/// the scalar expression bit-for-bit on every `f32`.
#[inline(always)]
fn packed_bytes<S: Simd>(simd: S, values: &[f32], scale: f32x16<S>, half: f32x16<S>) -> u8x16<S> {
    saturated_bytes(simd, f32x16::from_slice(simd, values) * scale + half)
}

/// Saturating `value as u8` for each lane, matching Rust's `as u8` cast for
/// every `f32` (including NaN, negatives, subnormals, and values above 255).
#[inline(always)]
fn saturated_bytes<S: Simd>(simd: S, value: f32x16<S>) -> u8x16<S> {
    let whole = value.to_int_precise::<i32x16<S>>();
    let held = simd.min_i32x16(
        simd.max_i32x16(whole, i32x16::splat(simd, 0)),
        i32x16::splat(simd, 255),
    );
    let (low, high) = simd.split_u8x64(held.to_bytes());
    let (p1, p2) = simd.split_u8x32(low);
    let (p3, p4) = simd.split_u8x32(high);
    #[cfg(target_endian = "little")]
    let bytes = {
        let first = simd.unzip_low_u8x16(p1, p2);
        let second = simd.unzip_low_u8x16(p3, p4);
        simd.unzip_low_u8x16(first, second)
    };
    #[cfg(target_endian = "big")]
    let bytes = {
        let first = simd.unzip_high_u8x16(p1, p2);
        let second = simd.unzip_high_u8x16(p3, p4);
        simd.unzip_high_u8x16(first, second)
    };
    bytes
}

#[inline(always)]
fn pack_scalar(scratch: &[f32], width: usize, region: &mut Region<'_>) {
    for y in region.tile_rows() {
        let row = &mut region.row_mut(y)[..width * COLOR_COMPONENTS];
        for (dx, [r, g, b, a]) in row
            .as_chunks_mut::<COLOR_COMPONENTS>()
            .0
            .iter_mut()
            .enumerate()
        {
            let idx = COLOR_COMPONENTS * (Tile::HEIGHT as usize * dx + usize::from(y));
            let src = &scratch[idx..idx + COLOR_COMPONENTS];
            *r = (src[0] * 255.0 + 0.5) as u8;
            *g = (src[1] * 255.0 + 0.5) as u8;
            *b = (src[2] * 255.0 + 0.5) as u8;
            *a = (src[3] * 255.0 + 0.5) as u8;
        }
    }
}

impl<S: Simd> FineKernel<S> for F32Kernel {
    type Numeric = f32;
    type Composite = f32x16<S>;
    type NumericVec = f32x16<S>;

    /// Extracts RGBA color components from a premultiplied color as f32 values [0.0, 1.0].
    #[inline(always)]
    fn extract_color(color: PremulColor) -> [Self::Numeric; 4] {
        color.as_premul_f32().components
    }

    /// Applies a filter effect to a rendered layer.
    ///
    /// Delegates to the f32-specific filter implementation.
    #[expect(
        private_interfaces,
        reason = "`FineKernel` is public but this specific method is not needed."
    )]
    fn filter_layer(
        pixmap: &mut Pixmap,
        filter: &Filter,
        filter_scratch: &mut ScratchBuffer,
        transform: Affine,
    ) {
        filter_highp(filter, pixmap, filter_scratch, transform);
    }

    /// Fills a buffer with a solid color using SIMD operations.
    ///
    /// Efficiently broadcasts a single RGBA color across all pixels in the destination.
    #[inline(never)]
    #[simd]
    fn copy_solid(simd: S, dest: &mut [Self::Numeric], src: [Self::Numeric; 4]) {
        let color = f32x16::block_splat(src.simd_into(simd));

        for el in dest.as_chunks_mut::<16>().0 {
            color.store_slice(el);
        }
    }

    /// Applies per-pixel mask values to a buffer by multiplying each component.
    ///
    /// Used for anti-aliasing and clipping effects. Each pixel is multiplied by
    /// its corresponding mask value (already normalized to [0.0, 1.0]).
    #[simd]
    fn apply_mask(
        simd: S,
        dest: &mut [Self::Numeric],
        mut src: impl Iterator<Item = Self::NumericVec>,
    ) {
        for el in dest.as_chunks_mut::<16>().0 {
            let loaded = f32x16::from_slice(simd, el);
            let mulled = loaded * src.next().unwrap();
            mulled.store_slice(el);
        }
    }

    /// Applies a painter's output to the destination buffer.
    ///
    /// Delegates to the painter's f32-specific implementation.
    #[inline(always)]
    fn apply_painter<'a>(_: S, dest: &mut [Self::Numeric], painter: impl Painter + 'a) {
        painter.paint_f32(dest);
    }

    #[simd]
    fn apply_tint(simd: S, dest: &mut [Self::Numeric], tint: &Tint) {
        let premul = tint.color.premultiply();
        let [r, g, b, a] = premul.components;

        let tint_v = f32x16::block_splat(f32x4::from_slice(simd, &[r, g, b, a]));

        match tint.mode {
            TintMode::AlphaMask => {
                for chunk in dest.as_chunks_mut::<16>().0 {
                    let pixel = f32x16::from_slice(simd, chunk);
                    let alphas = pixel.splat_4th();
                    let tinted = tint_v * alphas;
                    tinted.store_slice(chunk);
                }
            }
            TintMode::Multiply => {
                for chunk in dest.as_chunks_mut::<16>().0 {
                    let pixel = f32x16::from_slice(simd, chunk);
                    let tinted = pixel * tint_v;
                    tinted.store_slice(chunk);
                }
            }
        }
    }

    /// Composites a solid color onto a buffer using alpha blending.
    ///
    /// Dispatches to either the masked or unmasked implementation based on the
    /// presence of per-pixel alpha masks.
    #[inline(always)]
    fn alpha_composite_solid(
        simd: S,
        dest: &mut [Self::Numeric],
        src: [Self::Numeric; 4],
        alphas: Option<&[u8]>,
    ) {
        if let Some(alphas) = alphas {
            alpha_fill::alpha_composite_solid(
                simd,
                dest,
                src,
                bytemuck::cast_slice::<u8, [u8; 4]>(alphas).iter().copied(),
            );
        } else {
            fill::alpha_composite_solid(simd, dest, src);
        }
    }

    /// Composites a source buffer onto a destination buffer using alpha blending.
    ///
    /// Dispatches to either the masked or unmasked implementation based on the
    /// presence of per-pixel alpha masks. Each source pixel's alpha determines
    /// the blending amount.
    fn alpha_composite_buffer(
        simd: S,
        dest: &mut [Self::Numeric],
        src: &[Self::Numeric],
        alphas: Option<&[u8]>,
    ) {
        if let Some(alphas) = alphas {
            alpha_fill::alpha_composite_arbitrary(
                simd,
                dest,
                src.as_chunks::<16>()
                    .0
                    .iter()
                    .map(|el| f32x16::from_slice(simd, el)),
                bytemuck::cast_slice::<u8, [u8; 4]>(alphas).iter().copied(),
            );
        } else {
            fill::alpha_composite_arbitrary(
                simd,
                dest,
                src.as_chunks::<16>()
                    .0
                    .iter()
                    .map(|el| f32x16::from_slice(simd, el)),
            );
        }
    }

    /// Applies a blend mode to composite source pixels onto destination.
    ///
    /// Dispatches to either the masked or unmasked blend implementation.
    /// Handles both color mixing (multiply, screen, etc.) and compositing.
    fn blend(
        simd: S,
        dest: &mut [Self::Numeric],
        mut start_x: u16,
        start_y: u16,
        src: impl Iterator<Item = Self::Composite>,
        blend_mode: BlendMode,
        alphas: Option<&[u8]>,
        mask: Option<&OwnedMask>,
    ) {
        let alpha_iter = alphas.map(|a| bytemuck::cast_slice::<u8, [u8; 4]>(a).iter().copied());

        let mask_iter = mask.map(|m| {
            let mask = StripMask::new(m, start_y);

            core::iter::from_fn(move || {
                let samples = mask.column(start_x);

                start_x += 1;

                Some(samples)
            })
        });

        match (alpha_iter, mask_iter) {
            (Some(alpha_iter), Some(mut mask_iter)) => {
                let iter = alpha_iter.map(|a1| {
                    let a2 = mask_iter.next().unwrap();
                    [
                        ((a1[0] as u16 * a2[0] as u16) / 255) as u8,
                        ((a1[1] as u16 * a2[1] as u16) / 255) as u8,
                        ((a1[2] as u16 * a2[2] as u16) / 255) as u8,
                        ((a1[3] as u16 * a2[3] as u16) / 255) as u8,
                    ]
                });
                alpha_fill::blend(simd, dest, src, iter, blend_mode);
            }
            (None, Some(mask_iter)) => alpha_fill::blend(simd, dest, src, mask_iter, blend_mode),
            (Some(alpha_iter), None) => alpha_fill::blend(simd, dest, src, alpha_iter, blend_mode),
            (None, None) => {
                fill::blend(simd, dest, src, blend_mode);
            }
        }
    }

    fn pack(simd: S, scratch: &[Self::Numeric], width: usize, region: &mut Region<'_>) {
        // Without hardware SIMD vectors, writing directly into region rows avoids
        // the intermediate buffer and is faster than running the chunked path.
        if simd.level().is_fallback() {
            pack_scalar(scratch, width, region);
            return;
        }
        const CHUNK: usize = 64;
        simd.vectorize(
            #[inline(always)]
            || {
                let scale = f32x16::splat(simd, 255.0);
                let half = f32x16::splat(simd, 0.5);
                let mut bytes = [0_u8; CHUNK * TILE_HEIGHT_COMPONENTS];
                let mut x = 0;
                while x < width {
                    let wide = CHUNK.min(width - x);
                    let len = wide * TILE_HEIGHT_COMPONENTS;
                    let from = &scratch[x * TILE_HEIGHT_COMPONENTS..][..len];
                    for (out, column) in bytes[..len]
                        .as_chunks_mut::<TILE_HEIGHT_COMPONENTS>()
                        .0
                        .iter_mut()
                        .zip(from.as_chunks::<TILE_HEIGHT_COMPONENTS>().0)
                    {
                        packed_bytes(simd, column, scale, half).store_slice(out);
                    }
                    crate::fine::lowp::pack_at(simd, &bytes[..len], x, wide, region);
                    x += wide;
                }
            },
        );
    }

    fn unpack(_simd: S, region: &mut Region<'_>, width: usize, scratch: &mut [Self::Numeric]) {
        for y in region.tile_rows() {
            let row = &region.row_mut(y)[..width * COLOR_COMPONENTS];
            // TODO: SIMDify + multiply by 1.0/255.0 instead.
            for (dx, &[r, g, b, a]) in row.as_chunks::<COLOR_COMPONENTS>().0.iter().enumerate() {
                let idx = COLOR_COMPONENTS * (Tile::HEIGHT as usize * dx + usize::from(y));
                scratch[idx] = r as f32 / 255.0;
                scratch[idx + 1] = g as f32 / 255.0;
                scratch[idx + 2] = b as f32 / 255.0;
                scratch[idx + 3] = a as f32 / 255.0;
            }
        }
    }
}

mod fill {
    //! Alpha compositing and blending operations without per-pixel alpha masks.
    //!
    //! This module handles the case where we're compositing full opacity pixels,
    //! using only the source alpha channel for compositing.

    use crate::fine::Splat4thExt;
    use crate::fine::highp::blend;
    use crate::fine::highp::compose::ComposeExt;
    use crate::peniko::BlendMode;
    use fearless_simd_macros::simd;

    use vello_common::fearless_simd::*;

    // IMPORTANT: The inlining attributes (#[inline(always)], #[inline(never)]) in this
    // module have been carefully tuned through benchmarking. Changing them can cause
    // significant performance regressions.

    /// Composites a solid color onto a buffer using alpha blending.
    ///
    /// Uses the "over" operator: `result = src + bg * (1 - src_alpha)`
    #[simd]
    #[inline(always)]
    pub(super) fn alpha_composite_solid<S: Simd>(s: S, dest: &mut [f32], src: [f32; 4]) {
        let one_minus_alpha = 1.0 - f32x16::block_splat(f32x4::splat(s, src[3]));
        let src_c = f32x16::block_splat(f32x4::simd_from(s, src));

        for next_dest in dest.as_chunks_mut::<16>().0 {
            alpha_composite_inner(s, next_dest, src_c, one_minus_alpha);
        }
    }

    /// Composites a buffer of colors onto another buffer using alpha blending.
    ///
    /// Each source pixel is composited individually based on its alpha channel.
    #[simd]
    #[inline(always)]
    pub(super) fn alpha_composite_arbitrary<S: Simd, T: Iterator<Item = f32x16<S>>>(
        simd: S,
        dest: &mut [f32],
        src: T,
    ) {
        for (next_dest, next_src) in dest.as_chunks_mut::<16>().0.iter_mut().zip(src) {
            let one_minus_alpha = 1.0 - next_src.splat_4th();
            alpha_composite_inner(simd, next_dest, next_src, one_minus_alpha);
        }
    }

    /// Applies blend mode compositing to a buffer without per-pixel masks.
    #[simd]
    pub(super) fn blend<S: Simd, T: Iterator<Item = f32x16<S>>>(
        simd: S,
        dest: &mut [f32],
        src: T,
        blend_mode: BlendMode,
    ) {
        for (next_dest, next_src) in dest.as_chunks_mut::<16>().0.iter_mut().zip(src) {
            let bg_v = f32x16::from_slice(simd, next_dest);
            let src_c = blend::mix(next_src, bg_v, blend_mode);
            let res = blend_mode.compose(simd, src_c, bg_v, None);
            res.store_slice(next_dest);
        }
    }

    /// Performs the core alpha compositing calculation.
    ///
    /// Formula: `result = src + bg * (1 - src_alpha)`
    /// This implements the Porter-Duff "source over" operator using FMA for efficiency.
    #[inline(always)]
    fn alpha_composite_inner<S: Simd>(
        s: S,
        dest: &mut [f32; 16],
        src: f32x16<S>,
        one_minus_alpha: f32x16<S>,
    ) {
        let mut bg_c = f32x16::from_slice(s, dest);
        bg_c = one_minus_alpha.mul_add(bg_c, src);
        bg_c.store_slice(dest);
    }
}

mod alpha_fill {
    //! Alpha compositing and blending operations with per-pixel alpha masks.
    //!
    //! This module handles compositing when each pixel has an additional mask value
    //! (e.g., from anti-aliasing or clip masks) that modulates the source alpha.

    use crate::fine::Splat4thExt;
    use crate::fine::highp::compose::ComposeExt;
    use crate::fine::highp::{blend, extract_masks};
    use crate::peniko::BlendMode;
    use fearless_simd_macros::simd;
    use vello_common::fearless_simd::*;

    /// Composites a solid color with per-pixel alpha masks.
    ///
    /// Combines source alpha with mask values: `effective_alpha = src_alpha * mask`
    #[simd]
    #[inline(always)]
    pub(super) fn alpha_composite_solid<S: Simd>(
        s: S,
        dest: &mut [f32],
        src: [f32; 4],
        alphas: impl Iterator<Item = [u8; 4]>,
    ) {
        let src_a = f32x16::splat(s, src[3]);
        let src_c = f32x16::block_splat(src.simd_into(s));
        let one = f32x16::splat(s, 1.0);

        for (next_dest, next_mask) in dest.as_chunks_mut::<16>().0.iter_mut().zip(alphas) {
            alpha_composite_inner(s, next_dest, &next_mask, src_c, src_a, one);
        }
    }

    /// Composites a buffer of colors with per-pixel alpha masks.
    ///
    /// Each pixel's source alpha is modulated by its corresponding mask value.
    #[simd]
    pub(super) fn alpha_composite_arbitrary<S: Simd, T: Iterator<Item = f32x16<S>>>(
        simd: S,
        dest: &mut [f32],
        src: T,
        alphas: impl Iterator<Item = [u8; 4]>,
    ) {
        let one = f32x16::splat(simd, 1.0);

        for ((next_dest, next_mask), next_src) in
            dest.as_chunks_mut::<16>().0.iter_mut().zip(alphas).zip(src)
        {
            let src_a = next_src.splat_4th();
            alpha_composite_inner(simd, next_dest, &next_mask, next_src, src_a, one);
        }
    }

    /// Applies blend mode compositing with per-pixel alpha masks.
    #[simd]
    pub(super) fn blend<S: Simd, T: Iterator<Item = f32x16<S>>>(
        simd: S,
        dest: &mut [f32],
        src: T,
        alphas: impl Iterator<Item = [u8; 4]>,
        blend_mode: BlendMode,
    ) {
        for ((next_dest, next_mask), next_src) in
            dest.as_chunks_mut::<16>().0.iter_mut().zip(alphas).zip(src)
        {
            let masks = extract_masks(simd, &next_mask);
            let bg = f32x16::from_slice(simd, next_dest);
            let src_c = blend::mix(next_src, bg, blend_mode);
            let res = blend_mode.compose(simd, src_c, bg, Some(masks));
            res.store_slice(next_dest);
        }
    }

    /// Performs alpha compositing with mask modulation.
    ///
    /// Formula: `result = src * mask + bg * (1 - src_alpha * mask)`
    /// The mask value modulates both the source contribution and the inverse alpha.
    /// Uses FMA instructions for optimal performance.
    #[inline(always)]
    fn alpha_composite_inner<S: Simd>(
        s: S,
        dest: &mut [f32; 16],
        masks: &[u8; 4],
        src_c: f32x16<S>,
        src_a: f32x16<S>,
        one: f32x16<S>,
    ) {
        let bg_c = f32x16::from_slice(s, dest);
        let mask_a = extract_masks(s, masks);
        // 1 - src_a * mask_a
        let inv_src_a_mask_a = src_a.mul_add(-mask_a, one);

        let res = bg_c.mul_add(inv_src_a_mask_a, src_c * mask_a);
        res.store_slice(dest);
    }
}

/// Expands 4 mask bytes into a 16-element f32 SIMD vector with normalized values.
///
/// Converts u8 mask values to f32 in range [0.0, 1.0], then duplicates each mask
/// value across 4 consecutive elements (one per color component).
///
/// Input: [m0, m1, m2, m3] (as u8, 0-255)
/// Output: [m0/255, m0/255, m0/255, m0/255, m1/255, ..., m3/255] (as f32, 16 elements)
#[inline(always)]
fn extract_masks<S: Simd>(simd: S, masks: &[u8; 4]) -> f32x16<S> {
    let mut base_mask = [
        masks[0] as f32,
        masks[1] as f32,
        masks[2] as f32,
        masks[3] as f32,
    ]
    .simd_into(simd);

    base_mask *= f32x4::splat(simd, 1.0 / 255.0);

    let res = f32x16::block_splat(base_mask);
    let zip_low = res.zip_low(res);

    zip_low.zip_low(zip_low)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;
    use vello_common::fearless_simd::{Level, dispatch};
    use vello_common::geometry::RectU16;

    fn edge_floats() -> Vec<f32> {
        let mut out = vec![
            0.0,
            -0.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::NAN,
            f32::from_bits(0x7FC0_0001),
            f32::from_bits(0xFFC0_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
            -1.0,
            -0.5 / 255.0,
            1.0,
            1.5,
            255.0,
            1e10,
            -1e10,
            f32::MAX,
            f32::MIN,
        ];
        // Both sides of every half-level rounding boundary.
        for k in 0..=255_u16 {
            let half = (f32::from(k) + 0.5) / 255.0;
            out.push(half.next_down());
            out.push(half);
            out.push(half.next_up());
        }
        out
    }

    fn test_levels() -> Vec<Level> {
        let mut levels = vec![Level::fallback()];
        if let Some(detected) = Level::try_detect()
            && !detected.is_fallback()
        {
            levels.push(detected);
        }
        levels
    }

    #[test]
    fn pack_matches_scalar_on_edges_and_tails() {
        let edges = edge_floats();
        let widths = [1_u16, 2, 3, 4, 5, 7, 8, 15, 16, 17, 63, 64, 65, 129];

        for level in test_levels() {
            for height in 1..=Tile::HEIGHT {
                for width in widths {
                    let scratch_len = usize::from(width) * TILE_HEIGHT_COMPONENTS;
                    let scratch: Vec<f32> = (0..scratch_len)
                        .map(|i| {
                            if i < edges.len() {
                                edges[i]
                            } else {
                                // Deterministic mix of in-range and out-of-range floats.
                                let state = (i as u32).wrapping_mul(2_654_435_761) ^ 0x9E37_79B9;
                                if state & 7 == 0 {
                                    f32::from_bits(state)
                                } else {
                                    (state & 0xFFFF) as f32 / 65535.0
                                }
                            }
                        })
                        .collect();

                    let mut expected_pm = Pixmap::new(width, height);
                    let mut actual_pm = Pixmap::new(width, height);
                    {
                        let mut pm = expected_pm.as_mut();
                        let mut region = Region::new(&mut pm, RectU16::new(0, 0, width, height));
                        pack_scalar(&scratch, usize::from(width), &mut region);
                    }
                    {
                        let mut pm = actual_pm.as_mut();
                        let mut region = Region::new(&mut pm, RectU16::new(0, 0, width, height));
                        dispatch!(level, simd => {
                            F32Kernel::pack(simd, &scratch, usize::from(width), &mut region);
                        });
                    }
                    assert_eq!(
                        actual_pm.data_as_u8_slice(),
                        expected_pm.data_as_u8_slice(),
                        "mismatch at level={level:?} width={width} height={height}"
                    );
                }
            }
        }
    }

    /// Exhaustive bit-exactness check over all 2^32 `f32` bit patterns.
    /// Run with `cargo test --release -p vello_cpu packed_bytes_matches_scalar_for_all_f32 -- --ignored`.
    #[test]
    #[ignore = "exhaustive 2^32 f32 check; run with --release -- --ignored"]
    fn packed_bytes_matches_scalar_for_all_f32() {
        const BLOCK: usize = 1 << 16;
        let mut values = vec![0.0_f32; BLOCK];
        let mut actual = vec![0_u8; BLOCK];
        let mut expected = vec![0_u8; BLOCK];

        for level in test_levels() {
            for chunk in 0_u32..(1_u32 << 16) {
                let base = chunk << 16;
                for (i, v) in values.iter_mut().enumerate() {
                    *v = f32::from_bits(base | i as u32);
                }
                dispatch!(level, simd => simd.vectorize(
                    #[inline(always)]
                    || {
                        let scale = f32x16::splat(simd, 255.0);
                        let half = f32x16::splat(simd, 0.5);
                        for (out, vals) in actual
                            .as_chunks_mut::<16>()
                            .0
                            .iter_mut()
                            .zip(values.as_chunks::<16>().0)
                        {
                            packed_bytes(simd, vals, scale, half).store_slice(out);
                        }
                    },
                ));
                for (out, &v) in expected.iter_mut().zip(&values) {
                    *out = (v * 255.0 + 0.5) as u8;
                }
                assert_eq!(
                    actual, expected,
                    "mismatch in block {chunk:#06x} at {level:?}"
                );
            }
        }
    }
}
