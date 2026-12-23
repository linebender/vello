// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use crate::peniko::ImageQuality;
use vello_common::encode::EncodedImage;
use vello_common::fearless_simd::{f32x4, prelude::*, u8x32};
use vello_common::math::FloatExt;
use vello_common::util::{narrow, normalized_mul_u8_round};

pub(crate) mod scalar {
    /// Perform an approximate division by 255.
    ///
    /// There are three reasons for having this method.
    /// 1) Divisions are slower than shifting + adding, and the compiler does not seem to replace
    ///    divisions by 255 with an equivalent (this was verified by benchmarking; doing / 255 was
    ///    significantly slower).
    /// 2) Integer divisions are usually not available in SIMD, so this provides a good baseline
    ///    implementation.
    /// 3) There are two options for performing the division: One is to perform the division
    ///    in a way that completely preserves the rounding semantics of a integer division by
    ///    255. This could be achieved using [`div_255_exact`].
    ///    The second approach (used here) has slightly different rounding behavior to a
    ///    normal division by 255, but is much faster (see <https://github.com/linebender/vello/issues/904>)
    ///    and therefore preferable for the high-performance pipeline.
    ///
    /// Four properties worth mentioning:
    /// - This actually calculates the ceiling of `val / 256`.
    /// - Within the allowed range for `val`, rounding errors do not appear for values divisible by 255, i.e. any call `div_255(val * 255)` will always yield `val`.
    /// - If there is a discrepancy, this division will always yield a value 1 higher than the original.
    /// - This holds for values of `val` up to and including `65279`. You should not call this function with higher values.
    #[allow(dead_code, reason = "documents the scalar version of `div_255`")]
    #[inline(always)]
    pub(crate) const fn div_255(val: u16) -> u16 {
        debug_assert!(
            val < 65280,
            "the properties of `div_255` do not hold for values of `65280` or greater"
        );
        (val + 255) >> 8
    }

    /// Divide by 255 rounded to the nearest integer (`round(val / 255)`), for values up to `65152`.
    #[inline(always)]
    pub(crate) const fn div_255_round(val: u16) -> u16 {
        debug_assert!(
            val <= 65152,
            "`div_255_round` overflows for values greater than `65152`"
        );
        let v = val + 128;
        (v + (v >> 8)) >> 8
    }

    /// Perform an exact division by 255.
    ///
    /// This yields the same result as `val / 255`, but is slower than [`div_255`].
    /// This holds for values of `val` up to and including `65279`. You should not call this
    /// function with higher values.
    #[allow(dead_code, reason = "documents the scalar version of `div_255_exact`")]
    #[inline(always)]
    pub(crate) const fn div_255_exact(val: u16) -> u16 {
        debug_assert!(
            val < 65280,
            "`div_255_exact` overflows for values of `65280` or greater"
        );
        (val + (val >> 8) + 1) >> 8
    }

    #[cfg(test)]
    mod tests {
        use crate::util::scalar::{div_255, div_255_exact, div_255_round};

        #[test]
        fn div_255_properties() {
            for i in 0_u16..256 * 255 {
                let expected = i / 255;
                let actual = div_255(i);

                assert!(
                    expected <= actual,
                    "In case of a discrepancy, the division should yield a value higher than the original."
                );

                let diff = expected.abs_diff(actual);
                assert!(diff <= 1, "Rounding error shouldn't be higher than 1.");

                if i % 255 == 0 {
                    assert_eq!(diff, 0, "Division should be accurate for multiples of 255.");
                }
            }
        }

        #[test]
        fn div_255_exact_matches_integer_division() {
            for i in 0_u16..256 * 255 {
                assert_eq!(div_255_exact(i), i / 255);
            }
        }

        #[test]
        fn div_255_round_matches_nearest_integer() {
            for i in 0_u16..=65152 {
                assert_eq!(u32::from(div_255_round(i)), (u32::from(i) * 2 + 255) / 510);
            }
        }

        #[test]
        fn masked_src_over_preserves_opaque_dest() {
            // For opaque bg (255), rounding src_a * mask keeps the combined
            // numerator within [64898, 65152], which always rounds to 255.
            for src_a in 0_u16..=255 {
                for mask in 0_u16..=255 {
                    let eff = div_255_round(src_a * mask);
                    let inv = 255 - eff;
                    let sum = 255 * inv + src_a * mask;
                    assert!(sum <= 65152, "overflow for src_a={src_a}, mask={mask}");
                    assert_eq!(div_255_round(sum), 255);
                }
            }
        }
    }
}

pub(crate) trait NormalizedMulExt {
    fn normalized_mul(self, other: Self) -> Self;
}

impl<S: Simd> NormalizedMulExt for u8x32<S> {
    #[inline(always)]
    fn normalized_mul(self, other: Self) -> Self {
        narrow(normalized_mul_u8_round(self, other))
    }
}

pub(crate) trait EncodedImageExt {
    fn has_skew(&self) -> bool;
    fn nearest_neighbor(&self) -> bool;
}

impl EncodedImageExt for EncodedImage {
    fn has_skew(&self) -> bool {
        !(self.x_advance.y as f32).is_nearly_zero() || !(self.y_advance.x as f32).is_nearly_zero()
    }

    fn nearest_neighbor(&self) -> bool {
        self.sampler.quality == ImageQuality::Low
    }
}

pub(crate) trait Premultiply {
    fn premultiply(self, alphas: Self) -> Self;
    fn unpremultiply(self, alphas: Self) -> Self;
}

impl<S: Simd> Premultiply for f32x4<S> {
    #[inline(always)]
    fn premultiply(self, alphas: Self) -> Self {
        self * alphas
    }

    #[inline(always)]
    fn unpremultiply(self, alphas: Self) -> Self {
        let zero = Self::splat(alphas.simd, 0.0);
        let divided = self / alphas;

        self.simd
            .select_f32x4(self.simd.simd_eq_f32x4(alphas, zero), zero, divided)
    }
}
