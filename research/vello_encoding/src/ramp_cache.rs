// Copyright 2022 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use std::collections::HashMap;
use std::hash::Hash;
use std::hash::Hasher;

use peniko::color::cache_key::{BitEq, BitHash, CacheKey};
use peniko::color::{ColorSpaceTag, HueDirection, Interpolator, Srgb, UnpremultipliedInterpolator};
use peniko::{ColorStop, ColorStops, InterpolationAlphaSpace};

const N_SAMPLES: usize = 512;
const RETAINED_COUNT: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RampInterpolation {
    pub(crate) color_space: ColorSpaceTag,
    pub(crate) alpha_space: InterpolationAlphaSpace,
    pub(crate) hue_direction: HueDirection,
}

impl RampInterpolation {
    pub(crate) fn srgb(alpha_space: InterpolationAlphaSpace) -> Self {
        Self {
            color_space: ColorSpaceTag::Srgb,
            alpha_space,
            hue_direction: HueDirection::default(),
        }
    }
}

/// Data and dimensions for a set of resolved gradient ramps.
#[derive(Copy, Clone, Debug, Default)]
pub struct Ramps<'a> {
    pub data: &'a [u32],
    pub width: u32,
    pub height: u32,
}

/// Cache key for gradient color ramps based on color-affecting properties.
#[derive(Debug, Clone)]
struct GradientCacheKey {
    /// The color stops (offsets + colors).
    pub stops: ColorStops,
    interpolation: RampInterpolation,
}

impl BitHash for GradientCacheKey {
    fn bit_hash<H: Hasher>(&self, state: &mut H) {
        self.stops.bit_hash(state);
        self.interpolation.color_space.hash(state);
        self.interpolation.alpha_space.hash(state);
        core::mem::discriminant(&self.interpolation.hue_direction).hash(state);
    }
}

impl BitEq for GradientCacheKey {
    fn bit_eq(&self, other: &Self) -> bool {
        self.stops.bit_eq(&other.stops) && self.interpolation == other.interpolation
    }
}

#[derive(Default)]
pub(crate) struct RampCache {
    epoch: u64,
    map: HashMap<CacheKey<GradientCacheKey>, (u32, u64)>,
    data: Vec<u32>,
}

impl RampCache {
    pub(crate) fn maintain(&mut self) {
        self.epoch += 1;
        if self.map.len() > RETAINED_COUNT {
            self.map
                .retain(|_key, value| value.0 < RETAINED_COUNT as u32);
            self.data.truncate(RETAINED_COUNT * N_SAMPLES);
        }
    }

    pub(crate) fn add(&mut self, interpolation: RampInterpolation, stops: &[ColorStop]) -> u32 {
        let key = CacheKey(GradientCacheKey {
            stops: stops.into(),
            interpolation,
        });
        if let Some(entry) = self.map.get_mut(&key) {
            entry.1 = self.epoch;
            return entry.0;
        }

        let reuse = if self.map.len() < RETAINED_COUNT {
            None
        } else {
            self.map
                .iter()
                .find(|(_, (_, epoch))| *epoch + 2 < self.epoch)
                .map(|(old_key, (id, _))| (old_key.clone(), *id))
        };
        let id = if let Some((old_key, id)) = reuse {
            self.map.remove(&old_key);
            id
        } else {
            let start = self.data.len();
            self.data.resize(start + N_SAMPLES, 0);
            (start / N_SAMPLES) as u32
        };
        let start = id as usize * N_SAMPLES;
        let ramp = &mut self.data[start..start + N_SAMPLES];
        if interpolation.color_space == ColorSpaceTag::Srgb {
            for (dst, src) in ramp
                .iter_mut()
                .zip(make_srgb_ramp(stops, interpolation.alpha_space))
            {
                *dst = src;
            }
        } else {
            for (dst, src) in ramp.iter_mut().zip(make_color_ramp(stops, interpolation)) {
                *dst = src;
            }
        }
        self.map.insert(key, (id, self.epoch));
        id
    }

    pub(crate) fn ramps(&self) -> Ramps<'_> {
        Ramps {
            data: &self.data,
            width: N_SAMPLES as u32,
            height: (self.data.len() / N_SAMPLES) as u32,
        }
    }
}

fn make_srgb_ramp(
    stops: &[ColorStop],
    interpolation_alpha_space: InterpolationAlphaSpace,
) -> impl Iterator<Item = u32> + '_ {
    let mut last_u = 0.0;
    let mut last_c = stops[0].color.to_alpha_color::<Srgb>();
    let mut this_u = last_u;
    let mut this_c = last_c;
    let mut j = 0;
    (0..N_SAMPLES).map(move |i| {
        let u = (i as f32) / (N_SAMPLES - 1) as f32;
        while u > this_u {
            last_u = this_u;
            last_c = this_c;
            if let Some(s) = stops.get(j + 1) {
                this_u = s.offset;
                this_c = s.color.to_alpha_color::<Srgb>();
                j += 1;
            } else {
                break;
            }
        }
        let du = this_u - last_u;
        let c = if du < 1e-9 {
            this_c
        } else {
            let t = (u - last_u) / du;
            match interpolation_alpha_space {
                InterpolationAlphaSpace::Premultiplied => {
                    last_c.lerp(this_c, t, HueDirection::default())
                }
                InterpolationAlphaSpace::Unpremultiplied => last_c + (this_c - last_c) * t,
            }
        };
        c.premultiply().to_rgba8().to_u32()
    })
}

fn make_color_ramp(
    stops: &[ColorStop],
    interpolation: RampInterpolation,
) -> impl Iterator<Item = u32> + '_ {
    enum Segment {
        Premultiplied(Interpolator),
        Unpremultiplied(UnpremultipliedInterpolator),
    }

    let make_segment =
        move |index: usize| {
            let start = stops[index].color;
            let end = stops[index + 1].color;
            match interpolation.alpha_space {
                InterpolationAlphaSpace::Premultiplied => Segment::Premultiplied(
                    start.interpolate(end, interpolation.color_space, interpolation.hue_direction),
                ),
                InterpolationAlphaSpace::Unpremultiplied => {
                    Segment::Unpremultiplied(start.interpolate_unpremultiplied(
                        end,
                        interpolation.color_space,
                        interpolation.hue_direction,
                    ))
                }
            }
        };
    let mut index = 0;
    let mut segment = make_segment(index);
    (0..N_SAMPLES).map(move |i| {
        let u = i as f32 / (N_SAMPLES - 1) as f32;
        while index + 2 < stops.len() && u >= stops[index + 1].offset {
            index += 1;
            segment = make_segment(index);
        }
        let start = stops[index].offset;
        let end = stops[index + 1].offset;
        let t = if end > start {
            ((u - start) / (end - start)).clamp(0.0, 1.0)
        } else if u < start {
            0.0
        } else {
            1.0
        };
        let color = match &segment {
            Segment::Premultiplied(interpolator) => interpolator.eval(t),
            Segment::Unpremultiplied(interpolator) => interpolator.eval(t),
        };
        color
            .to_alpha_color::<Srgb>()
            .premultiply()
            .to_rgba8()
            .to_u32()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use peniko::color::{PremulRgba8, palette::css};

    #[test]
    fn hue_direction_selects_distinct_ramps() {
        let stops = [
            ColorStop {
                offset: 0.0,
                color: css::RED.into(),
            },
            ColorStop {
                offset: 1.0,
                color: css::BLUE.into(),
            },
        ];
        let mut cache = RampCache::default();
        let mut interpolation = RampInterpolation {
            color_space: ColorSpaceTag::Hsl,
            alpha_space: InterpolationAlphaSpace::Premultiplied,
            hue_direction: HueDirection::Shorter,
        };
        let shorter = cache.add(interpolation, &stops);
        interpolation.hue_direction = HueDirection::Longer;
        let longer = cache.add(interpolation, &stops);
        let data = cache.ramps().data;
        let midpoint = |id| PremulRgba8::from_u32(data[id as usize * N_SAMPLES + N_SAMPLES / 2]);

        // The short arc crosses magenta. The long arc crosses green.
        let shorter = midpoint(shorter);
        assert!(shorter.r >= 254 && shorter.g == 0 && shorter.b >= 254);
        let longer = midpoint(longer);
        assert!(longer.r <= 2 && longer.g == 255 && longer.b <= 2);
    }

    #[test]
    fn linear_light_gradient_respects_alpha_space() {
        let stops = [
            ColorStop {
                offset: 0.0,
                color: css::RED.with_alpha(0.0).into(),
            },
            ColorStop {
                offset: 1.0,
                color: css::BLUE.into(),
            },
        ];
        let midpoint = |alpha_space| {
            let interpolation = RampInterpolation {
                color_space: ColorSpaceTag::LinearSrgb,
                alpha_space,
                hue_direction: HueDirection::default(),
            };
            PremulRgba8::from_u32(
                make_color_ramp(&stops, interpolation)
                    .nth(N_SAMPLES / 2)
                    .unwrap(),
            )
        };

        let premultiplied = midpoint(InterpolationAlphaSpace::Premultiplied);
        assert_eq!(
            premultiplied,
            PremulRgba8 {
                r: 0,
                g: 0,
                b: 128,
                a: 128
            }
        );
        let unpremultiplied = midpoint(InterpolationAlphaSpace::Unpremultiplied);
        assert_eq!(
            unpremultiplied,
            PremulRgba8 {
                r: 94,
                g: 0,
                b: 94,
                a: 128
            }
        );
    }
}
