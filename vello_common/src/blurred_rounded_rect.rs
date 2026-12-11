// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Blurred, rounded rectangles.
use crate::color::{AlphaColor, Srgb};
use crate::kurbo::Rect;

/// A blurred, rounded rectangle to draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlurredRoundedRect {
    /// The rectangle before rounding and blurring.
    pub rect: Rect,
    /// The radius of the rounded corners.
    pub radius: f32,
    /// The standard deviation of the blur. Negative and NaN values are treated as zero.
    pub std_dev: f32,
    /// The color to paint with.
    pub color: AlphaColor<Srgb>,
}

/// The area a blurred rounded rectangle is painted in: `rect` inflated by `3 * std_dev`, beyond
/// which less than half a level of an 8-bit target remains.
///
/// Negative and NaN values of `std_dev` are treated as zero.
pub fn painted_rect(rect: Rect, std_dev: f32) -> Rect {
    let extent = 3.0 * f64::from(std_dev.max(0.0));
    rect.abs().inflate(extent, extent)
}
