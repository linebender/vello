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
    /// The standard deviation of the blur. Negative values are treated as zero.
    pub std_dev: f32,
    /// The color to paint with.
    pub color: AlphaColor<Srgb>,
}
