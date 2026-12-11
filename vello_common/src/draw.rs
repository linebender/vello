// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Descriptions of draw operations, layers and clips.

use crate::blurred_rounded_rect::BlurredRoundedRect;
use crate::filter_effects::Filter;
use crate::kurbo::{Affine, BezPath, Rect, Stroke};
use crate::mask::Mask;
use crate::paint::PaintRef;
use crate::strip_generator::CoverageTransfer;
use peniko::{BlendMode, Fill};

/// The geometry of a draw operation or clip.
#[derive(Debug, Clone, Copy)]
pub enum DrawShape<'a> {
    /// A rectangle.
    Rect(Rect),
    /// A path.
    Path(&'a BezPath),
}

impl From<Rect> for DrawShape<'_> {
    fn from(rect: Rect) -> Self {
        Self::Rect(rect)
    }
}

impl From<&Rect> for DrawShape<'_> {
    fn from(rect: &Rect) -> Self {
        Self::Rect(*rect)
    }
}

impl<'a> From<&'a BezPath> for DrawShape<'a> {
    fn from(path: &'a BezPath) -> Self {
        Self::Path(path)
    }
}

/// A mask applied to a draw or layer.
#[derive(Debug, Clone, Copy)]
pub struct MaskRef<'a> {
    /// The mask to apply.
    pub mask: &'a Mask,
    /// The horizontal position of the top-left pixel of the mask.
    pub x: i32,
    /// The vertical position of the top-left pixel of the mask.
    pub y: i32,
}

impl<'a> MaskRef<'a> {
    /// Apply `mask`.
    pub fn new(mask: &'a Mask) -> Self {
        Self { mask, x: 0, y: 0 }
    }

    /// Place the top-left pixel of the mask at `(x, y)`.
    #[must_use]
    pub fn with_offset(mut self, x: i32, y: i32) -> Self {
        self.x = x;
        self.y = y;
        self
    }
}

impl<'a> From<&'a Mask> for MaskRef<'a> {
    fn from(mask: &'a Mask) -> Self {
        Self::new(mask)
    }
}

/// Fill a shape.
#[derive(Debug, Clone, Copy)]
pub struct FillDraw<'a> {
    /// The shape to fill.
    pub shape: DrawShape<'a>,
    /// The paint to fill the shape with.
    pub paint: PaintRef<'a>,
    /// The transform of the shape.
    pub transform: Affine,
    /// The fill rule.
    pub fill_rule: Fill,
    /// Disables anti-aliasing, painting only pixels whose coverage is at least this threshold.
    pub aliasing_threshold: Option<u8>,
    /// Maps the coverage of the shape before it is clipped.
    ///
    /// It has no effect with an aliasing threshold, which leaves every pixel either uncovered or
    /// fully covered. A rectangle with a transfer other than the identity is filled as a path.
    pub coverage_transfer: CoverageTransfer,
    /// A mask applied to the draw.
    ///
    /// Vello GPU doesn't support masks and panics if one is set.
    pub mask: Option<MaskRef<'a>>,
}

impl<'a> FillDraw<'a> {
    /// Fill `shape` with `paint`, using the identity transform, the non-zero fill rule and the
    /// identity coverage transfer.
    pub fn new(shape: impl Into<DrawShape<'a>>, paint: impl Into<PaintRef<'a>>) -> Self {
        Self {
            shape: shape.into(),
            paint: paint.into(),
            transform: Affine::IDENTITY,
            fill_rule: Fill::NonZero,
            aliasing_threshold: None,
            coverage_transfer: CoverageTransfer::IDENTITY,
            mask: None,
        }
    }

    /// Set the transform.
    #[must_use]
    pub fn with_transform(mut self, transform: Affine) -> Self {
        self.transform = transform;
        self
    }

    /// Set the fill rule.
    #[must_use]
    pub fn with_fill_rule(mut self, fill_rule: Fill) -> Self {
        self.fill_rule = fill_rule;
        self
    }

    /// Disable anti-aliasing, painting only pixels whose coverage is at least `threshold`.
    #[must_use]
    pub fn with_aliasing_threshold(mut self, threshold: u8) -> Self {
        self.aliasing_threshold = Some(threshold);
        self
    }

    /// Map the coverage of the shape through `transfer` before it is clipped.
    ///
    /// See [`coverage_transfer`](Self::coverage_transfer).
    #[must_use]
    pub fn with_coverage_transfer(mut self, transfer: CoverageTransfer) -> Self {
        self.coverage_transfer = transfer;
        self
    }

    /// Set the mask.
    #[must_use]
    pub fn with_mask(mut self, mask: impl Into<MaskRef<'a>>) -> Self {
        self.mask = Some(mask.into());
        self
    }
}

/// Stroke a shape.
#[derive(Debug, Clone, Copy)]
pub struct StrokeDraw<'a> {
    /// The shape to stroke.
    pub shape: DrawShape<'a>,
    /// The stroke style.
    pub stroke: &'a Stroke,
    /// The paint to stroke the shape with.
    pub paint: PaintRef<'a>,
    /// The transform of the shape.
    pub transform: Affine,
    /// Disables anti-aliasing, painting only pixels whose coverage is at least this threshold.
    pub aliasing_threshold: Option<u8>,
    /// A mask applied to the draw.
    ///
    /// Vello GPU doesn't support masks and panics if one is set.
    pub mask: Option<MaskRef<'a>>,
}

impl<'a> StrokeDraw<'a> {
    /// Stroke `shape` with `stroke` and `paint`, using the identity transform.
    pub fn new(
        shape: impl Into<DrawShape<'a>>,
        stroke: &'a Stroke,
        paint: impl Into<PaintRef<'a>>,
    ) -> Self {
        Self {
            shape: shape.into(),
            stroke,
            paint: paint.into(),
            transform: Affine::IDENTITY,
            aliasing_threshold: None,
            mask: None,
        }
    }

    /// Set the transform.
    #[must_use]
    pub fn with_transform(mut self, transform: Affine) -> Self {
        self.transform = transform;
        self
    }

    /// Disable anti-aliasing, painting only pixels whose coverage is at least `threshold`.
    #[must_use]
    pub fn with_aliasing_threshold(mut self, threshold: u8) -> Self {
        self.aliasing_threshold = Some(threshold);
        self
    }

    /// Set the mask.
    #[must_use]
    pub fn with_mask(mut self, mask: impl Into<MaskRef<'a>>) -> Self {
        self.mask = Some(mask.into());
        self
    }
}

/// Fill a blurred rounded rectangle.
///
/// Without a path, the area the blur reaches is filled. With a path, the path is filled with the
/// coverage (`alpha`) of the blurred rounded rectangle. Points which are more than approximately
/// 3 times `shape.std_dev` outside of the edges of `shape.rect` will not be perceptibly painted
/// to, but calculations will still be performed for them. So for performance reasons, the path
/// should not extend further than that.
///
/// When inverted, the inverse (`1 - alpha`) of that coverage is applied instead. The coverage
/// then falls off towards the inside of `shape.rect`, and is effectively full at all points of the
/// path which are more than approximately 3 times `shape.std_dev` outside of the edges of
/// `shape.rect`. This means that the extent of the painted area is determined only by the path,
/// which can extend as far beyond `shape.rect` as is needed. This can be used to implement inset
/// box shadows, by using the box as the path, the box shrunk by the spread of the shadow and
/// translated by its offset as `shape.rect`, and the corner radius of the box reduced by the
/// spread as `shape.radius`.
#[derive(Debug, Clone, Copy)]
pub struct BlurredRoundedRectDraw<'a> {
    /// The blurred rounded rectangle.
    pub shape: BlurredRoundedRect,
    /// The path to fill, or `None` to fill the area the blur reaches.
    pub path: Option<&'a BezPath>,
    /// The fill rule of the path.
    pub fill_rule: Fill,
    /// Whether to apply the inverse of the coverage of the blurred rounded rectangle.
    pub inverted: bool,
    /// The blend mode used to composite the draw.
    pub blend_mode: BlendMode,
    /// The transform of the blurred rounded rectangle and the path.
    pub transform: Affine,
    /// A mask applied to the draw.
    ///
    /// Vello GPU doesn't support masks and panics if one is set.
    pub mask: Option<MaskRef<'a>>,
}

impl<'a> BlurredRoundedRectDraw<'a> {
    /// Fill the area `shape` reaches, using the identity transform and the default blend mode.
    pub fn new(shape: BlurredRoundedRect) -> Self {
        Self {
            shape,
            path: None,
            fill_rule: Fill::NonZero,
            inverted: false,
            blend_mode: BlendMode::default(),
            transform: Affine::IDENTITY,
            mask: None,
        }
    }

    /// Fill `path` instead of the area the blur reaches.
    #[must_use]
    pub fn with_path(mut self, path: &'a BezPath) -> Self {
        self.path = Some(path);
        self
    }

    /// Set the fill rule of the path.
    #[must_use]
    pub fn with_fill_rule(mut self, fill_rule: Fill) -> Self {
        self.fill_rule = fill_rule;
        self
    }

    /// Set whether to apply the inverse of the coverage of the blurred rounded rectangle.
    #[must_use]
    pub fn with_inverted(mut self, inverted: bool) -> Self {
        self.inverted = inverted;
        self
    }

    /// Set the blend mode.
    #[must_use]
    pub fn with_blend_mode(mut self, blend_mode: BlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }

    /// Set the transform.
    #[must_use]
    pub fn with_transform(mut self, transform: Affine) -> Self {
        self.transform = transform;
        self
    }

    /// Set the mask.
    #[must_use]
    pub fn with_mask(mut self, mask: impl Into<MaskRef<'a>>) -> Self {
        self.mask = Some(mask.into());
        self
    }
}

/// A clip shape.
#[derive(Debug, Clone, Copy)]
pub struct Clip<'a> {
    /// The clip shape.
    pub shape: DrawShape<'a>,
    /// The fill rule of the clip shape.
    pub fill_rule: Fill,
    /// Disables anti-aliasing, keeping only pixels whose coverage is at least this threshold.
    pub aliasing_threshold: Option<u8>,
}

impl<'a> Clip<'a> {
    /// Create a clip that uses the non-zero fill rule.
    pub fn new(shape: impl Into<DrawShape<'a>>) -> Self {
        Self {
            shape: shape.into(),
            fill_rule: Fill::NonZero,
            aliasing_threshold: None,
        }
    }

    /// Set the fill rule.
    #[must_use]
    pub fn with_fill_rule(mut self, fill_rule: Fill) -> Self {
        self.fill_rule = fill_rule;
        self
    }

    /// Disable anti-aliasing, keeping only pixels whose coverage is at least `threshold`.
    #[must_use]
    pub fn with_aliasing_threshold(mut self, threshold: u8) -> Self {
        self.aliasing_threshold = Some(threshold);
        self
    }
}

impl<'a, T: Into<DrawShape<'a>>> From<T> for Clip<'a> {
    fn from(shape: T) -> Self {
        Self::new(shape)
    }
}

/// A layer.
#[derive(Debug, Clone)]
pub struct Layer<'a> {
    /// Clip the layer to this shape.
    pub clip: Option<Clip<'a>>,
    /// The blend mode used to composite the layer.
    pub blend_mode: BlendMode,
    /// The opacity of the layer, between 0 and 1.
    pub opacity: f32,
    /// A mask applied to the layer.
    ///
    /// Vello GPU doesn't support masks and panics if one is set.
    // TODO: Support masks in Vello GPU.
    pub mask: Option<MaskRef<'a>>,
    /// A filter applied to the layer.
    pub filter: Option<Filter>,
}

impl Default for Layer<'_> {
    fn default() -> Self {
        Self {
            clip: None,
            blend_mode: BlendMode::default(),
            opacity: 1.0,
            mask: None,
            filter: None,
        }
    }
}

impl<'a> Layer<'a> {
    /// Clip the layer to `clip`.
    #[must_use]
    pub fn with_clip(mut self, clip: impl Into<Clip<'a>>) -> Self {
        self.clip = Some(clip.into());
        self
    }

    /// Set the blend mode.
    #[must_use]
    pub fn with_blend_mode(mut self, blend_mode: BlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }

    /// Set the opacity.
    #[must_use]
    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }

    /// Set the mask.
    #[must_use]
    pub fn with_mask(mut self, mask: impl Into<MaskRef<'a>>) -> Self {
        self.mask = Some(mask.into());
        self
    }

    /// Set the filter.
    #[must_use]
    pub fn with_filter(mut self, filter: Filter) -> Self {
        self.filter = Some(filter);
        self
    }
}
