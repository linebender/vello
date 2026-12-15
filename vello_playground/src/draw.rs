// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Owned versions of Vello's draw, clip and layer descriptions, which scripts build and pass to
//! `ctx`.
//!
//! Vello's `FillDraw`, `StrokeDraw`, `Clip` and `Layer` borrow their shape and paint, which values
//! in a script can't, so scripts build these instead and the canvas borrows from them to draw.

use rhai::Dynamic;
use vello_cpu::BlurredRoundedRect;
use vello_cpu::filter_effects::Filter;
use vello_cpu::kurbo::{Affine, BezPath, Rect, Stroke};
use vello_cpu::peniko::{BlendMode, Fill};

use crate::canvas::{Ctx, Font};
use crate::values::{Res, is_finite_path, shape};

pub(crate) type Paint = vello_cpu::Paint;

/// The geometry of a draw or clip.
///
/// Rectangles are kept as rectangles, so that Vello can draw them with its fast path; other shapes
/// are converted to paths.
#[derive(Clone, Debug)]
pub(crate) enum DrawShape {
    Rect(Rect),
    Path(BezPath),
}

impl DrawShape {
    /// Reads a rectangle, any other kurbo shape, or a string of SVG path data.
    pub(crate) fn from_value(value: &Dynamic) -> Res<Self> {
        match value.clone().try_cast::<Rect>() {
            Some(rect) => Ok(Self::Rect(rect)),
            None => shape(value).map(Self::Path),
        }
    }

    fn as_vello(&self) -> vello_cpu::DrawShape<'_> {
        match self {
            Self::Rect(rect) => vello_cpu::DrawShape::Rect(*rect),
            Self::Path(path) => vello_cpu::DrawShape::Path(path),
        }
    }

    pub(crate) fn is_finite(&self) -> bool {
        match self {
            Self::Rect(rect) => rect.is_finite(),
            Self::Path(path) => is_finite_path(path),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct FillDraw {
    pub(crate) shape: DrawShape,
    pub(crate) paint: Paint,
    pub(crate) transform: Affine,
    pub(crate) fill_rule: Fill,
    pub(crate) aliasing_threshold: Option<u8>,
}

impl FillDraw {
    pub(crate) fn new(shape: DrawShape, paint: Paint) -> Self {
        Self {
            shape,
            paint,
            transform: Affine::IDENTITY,
            fill_rule: Fill::NonZero,
            aliasing_threshold: None,
        }
    }

    /// Borrows the draw as Vello's, drawn with `transform` instead of its own.
    pub(crate) fn as_vello(&self, transform: Affine) -> vello_cpu::FillDraw<'_> {
        let draw = vello_cpu::FillDraw::new(self.shape.as_vello(), &self.paint)
            .with_transform(transform)
            .with_fill_rule(self.fill_rule);
        match self.aliasing_threshold {
            Some(threshold) => draw.with_aliasing_threshold(threshold),
            None => draw,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct StrokeDraw {
    pub(crate) shape: DrawShape,
    pub(crate) stroke: Stroke,
    pub(crate) paint: Paint,
    pub(crate) transform: Affine,
    pub(crate) aliasing_threshold: Option<u8>,
}

impl StrokeDraw {
    pub(crate) fn new(shape: DrawShape, stroke: Stroke, paint: Paint) -> Self {
        Self {
            shape,
            stroke,
            paint,
            transform: Affine::IDENTITY,
            aliasing_threshold: None,
        }
    }

    /// Borrows the draw as Vello's, drawn with `transform` instead of its own.
    pub(crate) fn as_vello(&self, transform: Affine) -> vello_cpu::StrokeDraw<'_> {
        let draw = vello_cpu::StrokeDraw::new(self.shape.as_vello(), &self.stroke, &self.paint)
            .with_transform(transform);
        match self.aliasing_threshold {
            Some(threshold) => draw.with_aliasing_threshold(threshold),
            None => draw,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Clip {
    pub(crate) shape: DrawShape,
    pub(crate) fill_rule: Fill,
    pub(crate) aliasing_threshold: Option<u8>,
}

impl Clip {
    pub(crate) fn new(shape: DrawShape) -> Self {
        Self {
            shape,
            fill_rule: Fill::NonZero,
            aliasing_threshold: None,
        }
    }

    /// Reads a `Clip`, or a shape to clip to with the non-zero fill rule.
    pub(crate) fn from_value(value: &Dynamic) -> Res<Self> {
        match value.clone().try_cast::<Self>() {
            Some(clip) => Ok(clip),
            None => DrawShape::from_value(value).map(Self::new),
        }
    }

    pub(crate) fn as_vello(&self) -> vello_cpu::Clip<'_> {
        let clip = vello_cpu::Clip::new(self.shape.as_vello()).with_fill_rule(self.fill_rule);
        match self.aliasing_threshold {
            Some(threshold) => clip.with_aliasing_threshold(threshold),
            None => clip,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Layer {
    pub(crate) clip: Option<Clip>,
    pub(crate) blend_mode: BlendMode,
    pub(crate) opacity: f32,
    pub(crate) filter: Option<Filter>,
}

impl Default for Layer {
    fn default() -> Self {
        Self {
            clip: None,
            blend_mode: BlendMode::default(),
            opacity: 1.0,
            filter: None,
        }
    }
}

impl Layer {
    pub(crate) fn as_vello(&self) -> vello_cpu::Layer<'_> {
        let mut layer = vello_cpu::Layer::default()
            .with_blend_mode(self.blend_mode)
            .with_opacity(self.opacity);
        if let Some(clip) = &self.clip {
            layer = layer.with_clip(clip.as_vello());
        }
        if let Some(filter) = &self.filter {
            layer = layer.with_filter(filter.clone());
        }
        layer
    }
}

#[derive(Clone, Debug)]
pub(crate) struct BlurredRoundedRectDraw {
    pub(crate) shape: BlurredRoundedRect,
    pub(crate) path: Option<BezPath>,
    pub(crate) fill_rule: Fill,
    pub(crate) inverted: bool,
    pub(crate) blend_mode: BlendMode,
    pub(crate) transform: Affine,
}

impl BlurredRoundedRectDraw {
    pub(crate) fn new(shape: BlurredRoundedRect) -> Self {
        Self {
            shape,
            path: None,
            fill_rule: Fill::NonZero,
            inverted: false,
            blend_mode: BlendMode::default(),
            transform: Affine::IDENTITY,
        }
    }

    /// Borrows the draw as Vello's, drawn with `transform` instead of its own.
    pub(crate) fn as_vello(&self, transform: Affine) -> vello_cpu::BlurredRoundedRectDraw<'_> {
        let draw = vello_cpu::BlurredRoundedRectDraw::new(self.shape)
            .with_fill_rule(self.fill_rule)
            .with_inverted(self.inverted)
            .with_blend_mode(self.blend_mode)
            .with_transform(transform);
        match &self.path {
            Some(path) => draw.with_path(path),
            None => draw,
        }
    }
}

/// The settings of a run of glyphs, which draws text into the canvas that `ctx` refers to.
#[derive(Clone, Debug)]
pub(crate) struct GlyphRun {
    pub(crate) ctx: Ctx,
    pub(crate) font: Font,
    pub(crate) paint: Paint,
    pub(crate) transform: Affine,
    pub(crate) font_size: f32,
    pub(crate) hint: bool,
}
