// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Traits for rendering glyphs and replaying them.

use crate::atlas::AtlasSlot;
use crate::kurbo::Affine;
use crate::peniko::BlendMode;
use vello_common::draw::{Clip, FillDraw, StrokeDraw};
use vello_common::paint::ImageSource;

// TODO: This trait is only temporary and will hopefully be replaced once we have a better
// unifying imaging API.
/// A sink for low-level glyph drawing commands.
pub trait DrawSink {
    /// Fill a shape.
    fn fill(&mut self, draw: FillDraw<'_>);
    /// Push a clip path.
    fn push_clip(&mut self, clip: Clip<'_>, transform: Affine);
    /// Pop the most recent clip path.
    fn pop_clip(&mut self);
    /// Push an isolated layer that is composited with `blend_mode` when popped.
    fn push_layer(&mut self, blend_mode: BlendMode);
    /// Pop the most recent layer.
    fn pop_layer(&mut self);
    /// Width of the surface.
    fn width(&self) -> u16;
    /// Height of the surface.
    fn height(&self) -> u16;
}

/// A renderer that can draw sequences of cached and uncached glyphs.
pub trait GlyphRenderer: DrawSink {
    /// Stroke a shape.
    fn stroke(&mut self, draw: StrokeDraw<'_>);

    // Hopefully we can get rid of those below in the future.

    /// Construct the [`ImageSource`] for sampling a cached glyph from the atlas.
    fn atlas_image_source(&self, atlas_slot: &AtlasSlot) -> ImageSource;

    /// Compute the paint transform for sampling a cached glyph from the atlas.
    fn atlas_paint_transform(&self, atlas_slot: &AtlasSlot) -> Affine;
}
