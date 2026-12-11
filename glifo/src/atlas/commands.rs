// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Deferred atlas rendering commands.
//!
//! During glyph encoding, outline and COLR glyph draw commands are recorded
//! into an [`AtlasCommandRecorder`] rather than being executed immediately.
//! At render time the application drains the pending recorders (grouped by
//! atlas page) and replays them into a single glyph renderer that is reset
//! between pages.
//!
//! This approach:
//! - Supports multiple atlas pages (not just page 0)
//! - Keeps a single glyph renderer (same atlas page size)
//! - Mirrors the `drain_pending_uploads` pattern used for bitmap glyphs

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::DrawSink;
use crate::kurbo::{Affine, BezPath, Rect, Shape};
use crate::peniko::{BlendMode, Fill};
use vello_common::draw::{Clip, DrawShape, FillDraw};
use vello_common::paint::Paint;

/// A single draw command recorded for deferred atlas rendering.
///
/// The variants correspond 1:1 to the methods on [`DrawSink`].
///
/// [`DrawSink`]: crate::interface::DrawSink
#[derive(Clone, Debug)]
pub enum AtlasCommand {
    /// Fill a path.
    FillPath(Arc<BezPath>, Paint, Affine),
    /// Fill a rectangle.
    FillRect(Rect, Paint, Affine),
    /// Push a clip layer defined by a path.
    PushClipLayer(Arc<BezPath>, Affine),
    /// Push a clip path.
    PushClipPath(Arc<BezPath>, Affine),
    /// Push a rectangular clip path.
    PushClipRect(Rect, Affine),
    /// Push a blend/compositing layer.
    PushBlendLayer(BlendMode),
    /// Pop the most recent clip or blend layer.
    PopLayer,
    /// Pop the most recent clip shape.
    PopClip,
}

/// Records atlas draw commands for a single atlas page.
///
/// The recorder exposes the same method API as the actual renderers
/// (`RenderContext`, `Scene`). It also implements [`DrawSink`] so
/// that the COLR glyph painter can write into it directly.
///
/// [`DrawSink`]: crate::DrawSink
pub struct AtlasCommandRecorder {
    /// Which atlas page these commands target.
    pub page_index: u32,
    /// The recorded commands.
    pub commands: Vec<AtlasCommand>,
    /// Width of the glyph renderer / atlas page (pixels).
    pub(crate) width: u16,
    /// Height of the glyph renderer / atlas page (pixels).
    pub(crate) height: u16,
}

impl AtlasCommandRecorder {
    /// Create a new recorder for the given atlas page.
    ///
    /// `width` and `height` must match the glyph renderer dimensions
    /// (i.e. the atlas page size) so that COLR `fill_solid` / `fill_gradient`
    /// produce correctly-sized fill rects.
    pub fn new(page_index: u32, width: u16, height: u16) -> Self {
        Self {
            page_index,
            commands: Vec::new(),
            width,
            height,
        }
    }
}

impl DrawSink for AtlasCommandRecorder {
    #[inline]
    fn fill(&mut self, draw: FillDraw<'_>) {
        debug_assert!(draw.mask.is_none(), "atlas commands don't support masks");
        debug_assert!(
            draw.fill_rule == Fill::NonZero && draw.aliasing_threshold.is_none(),
            "atlas commands only support anti-aliased non-zero fills"
        );
        let command = match draw.shape {
            DrawShape::Rect(rect) => {
                AtlasCommand::FillRect(rect, draw.paint.into(), draw.transform)
            }
            DrawShape::Path(path) => {
                AtlasCommand::FillPath(Arc::new(path.clone()), draw.paint.into(), draw.transform)
            }
        };
        self.commands.push(command);
    }

    #[inline]
    fn push_clip_layer(&mut self, clip: Clip<'_>, transform: Affine) {
        debug_assert_default_clip(&clip);
        let path = match clip.shape {
            DrawShape::Rect(rect) => rect.to_path(0.1),
            DrawShape::Path(path) => path.clone(),
        };
        self.commands
            .push(AtlasCommand::PushClipLayer(Arc::new(path), transform));
    }

    #[inline]
    fn push_clip(&mut self, clip: Clip<'_>, transform: Affine) {
        debug_assert_default_clip(&clip);
        let command = match clip.shape {
            DrawShape::Rect(rect) => AtlasCommand::PushClipRect(rect, transform),
            DrawShape::Path(path) => AtlasCommand::PushClipPath(Arc::new(path.clone()), transform),
        };
        self.commands.push(command);
    }

    #[inline]
    fn push_blend_layer(&mut self, blend_mode: BlendMode) {
        self.commands.push(AtlasCommand::PushBlendLayer(blend_mode));
    }

    #[inline]
    fn pop_layer(&mut self) {
        self.commands.push(AtlasCommand::PopLayer);
    }

    #[inline]
    fn pop_clip(&mut self) {
        self.commands.push(AtlasCommand::PopClip);
    }

    #[inline]
    fn width(&self) -> u16 {
        self.width
    }

    #[inline]
    fn height(&self) -> u16 {
        self.height
    }
}

impl core::fmt::Debug for AtlasCommandRecorder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AtlasCommandRecorder")
            .field("page_index", &self.page_index)
            .field("commands", &self.commands.len())
            .field("width", &self.width)
            .field("height", &self.height)
            .finish()
    }
}

fn debug_assert_default_clip(clip: &Clip<'_>) {
    debug_assert!(
        clip.fill_rule == Fill::NonZero && clip.aliasing_threshold.is_none(),
        "atlas commands only support anti-aliased non-zero clips"
    );
}
