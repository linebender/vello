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
use vello_common::strip_generator::CoverageTransfer;

/// A single draw command recorded for deferred atlas rendering.
///
/// The variants correspond 1:1 to the methods on [`DrawSink`].
///
/// [`DrawSink`]: crate::interface::DrawSink
#[derive(Clone, Debug)]
pub enum AtlasCommand {
    /// Fill a path, mapping its coverage through a transfer.
    FillPath(Arc<BezPath>, Paint, Affine, CoverageTransfer),
    /// Fill a rectangle.
    ///
    /// [`AtlasCommandRecorder`] records a rectangle whose coverage transfer is not the identity as
    /// a [`FillPath`](Self::FillPath).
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
            DrawShape::Rect(rect) if draw.coverage_transfer == CoverageTransfer::IDENTITY => {
                AtlasCommand::FillRect(rect, draw.paint.into(), draw.transform)
            }
            DrawShape::Rect(rect) => AtlasCommand::FillPath(
                Arc::new(rect.to_path(0.1)),
                draw.paint.into(),
                draw.transform,
                draw.coverage_transfer,
            ),
            DrawShape::Path(path) => AtlasCommand::FillPath(
                Arc::new(path.clone()),
                draw.paint.into(),
                draw.transform,
                draw.coverage_transfer,
            ),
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

#[cfg(test)]
mod tests {
    use super::AtlasCommandRecorder;
    use crate::DrawSink;
    use crate::kurbo::{Affine, Rect, Shape};
    use crate::peniko::BlendMode;
    use crate::peniko::color::palette::css::BLACK;
    use crate::renderer::replay_atlas_commands;
    use vello_common::draw::{Clip, DrawShape, FillDraw};
    use vello_common::fearless_simd::Level;
    use vello_common::strip_generator::{CoverageTransfer, StripGenerator, StripStorage};

    const SIZE: u16 = 32;

    /// Generates the strips of each fill, as a renderer would.
    struct StripSink {
        generator: StripGenerator,
        storage: StripStorage,
    }

    impl StripSink {
        fn new() -> Self {
            Self {
                generator: StripGenerator::new(SIZE, SIZE, Level::baseline()),
                storage: StripStorage::default(),
            }
        }
    }

    impl DrawSink for StripSink {
        fn fill(&mut self, draw: FillDraw<'_>) {
            let path = match draw.shape {
                DrawShape::Rect(rect) => rect.to_path(0.1),
                DrawShape::Path(path) => path.clone(),
            };
            self.generator.generate_filled_path(
                &path,
                draw.fill_rule,
                draw.transform,
                draw.aliasing_threshold,
                draw.coverage_transfer,
                &mut self.storage,
                None,
            );
        }

        fn push_clip_layer(&mut self, _clip: Clip<'_>, _transform: Affine) {
            unreachable!("only fills are recorded");
        }

        fn push_blend_layer(&mut self, _blend_mode: BlendMode) {
            unreachable!("only fills are recorded");
        }

        fn pop_layer(&mut self) {
            unreachable!("only fills are recorded");
        }

        fn width(&self) -> u16 {
            SIZE
        }

        fn height(&self) -> u16 {
            SIZE
        }
    }

    // glifo never records a rect with a transfer, but any caller of the public `DrawSink` can.
    // Unlike the options `fill` debug-asserts against, that input is supported, so its conversion
    // into a path must also hold with debug assertions off.
    #[test]
    fn rect_with_coverage_transfer_replays_with_it() {
        let draw = FillDraw::new(Rect::new(2.3, 2.6, 27.7, 17.2), BLACK)
            .with_transform(Affine::translate((1.5, 0.25)))
            .with_coverage_transfer(CoverageTransfer::new(0.0, 1.5));
        let mut recorder = AtlasCommandRecorder::new(0, SIZE, SIZE);
        recorder.fill(draw);

        let mut replayed = StripSink::new();
        replay_atlas_commands(&mut recorder.commands, &mut replayed);
        let mut direct = StripSink::new();
        direct.fill(draw);
        let mut untransferred = StripSink::new();
        untransferred.fill(draw.with_coverage_transfer(CoverageTransfer::IDENTITY));

        assert_eq!(replayed.storage, direct.storage);
        assert_ne!(replayed.storage.alphas, untransferred.storage.alphas);
    }
}
