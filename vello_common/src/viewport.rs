// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Shared viewport state.

use crate::clip::{ClipNesting, ClipRef, ClipState};
use crate::filter::FilterData;
use crate::geometry::{RectU16, SizeU16};
use crate::kurbo::{Affine, BezPath, Rect};
use crate::record::{LayerClip, PoppedLayer};
use crate::strip_generator::{StripGenerator, StripStorage};
use crate::util::strip_bbox;
use alloc::vec::Vec;
use fearless_simd::Level;
use peniko::{BlendMode, Fill};

/// Whether a layer without a clip path of its own must still be clipped to the active clip.
///
/// Filter and destructive blend layers can change pixels outside their contents, so the active
/// clip has to limit their output.
pub fn layer_needs_clip(blend_mode: BlendMode, is_filter_layer: bool) -> bool {
    is_filter_layer || blend_mode.is_destructive()
}

/// Viewport state storing information about clip state and active strip generators in
/// currently active root viewports.
#[derive(Debug)]
pub struct ViewportState {
    clip_state: ClipState,
    clip_nesting: ClipNesting,
    strip_generator: StripGenerator,
    strip_generator_stack: Vec<StripGenerator>,
    level: Level,
    aliasing_threshold: Option<u8>,
}

impl ViewportState {
    /// Create a new viewport state.
    pub fn new(width: u16, height: u16, level: Level, aliasing_threshold: Option<u8>) -> Self {
        Self {
            clip_state: ClipState::new(),
            clip_nesting: ClipNesting::default(),
            strip_generator: StripGenerator::new(width, height, level, aliasing_threshold),
            strip_generator_stack: Vec::new(),
            level,
            aliasing_threshold,
        }
    }

    /// Width of the active viewport.
    pub fn width(&self) -> u16 {
        self.strip_generator.width()
    }

    /// Height of the active viewport.
    pub fn height(&self) -> u16 {
        self.strip_generator.height()
    }

    /// The accumulated shift that the pushed root viewports apply to their contents.
    pub fn root_transform(&self) -> Affine {
        self.clip_state.active_shift()
    }

    /// Return the current clip path and its known shape.
    pub fn clip(&self) -> Option<ClipRef<'_>> {
        self.clip_state.get()
    }

    /// Whether any root viewports are currently pushed.
    pub fn has_root_viewports(&self) -> bool {
        !self.strip_generator_stack.is_empty()
    }

    /// Use the active strip generator together with the current clip.
    pub fn with_generator_and_clip<R>(
        &mut self,
        f: impl FnOnce(&mut StripGenerator, Option<ClipRef<'_>>) -> R,
    ) -> R {
        let clip = self.clip_state.get();

        f(&mut self.strip_generator, clip)
    }

    /// Push a layer, returning its clip if it needs one.
    pub fn push_layer(
        &mut self,
        clip_path: Option<(&BezPath, Fill, Affine)>,
        blend_mode: BlendMode,
        filter_data: Option<&FilterData>,
        strip_storage: &mut StripStorage,
    ) -> Option<LayerClip> {
        self.clip_nesting.push_layer();
        // TODO: The layer clip already includes the exact active clip, but non-filter layers still
        // clip their contents to it as well, so anti-aliased clip edges are applied twice. Clip
        // the contents to the pixel bounds of the active clip instead, like for filter layers.
        let needs_clip = clip_path.is_some() || layer_needs_clip(blend_mode, filter_data.is_some());
        let layer_clip = needs_clip
            .then(|| {
                self.strip_generator.generate_layer_clip(
                    clip_path,
                    self.clip_state.get(),
                    strip_storage,
                )
            })
            .flatten()
            .map(|strip_range| LayerClip {
                bbox: strip_bbox(&strip_storage.strips[strip_range.clone()])
                    .unwrap_or(RectU16::ZERO),
                strip_range,
                thread_idx: 0,
            });
        if let Some(filter_data) = filter_data {
            self.push_root_viewport(filter_data);
        }
        layer_clip
    }

    /// Push a new clip path.
    pub fn push_clip_path(&mut self, path: &BezPath, fill_rule: Fill, transform: Affine) {
        self.clip_nesting.push_clip();
        self.clip_state
            .push_clip_path(path, &mut self.strip_generator, fill_rule, transform);
    }

    /// Push a rectangular clip path in viewport coordinates.
    pub fn push_clip_rect(&mut self, rect: &Rect) {
        self.clip_nesting.push_clip();
        self.clip_state
            .push_clip_rect(rect, &mut self.strip_generator);
    }

    /// Pop the last clip path.
    pub fn pop_clip(&mut self) {
        self.clip_nesting.pop_clip();
        self.clip_state.pop_clip();
    }

    fn push_root_viewport(&mut self, filter_data: &FilterData) {
        let viewport = filter_data.source_viewport(SizeU16::from_wh(
            self.strip_generator.width(),
            self.strip_generator.height(),
        ));
        // TODO: Use a pool of strip generators.
        let filter_generator = StripGenerator::new(
            viewport.width(),
            viewport.height(),
            self.level,
            self.aliasing_threshold,
        );
        let parent_generator = core::mem::replace(&mut self.strip_generator, filter_generator);
        self.strip_generator_stack.push(parent_generator);

        self.clip_state
            .push_root_viewport(filter_data.source_padding, &mut self.strip_generator);
    }

    /// Pop the layer last pushed with [`Self::push_layer`].
    pub fn pop_layer(&mut self, popped: PoppedLayer) {
        self.clip_nesting.pop_layer();
        if popped == PoppedLayer::Filter {
            self.pop_root_viewport();
        }
    }

    fn pop_root_viewport(&mut self) {
        self.strip_generator = self
            .strip_generator_stack
            .pop()
            .expect("root viewport stack underflow");

        self.clip_state.pop_root_viewport();
    }

    /// Reset strip generation and clipping for a new viewport.
    pub fn reset(&mut self, width: u16, height: u16) {
        self.clip_state.reset();
        self.clip_nesting.reset();
        self.strip_generator_stack.clear();
        self.strip_generator.reset(width, height);
    }
}
