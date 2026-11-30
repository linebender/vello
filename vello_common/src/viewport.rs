// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Shared viewport state.

use crate::clip::{ClipRef, ClipState};
use crate::filter::FilterData;
use crate::geometry::{RectU16, SizeU16};
use crate::kurbo::{Affine, BezPath, Rect};
use crate::record::LayerClip;
use crate::strip_generator::{StripGenerator, StripStorage};
use crate::util::strip_bbox;
use alloc::vec::Vec;
use fearless_simd::Level;
use peniko::{BlendMode, Fill};

/// Viewport state storing information about clip state and active strip generators in
/// currently active root viewports.
#[derive(Debug)]
pub struct ViewportState {
    clip_state: ClipState,
    strip_generator: StripGenerator,
    strip_generator_stack: Vec<StripGenerator>,
    level: Level,
}

impl ViewportState {
    /// Create a new viewport state.
    pub fn new(width: u16, height: u16, level: Level) -> Self {
        Self {
            clip_state: ClipState::new(),
            strip_generator: StripGenerator::new(width, height, level),
            strip_generator_stack: Vec::new(),
            level,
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

    /// Push a new clip path.
    pub fn push_clip_path(
        &mut self,
        path: &BezPath,
        fill_rule: Fill,
        transform: Affine,
        aliasing_threshold: Option<u8>,
    ) {
        self.clip_state.push_clip_path(
            path,
            &mut self.strip_generator,
            fill_rule,
            transform,
            aliasing_threshold,
        );
    }

    /// Push a rectangular clip path in viewport coordinates.
    pub fn push_clip_rect(&mut self, rect: &Rect) {
        self.clip_state
            .push_clip_rect(rect, &mut self.strip_generator);
    }

    /// See [`ClipState::set_scissor_rect`].
    pub fn set_scissor_rect(&mut self, rect: Option<Rect>) {
        self.clip_state
            .set_scissor_rect(rect, &mut self.strip_generator);
    }

    /// Generate the clip of a layer that is about to be pushed, and push its root viewport if it
    /// is a filter layer.
    pub fn push_layer(
        &mut self,
        clip_path: Option<(&BezPath, Fill, Affine, Option<u8>)>,
        blend_mode: BlendMode,
        filter_data: Option<&FilterData>,
        strip_storage: &mut StripStorage,
    ) -> Option<LayerClip> {
        let strip_start = strip_storage.strips.len();
        let has_clip = match clip_path {
            Some((path, fill_rule, transform, aliasing_threshold)) => {
                self.strip_generator.generate_filled_path(
                    path,
                    fill_rule,
                    transform,
                    aliasing_threshold,
                    strip_storage,
                    self.clip_state.get().map(|clip| clip.path),
                );
                true
            }
            None if filter_data.is_some() || blend_mode.is_destructive() => {
                match self.clip_state.active_scissor() {
                    Some(scissor) => {
                        self.strip_generator.generate_filled_rect_fast(
                            &scissor,
                            strip_storage,
                            None,
                        );
                        true
                    }
                    None => false,
                }
            }
            None => false,
        };
        if let Some(filter_data) = filter_data {
            self.push_root_viewport(filter_data);
        }
        has_clip.then(|| {
            let strip_range = strip_start..strip_storage.strips.len();
            LayerClip {
                bbox: strip_bbox(&strip_storage.strips[strip_range.clone()])
                    .unwrap_or(RectU16::ZERO),
                strip_range,
                thread_idx: 0,
            }
        })
    }

    /// Pop the last clip path.
    pub fn pop_clip(&mut self) {
        self.clip_state.pop_clip();
    }

    fn push_root_viewport(&mut self, filter_data: &FilterData) {
        let viewport = filter_data.source_viewport(SizeU16::from_wh(
            self.strip_generator.width(),
            self.strip_generator.height(),
        ));
        // TODO: Use a pool of strip generators.
        let filter_generator = StripGenerator::new(viewport.width(), viewport.height(), self.level);
        let parent_generator = core::mem::replace(&mut self.strip_generator, filter_generator);
        self.strip_generator_stack.push(parent_generator);

        self.clip_state
            .push_root_viewport(filter_data.source_padding, &mut self.strip_generator);
    }

    /// Pop the last root viewport.
    pub fn pop_root_viewport(&mut self) {
        self.strip_generator = self
            .strip_generator_stack
            .pop()
            .expect("root viewport stack underflow");

        self.clip_state.pop_root_viewport(&mut self.strip_generator);
    }

    /// Reset strip generation and clipping for a new viewport.
    pub fn reset(&mut self, width: u16, height: u16) {
        self.clip_state.reset();
        self.strip_generator_stack.clear();
        self.strip_generator.reset(width, height);
    }
}
