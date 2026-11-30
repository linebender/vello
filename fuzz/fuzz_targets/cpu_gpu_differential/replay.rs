// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Replays a decoded scene through the shared `Renderer` interface.
//!
//! The generated snapshot test in `snapshot_test` must issue exactly the same calls, so keep
//! the two in sync when the scene model changes.

use crate::images::ImageTable;
use crate::scene::{
    ClipCommand, Command, DrawCommand, DrawStyle, FuzzScene, FuzzShape, HEIGHT, LayerKind, Nested,
    NestingStack, WIDTH,
};
use vello_common::clip::Clip;
use vello_common::kurbo::{Affine, Rect};
use vello_common::paint::Paint;
use vello_tests::renderer::Renderer;

/// Layers and the clips inside them are popped at the end; clips outside all layers stay pending.
///
/// `images` must have been registered on `renderer`, which starts from a reset state.
pub(crate) fn replay_scene(scene: &FuzzScene, renderer: &mut impl Renderer, images: &ImageTable) {
    renderer.fill_rect(
        &Rect::new(0.0, 0.0, f64::from(WIDTH), f64::from(HEIGHT)),
        scene.background.to_color(),
        Affine::IDENTITY,
    );

    let mut nesting = NestingStack::default();
    for command in &scene.commands {
        if !nesting.apply(command) {
            continue;
        }
        match command {
            Command::Draw(draw) => replay_draw(draw, renderer, images),
            Command::PushLayer(layer) => match layer {
                LayerKind::Clip(clip) => {
                    let path = clip.shape.to_path();
                    let fill = clip.fill_rule.to_fill();
                    let transform = clip.transform.to_affine();
                    renderer.push_clip_layer(Clip { path: &path, fill }, transform);
                }
                LayerKind::Opacity(opacity) => {
                    renderer.push_opacity_layer(LayerKind::opacity(*opacity));
                }
                LayerKind::Blend(mix) => renderer.push_blend_layer(mix.to_blend_mode()),
            },
            Command::PopLayer => renderer.pop_layer(),
            Command::PushClip(clip) => replay_clip(clip, renderer),
            Command::PopClip => renderer.pop_clip(),
        }
    }
    for nested in nesting.unwind_layers() {
        match nested {
            Nested::Layer => renderer.pop_layer(),
            Nested::Clip => renderer.pop_clip(),
        }
    }
}

fn replay_clip(clip: &ClipCommand, renderer: &mut impl Renderer) {
    let transform = clip.transform.to_affine();
    match &clip.shape {
        FuzzShape::Rect(rect) => renderer.push_clip_rect(&rect.to_rect(), transform),
        FuzzShape::Path(path) => {
            let path = path.to_path();
            let clip = Clip {
                path: &path,
                fill: clip.fill_rule.to_fill(),
            };
            renderer.push_clip_path(clip, transform);
        }
    }
}

fn replay_draw(draw: &DrawCommand, renderer: &mut impl Renderer, images: &ImageTable) {
    let transform = draw.transform.to_affine();
    let mut paint = Paint::from(draw.paint.to_paint(images));
    if draw.paint.uses_paint_transform() {
        paint.transform = draw.paint_transform.to_affine();
    }
    match &draw.style {
        DrawStyle::Fill(fill_rule) => match &draw.shape {
            FuzzShape::Rect(rect) => renderer.fill_rect(&rect.to_rect(), paint, transform),
            FuzzShape::Path(path) => {
                renderer.fill_path(&path.to_path(), fill_rule.to_fill(), paint, transform);
            }
        },
        DrawStyle::Stroke(stroke) => {
            let stroke = stroke.to_stroke();
            match &draw.shape {
                FuzzShape::Rect(rect) => {
                    renderer.stroke_rect(&rect.to_rect(), &stroke, paint, transform);
                }
                FuzzShape::Path(path) => {
                    renderer.stroke_path(&path.to_path(), &stroke, paint, transform);
                }
            }
        }
    }
}
