// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Replays a decoded scene through the shared `Renderer` interface.
//!
//! The generated snapshot test in `snapshot_test` must issue exactly the same calls, so keep
//! the two in sync when the scene model changes.

use crate::images::ImageTable;
use crate::scene::{
    ClipCommand, Command, DrawCommand, DrawStyle, FuzzScene, FuzzShape, HEIGHT, LayerKind,
    MAX_CLIP_DEPTH, MAX_LAYER_DEPTH, WIDTH,
};
use vello_common::clip::Clip;
use vello_common::kurbo::{Affine, Rect};
use vello_common::paint::Paint;
use vello_tests::renderer::Renderer;

/// Layers are all popped at the end because rendering requires it; pending clip paths are left in
/// place because both backends permit that.
///
/// `images` must have been registered on `renderer`, which starts from a reset state.
pub(crate) fn replay_scene(scene: &FuzzScene, renderer: &mut impl Renderer, images: &ImageTable) {
    renderer.fill_rect(
        &Rect::new(0.0, 0.0, f64::from(WIDTH), f64::from(HEIGHT)),
        scene.background.to_color(),
        Affine::IDENTITY,
    );

    let mut layer_depth = 0;
    let mut clip_depth = 0;
    for command in &scene.commands {
        match command {
            Command::Draw(draw) => replay_draw(draw, renderer, images),
            Command::PushLayer(layer) if layer_depth < MAX_LAYER_DEPTH => {
                match layer {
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
                }
                layer_depth += 1;
            }
            Command::PopLayer if layer_depth > 0 => {
                renderer.pop_layer();
                layer_depth -= 1;
            }
            Command::PushClip(clip) if clip_depth < MAX_CLIP_DEPTH => {
                replay_clip(clip, renderer);
                clip_depth += 1;
            }
            Command::PopClip if clip_depth > 0 => {
                renderer.pop_clip();
                clip_depth -= 1;
            }
            Command::PushLayer(_) | Command::PopLayer | Command::PushClip(_) | Command::PopClip => {
            }
        }
    }
    for _ in 0..layer_depth {
        renderer.pop_layer();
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
