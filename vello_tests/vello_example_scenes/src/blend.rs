// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Example compositing an image using blend layers.

use crate::{ExampleScene, FillDraw, Layer, RenderingContext};
use vello_common::color::palette::css::{BLUE, GREEN, PURPLE, RED, YELLOW};
use vello_common::kurbo::{Affine, Circle, Point, Rect, Shape};
use vello_common::peniko::{BlendMode, Color, Compose, Mix};

/// Blend scene state
#[derive(Debug)]
pub struct BlendScene {}

impl ExampleScene for BlendScene {
    fn render<T: RenderingContext>(
        &mut self,
        ctx: &mut T,
        _resources: &mut T::Resources,
        root_transform: Affine,
    ) {
        render(ctx, root_transform);
    }
}

impl BlendScene {
    /// Create a new `BlendScene`
    pub fn new() -> Self {
        Self {}
    }
}

impl Default for BlendScene {
    fn default() -> Self {
        Self::new()
    }
}

/// Demonstrates a complex compositing scene.
pub fn render(ctx: &mut impl RenderingContext, root_transform: Affine) {
    ctx.push_layer(
        Layer::default().with_blend_mode(BlendMode {
            mix: Mix::Normal,
            compose: Compose::SrcOver,
        }),
        root_transform,
    );

    ctx.fill(
        FillDraw::new(
            Rect::new(0.0, 0.0, 100.0, 100.0),
            Color::from_rgb8(240, 240, 240),
        )
        .with_transform(root_transform),
    );

    // Base layer circles to shine through
    ctx.fill(
        FillDraw::new(
            &Circle::new(Point::new(30.0, 30.0), 25.0).to_path(0.1),
            YELLOW,
        )
        .with_transform(root_transform),
    );
    ctx.fill(
        FillDraw::new(
            &Circle::new(Point::new(70.0, 30.0), 25.0).to_path(0.1),
            BLUE,
        )
        .with_transform(root_transform),
    );
    ctx.fill(
        FillDraw::new(&Circle::new(Point::new(30.0, 70.0), 25.0).to_path(0.1), RED)
            .with_transform(root_transform),
    );
    ctx.fill(
        FillDraw::new(
            &Circle::new(Point::new(70.0, 70.0), 25.0).to_path(0.1),
            GREEN,
        )
        .with_transform(root_transform),
    );

    // Layer 1: Simulate clip to center area using compositing
    ctx.push_layer(Layer::default(), root_transform);
    {
        // Draw the "clip" shape first
        ctx.fill(
            FillDraw::new(
                &Circle::new(Point::new(50.0, 50.0), 40.0).to_path(0.1),
                Color::WHITE,
            )
            .with_transform(root_transform),
        );

        // Now use SrcIn to clip content to that shape
        ctx.push_layer(
            Layer::default().with_blend_mode(BlendMode::new(Mix::Normal, Compose::SrcIn)),
            root_transform,
        );
        {
            // Layer 2: Semi-transparent purple overlay
            ctx.push_layer(Layer::default().with_opacity(0.7), root_transform);
            ctx.fill(
                FillDraw::new(Rect::new(0.0, 0.0, 100.0, 100.0), PURPLE)
                    .with_transform(root_transform),
            );
            ctx.pop_layer();

            // Layer 3: XOR blend mode with smaller clip simulation
            ctx.push_layer(Layer::default(), root_transform);
            {
                // Draw the "clip" rectangle
                ctx.fill(
                    FillDraw::new(Rect::new(25.0, 25.0, 75.0, 75.0), Color::WHITE)
                        .with_transform(root_transform),
                );

                // Use SrcIn to clip the XOR content
                ctx.push_layer(
                    Layer::default().with_blend_mode(BlendMode::new(Mix::Normal, Compose::SrcIn)),
                    root_transform,
                );
                {
                    ctx.push_layer(
                        Layer::default().with_blend_mode(BlendMode::new(Mix::Normal, Compose::Xor)),
                        root_transform,
                    );

                    // Draw overlapping circles with XOR
                    ctx.fill(
                        FillDraw::new(&Circle::new(Point::new(40.0, 40.0), 20.0).to_path(0.1), RED)
                            .with_transform(root_transform),
                    );
                    ctx.fill(
                        FillDraw::new(
                            &Circle::new(Point::new(60.0, 40.0), 20.0).to_path(0.1),
                            BLUE,
                        )
                        .with_transform(root_transform),
                    );

                    ctx.pop_layer();
                }
                ctx.pop_layer();
            }
            ctx.pop_layer();

            // Layer 4: Nested opacity with Plus blend
            ctx.push_layer(Layer::default().with_opacity(0.5), root_transform);
            ctx.push_layer(
                Layer::default().with_blend_mode(BlendMode::new(Mix::Normal, Compose::Plus)),
                root_transform,
            );
            {
                ctx.fill(
                    FillDraw::new(
                        &Circle::new(Point::new(50.0, 60.0), 15.0).to_path(0.1),
                        YELLOW,
                    )
                    .with_transform(root_transform),
                );

                // Layer 5: "Clip" simulation with SrcIn
                ctx.push_layer(Layer::default(), root_transform);
                {
                    ctx.fill(
                        FillDraw::new(
                            &Circle::new(Point::new(50.0, 50.0), 30.0).to_path(0.1),
                            Color::WHITE,
                        )
                        .with_transform(root_transform),
                    );

                    // Use SrcIn twice (once for the clip, once for the original SrcIn)
                    ctx.push_layer(
                        Layer::default()
                            .with_blend_mode(BlendMode::new(Mix::Normal, Compose::SrcIn)),
                        root_transform,
                    );
                    {
                        ctx.push_layer(
                            Layer::default()
                                .with_blend_mode(BlendMode::new(Mix::Normal, Compose::SrcIn)),
                            root_transform,
                        );
                        {
                            ctx.fill(
                                FillDraw::new(Rect::new(35.0, 35.0, 65.0, 65.0), GREEN)
                                    .with_transform(root_transform),
                            );
                        }
                        ctx.pop_layer();
                    }
                    ctx.pop_layer();
                }
                ctx.pop_layer();
            }
            ctx.pop_layer();
            ctx.pop_layer();

            // Layer 6: Final overlay with DestOut to create a hole
            ctx.push_layer(
                Layer::default().with_blend_mode(BlendMode::new(Mix::Normal, Compose::DestOut)),
                root_transform,
            );
            ctx.fill(
                FillDraw::new(
                    &Circle::new(Point::new(50.0, 50.0), 10.0).to_path(0.1),
                    Color::BLACK,
                )
                .with_transform(root_transform),
            );
            ctx.pop_layer();
        }
        ctx.pop_layer();
    }
    ctx.pop_layer();

    ctx.pop_layer();
}
