// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Tests for confining a render to a region of the target.

use crate::renderer::Renderer;
use vello_common::color::AlphaColor;
use vello_common::color::palette::css::{BLUE, LIME, ORANGE, ROYAL_BLUE};
use vello_common::draw::FillDraw;
use vello_common::filter_effects::{EdgeMode, Filter, FilterPrimitive};
use vello_common::kurbo::{Affine, Circle, Rect, Shape};
use vello_dev_macros::vello_test;
use vello_gpu::{ClearSettings, RectU16, TargetInit};

/// Two disjoint rectangles with unaligned edges.
const REGION: &[RectU16] = &[RectU16::new(9, 13, 47, 51), RectU16::new(58, 54, 94, 91)];
const OVERLAPPING_REGION: &[RectU16] =
    &[RectU16::new(10, 10, 60, 60), RectU16::new(40, 40, 90, 90)];
const FILTER_REGION: &[RectU16] = &[RectU16::new(30, 30, 70, 70)];

/// Render the frame whose pixels a confined render must leave untouched.
fn render_previous_frame(ctx: &mut impl Renderer) {
    ctx.fill(FillDraw::new(Rect::new(20.0, 20.0, 80.0, 80.0), BLUE));
    ctx.flush();
    ctx.render();
    ctx.reset();
}

#[vello_test(skip_webgl, gpu_no_depth)]
fn region_clears_only_its_rects(ctx: &mut impl Renderer) {
    render_previous_frame(ctx);
    ctx.set_region(Some(REGION));
    ctx.set_target_init(TargetInit::Clear(ClearSettings::Viewport {
        color: AlphaColor::from_rgb8(18, 52, 86),
    }));
    ctx.fill(FillDraw::new(
        &Circle::new((50.0, 50.0), 42.5).to_path(0.1),
        LIME.with_alpha(0.6),
    ));
    ctx.fill(FillDraw::new(Rect::new(4.5, 30.25, 90.75, 40.5), ORANGE));
}

/// Overlapping rectangles still composite translucent content only once.
#[vello_test(skip_webgl, transparent)]
fn region_overlapping_rects(ctx: &mut impl Renderer) {
    render_previous_frame(ctx);
    ctx.set_region(Some(OVERLAPPING_REGION));
    ctx.set_target_init(TargetInit::SrcOver);
    ctx.fill(FillDraw::new(
        Rect::new(0.0, 0.0, 100.0, 100.0),
        LIME.with_alpha(0.5),
    ));
}

/// Filters still move content from outside of the region into it.
#[vello_test(skip_webgl, skip_multithreaded, gpu_tolerance = 2)]
fn region_filter_pulls_content_in(ctx: &mut impl Renderer) {
    render_previous_frame(ctx);
    ctx.set_region(Some(FILTER_REGION));
    ctx.push_filter_layer(
        Filter::from_primitive(FilterPrimitive::Offset { dx: -50.0, dy: 0.0 }),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(
        Rect::new(85.0, 35.0, 105.0, 65.0),
        ROYAL_BLUE,
    ));
    ctx.pop_layer();
    ctx.push_filter_layer(
        Filter::from_primitive(FilterPrimitive::gaussian_blur(4.0, EdgeMode::None)),
        Affine::IDENTITY,
    );
    ctx.fill(FillDraw::new(Rect::new(10.0, 45.0, 30.0, 75.0), ORANGE));
    ctx.pop_layer();
}

/// Plain `#[test]`s comparing confined with unconfined renders, which don't run in the browser.
#[cfg(not(target_arch = "wasm32"))]
mod exact {
    use super::{OVERLAPPING_REGION, REGION};
    use crate::renderer::{
        GpuRenderer, Layer, Renderer, lock_wgpu_tests, shared_wgpu_device_queue,
    };
    use crate::util::stops_blue_green_red_yellow;
    use crate::wgpu_external_texture::{
        CHECKER_UV_PLANE, CHECKER_Y_PLANE, IDENTITY_MATRIX, create_nv12_external_texture,
    };
    use std::fmt::Debug;
    use std::sync::Arc;
    use vello_common::color::palette::css::{
        AQUA, BLUE, LIME, ORANGE, REBECCA_PURPLE, ROYAL_BLUE, WHITE,
    };
    use vello_common::color::{AlphaColor, PremulRgba8, Srgb};
    use vello_common::draw::{FillDraw, StrokeDraw};
    use vello_common::filter_effects::{EdgeMode, Filter, FilterPrimitive};
    use vello_common::kurbo::{Affine, Circle, Point, Rect, Shape, Stroke};
    use vello_common::paint::{Image, ImageSource, Paint, TextureRegion};
    use vello_common::peniko::{
        BlendMode, Compose, Gradient, ImageQuality, ImageSampler, LinearGradientPosition, Mix,
    };
    use vello_common::pixmap::Pixmap;
    use vello_cpu::{Level, RenderMode};
    use vello_gpu::{
        ClearSettings, RectU16, RenderOptions, RenderTarget, RenderTargetConfig, Scene, TargetInit,
        TextureBindings, TextureId,
    };

    /// The two edges exposed by a diagonal scroll.
    const PAN_REGION: &[RectU16] = &[RectU16::new(0, 0, 100, 7), RectU16::new(93, 7, 100, 100)];
    /// Four vertical and four horizontal bars, which are split into 24 disjoint rectangles.
    const BARS_REGION: &[RectU16] = &[
        RectU16::new(5, 0, 11, 100),
        RectU16::new(29, 0, 35, 100),
        RectU16::new(53, 0, 59, 100),
        RectU16::new(77, 0, 83, 100),
        RectU16::new(0, 5, 100, 11),
        RectU16::new(0, 29, 100, 35),
        RectU16::new(0, 53, 100, 59),
        RectU16::new(0, 77, 100, 83),
    ];
    /// Rectangles that are empty once clamped to the target.
    const OUTSIDE_REGION: &[RectU16] =
        &[RectU16::new(100, 20, 140, 60), RectU16::new(30, 30, 30, 70)];
    const REGIONS: &[&[RectU16]] = &[
        &[RectU16::new(9, 13, 47, 51)],
        REGION,
        OVERLAPPING_REGION,
        PAN_REGION,
        BARS_REGION,
        OUTSIDE_REGION,
        &[],
    ];

    const TRANSLUCENT: AlphaColor<Srgb> = AlphaColor::from_rgba8(18, 52, 86, 129);
    /// They cross the boundaries of the regions above.
    const CLEAR_RECTS: &[RectU16] = &[RectU16::new(0, 0, 30, 30), RectU16::new(36, 44, 100, 70)];
    const TARGET_INITS: &[TargetInit<'static>] = &[
        TargetInit::SrcOver,
        TargetInit::Clear(ClearSettings::Rects {
            color: TRANSLUCENT,
            rects: CLEAR_RECTS,
        }),
        // A load op when unconfined and drawn when confined, so with colors that both store
        // exactly.
        TargetInit::Clear(ClearSettings::Viewport {
            color: AlphaColor::TRANSPARENT,
        }),
        TargetInit::Clear(ClearSettings::Viewport { color: AQUA }),
    ];

    struct Textures {
        red: TextureId,
        green: TextureId,
        /// A native external texture, if the device supports them.
        nv12: Option<TextureId>,
    }

    impl Textures {
        fn new(ctx: &mut GpuRenderer) -> Self {
            let mut solid = |color: PremulRgba8| {
                let mut pixmap = Pixmap::new(4, 4);
                pixmap.data_mut().fill(color);
                ctx.register_external_texture(Arc::new(pixmap))
            };
            let red = solid(PremulRgba8::from_u8_array([200, 0, 0, 255]));
            let green = solid(PremulRgba8::from_u8_array([0, 100, 0, 160]));
            let nv12 = ctx
                .device()
                .features()
                .contains(wgpu::Features::EXTERNAL_TEXTURE)
                .then(|| {
                    let texture = create_nv12_external_texture(
                        ctx.device(),
                        ctx.queue(),
                        4,
                        2,
                        &CHECKER_Y_PLANE,
                        &CHECKER_UV_PLANE,
                        IDENTITY_MATRIX,
                    );
                    ctx.register_wgpu_external_texture(texture, 4, 2)
                });

            Self { red, green, nv12 }
        }
    }

    fn image(texture: TextureId) -> Image {
        Image {
            image: ImageSource::external_texture(texture, TextureRegion::Full, true),
            sampler: ImageSampler {
                quality: ImageQuality::Low,
                ..ImageSampler::default()
            },
        }
    }

    /// `transform` applies to every draw, clip layer and filter layer.
    fn draw_shapes(ctx: &mut GpuRenderer, textures: &Textures, transform: Affine) {
        // Changes every pixel, so that no region case compares nothing.
        ctx.fill(
            FillDraw::new(
                Rect::new(0.0, 0.0, 100.0, 100.0),
                REBECCA_PURPLE.with_alpha(0.25),
            )
            .with_transform(transform),
        );
        let gradient = Gradient {
            kind: LinearGradientPosition {
                start: Point::new(10.0, 10.0),
                end: Point::new(90.0, 90.0),
            }
            .into(),
            stops: stops_blue_green_red_yellow(),
            ..Default::default()
        };
        ctx.fill(
            FillDraw::new(&Circle::new((50.0, 50.0), 40.5).to_path(0.1), &gradient)
                .with_transform(transform),
        );
        ctx.fill(FillDraw::new(Rect::new(6.0, 60.0, 94.0, 70.0), ORANGE).with_transform(transform));
        ctx.stroke(
            StrokeDraw::new(
                &Circle::new((30.0, 30.0), 20.0).to_path(0.1),
                &Stroke::new(3.0),
                BLUE,
            )
            .with_transform(transform),
        );

        // Alternating textures, so that a pass has several texture runs.
        let mut texture_rects = [
            (textures.red, Rect::new(3.5, 3.5, 27.25, 21.0)),
            (textures.green, Rect::new(20.0, 15.0, 60.0, 35.0)),
            (textures.red, Rect::new(55.25, 5.0, 96.0, 25.5)),
            (textures.green, Rect::new(70.0, 72.0, 98.0, 98.0)),
        ]
        .to_vec();
        if let Some(nv12) = textures.nv12 {
            texture_rects.push((nv12, Rect::new(40.0, 75.0, 72.0, 91.0)));
        }
        for (texture, rect) in texture_rects {
            let paint = Paint::from(image(texture))
                .with_transform(Affine::translate((rect.x0, rect.y0)) * Affine::scale(4.0));
            ctx.fill(FillDraw::new(rect, &paint).with_transform(transform));
        }

        ctx.push_opacity_layer(0.7);
        ctx.fill(
            FillDraw::new(&Circle::new((70.0, 40.0), 18.0).to_path(0.1), LIME)
                .with_transform(transform),
        );
        ctx.pop_layer();
        ctx.push_clip_layer(&Circle::new((25.0, 75.0), 18.5).to_path(0.1), transform);
        ctx.fill(
            FillDraw::new(Rect::new(0.0, 60.0, 50.0, 100.0), ROYAL_BLUE).with_transform(transform),
        );
        ctx.pop_layer();

        // A blur across the edges of the regions, and offsets moving content into them from
        // outside, one of them inside another layer.
        ctx.push_filter_layer(
            Filter::from_primitive(FilterPrimitive::gaussian_blur(3.0, EdgeMode::None)),
            transform,
        );
        ctx.fill(FillDraw::new(Rect::new(42.0, 5.0, 58.0, 95.0), AQUA).with_transform(transform));
        ctx.pop_layer();
        ctx.push_filter_layer(
            Filter::from_primitive(FilterPrimitive::Offset { dx: -60.0, dy: 0.0 }),
            transform,
        );
        ctx.fill(
            FillDraw::new(&Circle::new((95.0, 50.0), 8.0).to_path(0.1), ORANGE)
                .with_transform(transform),
        );
        ctx.pop_layer();
        ctx.push_opacity_layer(0.8);
        ctx.push_filter_layer(
            Filter::from_primitive(FilterPrimitive::Offset { dx: 0.0, dy: -60.0 }),
            transform,
        );
        ctx.fill(FillDraw::new(Rect::new(20.0, 85.0, 40.0, 99.0), BLUE).with_transform(transform));
        ctx.pop_layer();
        ctx.pop_layer();
    }

    /// Layers under a fractional translation.
    fn draw_translated_layers(ctx: &mut GpuRenderer, textures: &Textures) {
        let transform = Affine::translate((17.25, -6.5));
        ctx.push_opacity_layer(0.8);
        draw_shapes(ctx, textures, transform);
        ctx.pop_layer();
        ctx.push_filter_layer(
            Filter::from_primitive(FilterPrimitive::gaussian_blur(2.0, EdgeMode::None)),
            transform,
        );
        ctx.fill(
            FillDraw::new(Rect::new(30.0, 40.0, 70.0, 80.0), REBECCA_PURPLE)
                .with_transform(transform),
        );
        ctx.pop_layer();
    }

    /// A root that is the target of a destructive blend is rendered into a layer first.
    fn draw_root_blend(ctx: &mut GpuRenderer, _: &Textures) {
        ctx.fill(FillDraw::new(Rect::new(8.0, 24.0, 92.0, 76.0), LIME));
        let rect = Rect::new(36.0, 36.0, 64.0, 64.0);
        ctx.push_layer(
            Layer::default()
                .with_clip(&rect.to_path(0.1))
                .with_blend_mode(BlendMode::new(Mix::Normal, Compose::Clear)),
            Affine::IDENTITY,
        );
        ctx.fill(FillDraw::new(rect, LIME));
        ctx.pop_layer();
        ctx.push_blend_layer(BlendMode::new(Mix::Multiply, Compose::SrcOver));
        ctx.fill(FillDraw::new(
            &Circle::new((50.0, 50.0), 45.0).to_path(0.1),
            ORANGE.with_alpha(0.8),
        ));
        ctx.pop_layer();
    }

    fn render(
        ctx: &mut GpuRenderer,
        target_init: TargetInit<'static>,
        region: Option<&'static [RectU16]>,
        draw: impl FnOnce(&mut GpuRenderer),
    ) {
        ctx.reset();
        ctx.set_target_init(target_init);
        ctx.set_region(region);
        draw(ctx);
        ctx.flush();
        ctx.render();
    }

    /// Render the frame whose pixels a confined render must leave untouched.
    fn render_previous_frame(ctx: &mut GpuRenderer) {
        let init = TargetInit::Clear(ClearSettings::Viewport { color: WHITE });
        render(ctx, init, None, |ctx| {
            ctx.fill(FillDraw::new(
                &Circle::new((50.0, 50.0), 30.0).to_path(0.1),
                BLUE.with_alpha(0.8),
            ));
        });
    }

    /// Assert that the pixels of `confined` equal those of `full` inside of `region` and those of
    /// `previous` outside of it.
    ///
    /// Returns whether `full` differs from `previous` outside of the region and, if the region covers
    /// any pixel, inside of it too, so that both comparisons could fail.
    fn assert_confined<T: PartialEq + Debug>(
        case: &str,
        width: u16,
        previous: &[T],
        full: &[T],
        confined: &[T],
        region: &[RectU16],
    ) -> bool {
        let (mut covered, mut changed_inside, mut changed_outside) = (false, false, false);
        for (i, ((got, unconfined), before)) in confined.iter().zip(full).zip(previous).enumerate()
        {
            let (x, y) = (
                (i % usize::from(width)) as u16,
                (i / usize::from(width)) as u16,
            );
            let inside = region.iter().any(|rect| rect.contains(x, y));
            let expected = if inside { unconfined } else { before };
            assert_eq!(got, expected, "{case}: pixel ({x}, {y})");
            covered |= inside;
            if unconfined != before {
                changed_inside |= inside;
                changed_outside |= !inside;
            }
        }
        changed_outside && (changed_inside || !covered)
    }

    fn assert_confined_render_is_exact(
        name: &str,
        size: u16,
        offset: (i32, i32),
        draw: fn(&mut GpuRenderer, &Textures),
        draws_anything: bool,
    ) {
        for use_depth_buffer in [true, false] {
            let mut ctx = GpuRenderer::new_with(
                size,
                size,
                0,
                Level::baseline(),
                RenderMode::OptimizeSpeed,
                use_depth_buffer,
            );
            ctx.lock_gpu_test();
            let textures = Textures::new(&mut ctx);
            ctx.set_offset(offset);
            render_previous_frame(&mut ctx);
            let previous = ctx.snapshot();
            for &target_init in TARGET_INITS {
                render_previous_frame(&mut ctx);
                render(&mut ctx, target_init, None, |ctx| draw(ctx, &textures));
                let full = ctx.snapshot();
                for &region in REGIONS {
                    render_previous_frame(&mut ctx);
                    render(&mut ctx, target_init, Some(region), |ctx| {
                        draw(ctx, &textures);
                    });
                    let confined = ctx.snapshot();
                    let case = format!(
                        "{name}, depth buffer {use_depth_buffer}, {target_init:?}, {region:?}"
                    );
                    let changes = assert_confined(
                        &case,
                        size,
                        previous.data(),
                        full.data(),
                        confined.data(),
                        region,
                    );
                    assert!(
                        changes || !draws_anything,
                        "{case}: the unconfined render must change pixels inside and outside the region"
                    );
                }
            }
        }
    }

    #[test]
    fn region_gpu_exact_shapes() {
        assert_confined_render_is_exact(
            "shapes",
            100,
            (0, 0),
            |ctx, textures| draw_shapes(ctx, textures, Affine::IDENTITY),
            true,
        );
    }

    #[test]
    fn region_gpu_exact_root_blend() {
        assert_confined_render_is_exact("root blend", 100, (0, 0), draw_root_blend, true);
    }

    /// The scene's right and bottom edges lie inside the target, off the tile grid, and the
    /// regions and the blur cross them.
    #[test]
    fn region_gpu_exact_offset() {
        assert_confined_render_is_exact(
            "offset",
            99,
            (-11, -5),
            |ctx, textures| draw_shapes(ctx, textures, Affine::IDENTITY),
            true,
        );
    }

    #[test]
    fn region_gpu_exact_translated_layers() {
        assert_confined_render_is_exact(
            "translated layers",
            100,
            (0, 0),
            draw_translated_layers,
            true,
        );
    }

    /// Without any draws, only the target init is confined.
    #[test]
    fn region_gpu_exact_empty_scene() {
        assert_confined_render_is_exact("empty scene", 100, (0, 0), |_, _| {}, false);
    }

    /// Depth from one partial render must not affect the next one.
    #[test]
    fn region_gpu_successive_partial_renders() {
        const FIRST: &[RectU16] = &[RectU16::new(10, 10, 60, 60)];
        const SECOND: &[RectU16] = &[RectU16::new(40, 40, 90, 90)];
        let init = TargetInit::Clear(ClearSettings::Viewport { color: WHITE });
        // Many opaque draws before the last one, so that the depth values of the two scenes
        // differ.
        let first = |ctx: &mut GpuRenderer| {
            for i in 0..20 {
                let x = f64::from(i) * 4.0;
                ctx.fill(FillDraw::new(Rect::new(x, 0.0, x + 3.0, 100.0), ROYAL_BLUE));
            }
            ctx.fill(FillDraw::new(Rect::new(0.0, 20.0, 100.0, 80.0), ORANGE));
        };
        let second = |ctx: &mut GpuRenderer| {
            ctx.fill(FillDraw::new(Rect::new(0.0, 0.0, 100.0, 100.0), LIME));
        };

        let mut ctx = GpuRenderer::new_with(
            100,
            100,
            0,
            Level::baseline(),
            RenderMode::OptimizeSpeed,
            true,
        );
        render_previous_frame(&mut ctx);
        let previous = ctx.snapshot();
        render(&mut ctx, init, None, first);
        let full_first = ctx.snapshot();
        render(&mut ctx, init, None, second);
        let full_second = ctx.snapshot();
        render_previous_frame(&mut ctx);
        render(&mut ctx, init, Some(FIRST), first);
        render(&mut ctx, init, Some(SECOND), second);
        let confined = ctx.snapshot();

        let mut expected = previous.clone();
        for (target, source) in [(FIRST[0], &full_first), (SECOND[0], &full_second)] {
            for y in target.y0..target.y1 {
                for x in target.x0..target.x1 {
                    let i = usize::from(y) * 100 + usize::from(x);
                    expected.data_mut()[i] = source.data()[i];
                }
            }
        }
        assert_eq!(confined.data(), expected.data());
    }

    /// On a float target, pixels outside of the region keep their exact value, translucent content
    /// inside of it is drawn as without a region, and a confined viewport clear is drawn with the
    /// same value as a rect clear.
    #[test]
    fn region_gpu_float_target() {
        const SIZE: u16 = 32;
        const FLOAT_REGION: &[RectU16] = &[RectU16::new(3, 5, 17, 21), RectU16::new(19, 2, 30, 9)];
        /// A color that 8 bits per channel cannot represent.
        const SEED: AlphaColor<Srgb> = AlphaColor::new([0.123_456, 0.654_321, 0.5, 0.333_333]);
        const DRAW_INITS: &[TargetInit<'static>] = &[
            TargetInit::SrcOver,
            TargetInit::Clear(ClearSettings::Rects {
                color: TRANSLUCENT,
                rects: &[RectU16::new(0, 0, 10, 12), RectU16::new(12, 4, 32, 16)],
            }),
        ];

        // The lock is held only while the test uses the GPU.
        let (previous, rect_clear, confined_clear, draws) = {
            let _gpu_guard = lock_wgpu_tests();
            let (device, queue) = shared_wgpu_device_queue();
            let format = wgpu::TextureFormat::Rgba16Float;
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: SIZE.into(),
                    height: SIZE.into(),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let (mut renderer, mut resources) = vello_gpu::Renderer::new(
                &device,
                &queue,
                &RenderTargetConfig {
                    format,
                    width: SIZE,
                    height: SIZE,
                },
            );
            let mut render = |scene: &Scene,
                              target_init: TargetInit<'static>,
                              region: Option<&'static [RectU16]>| {
                let mut encoder =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                let mut options = RenderOptions::default();
                options.target_init = target_init;
                options.region = region;
                renderer
                    .render(
                        scene,
                        &mut resources,
                        &mut encoder,
                        RenderTarget {
                            view: &view,
                            depth_view: None,
                        },
                        &TextureBindings::new(),
                        options,
                    )
                    .unwrap();
                queue.submit([encoder.finish()]);
            };
            let read = || read_half_floats(&device, &queue, &texture);

            let empty = Scene::new(SIZE, SIZE);
            let mut content = Scene::new(SIZE, SIZE);
            content.push_layer(Layer::default().with_opacity(0.6), Affine::IDENTITY);
            let gradient = Gradient {
                kind: LinearGradientPosition {
                    start: Point::new(0.0, 0.0),
                    end: Point::new(32.0, 32.0),
                }
                .into(),
                stops: stops_blue_green_red_yellow(),
                ..Default::default()
            };
            content.fill(FillDraw::new(Rect::new(0.0, 0.0, 32.0, 32.0), &gradient));
            content.pop_layer();
            content.fill(FillDraw::new(
                &Circle::new((16.0, 16.0), 11.5).to_path(0.1),
                LIME.with_alpha(0.4),
            ));

            let seed = TargetInit::Clear(ClearSettings::Viewport { color: SEED });
            render(&empty, seed, None);
            let previous = read();
            let rect_clear = TargetInit::Clear(ClearSettings::Rects {
                color: TRANSLUCENT,
                rects: FLOAT_REGION,
            });
            render(&empty, rect_clear, None);
            let rect_cleared = read();
            render(&empty, seed, None);
            let viewport_clear = TargetInit::Clear(ClearSettings::Viewport { color: TRANSLUCENT });
            render(&empty, viewport_clear, Some(FLOAT_REGION));
            let confined_cleared = read();
            let draws = DRAW_INITS
                .iter()
                .map(|&target_init| {
                    render(&empty, seed, None);
                    render(&content, target_init, None);
                    let full = read();
                    render(&empty, seed, None);
                    render(&content, target_init, Some(FLOAT_REGION));
                    (target_init, full, read())
                })
                .collect::<Vec<_>>();
            (previous, rect_cleared, confined_cleared, draws)
        };

        assert_ne!(rect_clear, previous);
        assert_eq!(confined_clear, rect_clear);
        for (target_init, full, confined) in draws {
            let case = format!("{target_init:?}");
            let changes = assert_confined(
                &case,
                SIZE,
                previous.as_chunks::<4>().0,
                full.as_chunks::<4>().0,
                confined.as_chunks::<4>().0,
                FLOAT_REGION,
            );
            assert!(
                changes,
                "{case}: the unconfined render must change pixels inside and outside the region"
            );
        }
    }

    /// Read back the channels of an `Rgba16Float` texture as half-float bit patterns.
    fn read_half_floats(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
    ) -> Vec<u16> {
        let row_size = texture.width() * 8;
        let bytes_per_row = row_size.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(bytes_per_row) * u64::from(texture.height()),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
        queue.submit([encoder.finish()]);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();

        let data = buffer.slice(..).get_mapped_range().unwrap();
        data.chunks_exact(bytes_per_row as usize)
            .flat_map(|row| row[..row_size as usize].as_chunks::<2>().0)
            .map(|&c| u16::from_le_bytes(c))
            .collect()
    }
}
