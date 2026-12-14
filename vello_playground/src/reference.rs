// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! The script API reference behind the editor's completions and hover docs.
//!
//! Each item is a signature as a script would write it, in Rust syntax, and one sentence of
//! documentation. Rhai can only list the registered functions with its `metadata` feature, which
//! would add hundreds of kilobytes to the WebAssembly module, so the reference is written out here
//! and a test checks it against the engine's metadata: every documented item must exist, and
//! every registered function must be documented.

use crate::api::CSS_COLORS;

/// The shapes that have the queries in [`SHAPE_QUERIES`].
const SHAPES: &[&str] = &[
    "Rect",
    "RoundedRect",
    "Circle",
    "Ellipse",
    "CircleSegment",
    "BezPath",
];

const SHAPE_QUERIES: &[(&str, &str)] = &[
    (
        "bounding_box() -> Rect",
        "The smallest rectangle that contains the shape.",
    ),
    ("area() -> f64", "The area of the shape."),
    ("perimeter() -> f64", "The length of the shape's outline."),
    (
        "contains(point: Point) -> bool",
        "Whether a point is inside the shape.",
    ),
    ("to_path() -> BezPath", "The shape as a path."),
];

/// The signatures and docs. An item with an empty doc is an overload of the item before it.
///
/// Signatures take these forms:
///
/// - `Type` or `module::path`: a type or module.
/// - `name: Type`: a variable that every frame defines.
/// - `Owner::NAME: Type`: a constant.
/// - `name(params) -> Type` and `Owner::name(params) -> Type`: a function.
/// - `name!(params)`: a macro; a final `args...` parameter takes any number of arguments.
/// - `Type.name(params) -> Type`: a method; the type `any` means any receiver.
/// - `Type.name: Type`: a field.
const ITEMS: &[(&str, &str)] = &[
    // Variables.
    (
        "ctx: RenderContext",
        "The render context that draws the frame.",
    ),
    ("width: f64", "The canvas width in logical pixels."),
    ("height: f64", "The canvas height in logical pixels."),
    (
        "pixel_ratio: f64",
        "The number of physical pixels per logical pixel.",
    ),
    ("time: f64", "Seconds since the scene started."),
    ("frame: i64", "The number of the frame being drawn, from 0."),
    ("mouse: Point", "The pointer position in logical pixels."),
    (
        "mouse_down: bool",
        "Whether a mouse button or a touch is down.",
    ),
    (
        "state: Map",
        "An object map whose contents last from one frame to the next, such as `state.points`. It starts empty, so properties that were never set are `()`, and it is cleared when the code changes or time restarts.",
    ),
    ("PI: f64", "Half a turn in radians, π."),
    ("TAU: f64", "A full turn in radians, 2π."),
    // Types and modules.
    (
        "RenderContext",
        "Vello's render context, which `ctx` is. It keeps no drawing state: each draw describes its shape, paint and transform.",
    ),
    (
        "Point",
        "A point in 2D. Wherever a `Point` is expected, a tuple `(x, y)` works too.",
    ),
    (
        "Vec2",
        "A 2D vector, such as an offset or a size. Wherever a `Vec2` is expected, a tuple `(x, y)` works too.",
    ),
    (
        "Affine",
        "A 2D affine transform. `a * b` applies `b`, then `a`; `a * point` transforms a point, and `a * shape` a shape, into a `BezPath`.",
    ),
    (
        "Rect",
        "An axis-aligned rectangle from `(x0, y0)` to `(x1, y1)`.",
    ),
    ("RoundedRect", "A rectangle with rounded corners."),
    ("Circle", "A circle."),
    ("CircleSegment", "A ring, or a slice of a ring or circle."),
    ("Ellipse", "An ellipse, possibly rotated."),
    ("Line", "A line segment."),
    ("Arc", "An elliptical arc."),
    ("QuadBez", "A quadratic Bézier curve."),
    ("CubicBez", "A cubic Bézier curve."),
    (
        "BezPath",
        "A path of lines and curves, built point by point or parsed from SVG path data.",
    ),
    (
        "Stroke",
        "The width, caps, joins and dashes of stroked outlines.",
    ),
    ("Color", "A color with alpha. The components are in 0..1."),
    (
        "Gradient",
        "A linear, radial or sweep gradient, used as a paint.",
    ),
    (
        "Image",
        "An image from the Resources panel, used as a paint. It is placed with its top-left corner at the origin of the shape's coordinates.",
    ),
    (
        "Font",
        "A font from the Resources panel, or the bundled Roboto.",
    ),
    ("Filter", "A filter that a `Layer` applies to its contents."),
    (
        "BlendMode",
        "A mix and a compose mode, for a `Layer` or a `Paint`.",
    ),
    (
        "Paint",
        "A color, gradient or image with a transform and a blend mode. Wherever a paint is expected, a `Color`, a CSS color string, a `Gradient` or an `Image` works too.",
    ),
    (
        "FillDraw",
        "Describes filling a shape: the shape, the paint, the transform and the fill rule. Draw it with `ctx.fill`.",
    ),
    (
        "StrokeDraw",
        "Describes stroking a shape's outline: the shape, the stroke, the paint and the transform. Draw it with `ctx.stroke`.",
    ),
    (
        "Clip",
        "A clip shape and its fill rule, for `ctx.push_clip` or `Layer.with_clip`. Wherever a `Clip` is expected, a shape works too.",
    ),
    (
        "Layer",
        "A group of draws that is clipped, blended, faded or filtered as a whole. Start one with `ctx.push_layer`.",
    ),
    (
        "BlurredRoundedRect",
        "A rounded rectangle blurred with a standard deviation, which makes a fast shadow.",
    ),
    (
        "BlurredRoundedRectDraw",
        "Describes filling a `BlurredRoundedRect`. Draw it with `ctx.fill_blurred_rounded_rect`.",
    ),
    (
        "GlyphRunBuilder",
        "Draws text in one font, paint and transform. Start one with `ctx.glyph_run`.",
    ),
    ("Cap", "How the ends of stroked lines look."),
    ("Join", "How the corners of stroked lines look."),
    (
        "Fill",
        "The fill rule, which decides what is inside a path that crosses itself.",
    ),
    (
        "Extend",
        "What a gradient or image paints beyond its edges.",
    ),
    (
        "ImageQuality",
        "How an image is filtered when it is scaled.",
    ),
    (
        "Mix",
        "How a layer or paint mixes its colors with the colors below it.",
    ),
    (
        "Compose",
        "How a layer or paint combines with what is below it, as in Porter-Duff compositing.",
    ),
    (
        "css",
        "The CSS named colors, such as `css::REBECCA_PURPLE`.",
    ),
    (
        "palette",
        "`palette::css` is `css`, as in Rust's `peniko::color::palette::css`.",
    ),
    ("palette::css", "The CSS named colors; the same as `css`."),
    (
        "f64",
        "Floating-point numbers, and math constants under `f64::consts`.",
    ),
    (
        "f64::consts",
        "Math constants, as in Rust's `std::f64::consts`.",
    ),
    (
        "std",
        "`std::f64::consts` holds math constants, as in Rust.",
    ),
    ("std::f64", "The same as `f64`."),
    (
        "std::f64::consts",
        "Math constants; the same as `f64::consts`.",
    ),
    // The render context.
    (
        "RenderContext.width: f64",
        "The canvas width in logical pixels.",
    ),
    (
        "RenderContext.height: f64",
        "The canvas height in logical pixels.",
    ),
    (
        "RenderContext.fill(draw: FillDraw)",
        "Fills a shape: `ctx.fill(FillDraw::new(&shape, paint))`.",
    ),
    (
        "RenderContext.stroke(draw: StrokeDraw)",
        "Strokes a shape's outline: `ctx.stroke(StrokeDraw::new(&shape, &stroke, paint))`.",
    ),
    (
        "RenderContext.fill_blurred_rounded_rect(draw: BlurredRoundedRectDraw)",
        "Fills a blurred rounded rectangle, which makes a fast shadow.",
    ),
    (
        "RenderContext.push_layer(layer: Layer, transform: Affine)",
        "Starts a layer, whose clip and filter `transform` applies to. End it with `pop_layer`.",
    ),
    ("RenderContext.pop_layer()", "Ends the innermost layer."),
    (
        "RenderContext.push_clip(clip: Clip | Shape, transform: Affine)",
        "Clips what is drawn after it to a shape, without a layer. End it with `pop_clip`.",
    ),
    (
        "RenderContext.pop_clip()",
        "Ends the innermost clip from `push_clip`.",
    ),
    (
        "RenderContext.glyph_run(font: Font | i64, paint: Paint, transform: Affine) -> GlyphRunBuilder",
        "Starts drawing text in a font, or the font with an ID. Unlike in Rust, it takes no resources or mask.",
    ),
    // Paints and draws.
    (
        "Paint::new(brush: Color | Gradient | Image) -> Paint",
        "Creates a paint with no transform and the normal blend mode.",
    ),
    (
        "Paint::from(brush: Color | Gradient | Image) -> Paint",
        "The same as `Paint::new`.",
    ),
    (
        "Paint.with_transform(transform: Affine) -> Paint",
        "Transforms the gradient or image, before the shape's transform.",
    ),
    (
        "Paint.with_blend_mode(mode: BlendMode | Mix | Compose) -> Paint",
        "Sets how the shape blends with what is below it.",
    ),
    (
        "FillDraw::new(shape: Shape, paint: Paint) -> FillDraw",
        "Describes filling a shape with the identity transform and the non-zero fill rule. Rust takes a `Rect` or a `BezPath`; scripts can pass any shape.",
    ),
    (
        "FillDraw.with_transform(transform: Affine) -> FillDraw",
        "Sets the transform of the shape.",
    ),
    (
        "FillDraw.with_fill_rule(rule: Fill) -> FillDraw",
        "Sets the fill rule: `Fill::NonZero`, the default, or `Fill::EvenOdd`.",
    ),
    (
        "FillDraw.with_aliasing_threshold(threshold: u8) -> FillDraw",
        "Turns off anti-aliasing, painting only pixels whose coverage is at least `threshold` out of 255.",
    ),
    (
        "StrokeDraw::new(shape: Shape, stroke: Stroke, paint: Paint) -> StrokeDraw",
        "Describes stroking a shape's outline with the identity transform.",
    ),
    (
        "StrokeDraw.with_transform(transform: Affine) -> StrokeDraw",
        "Sets the transform of the shape and the stroke.",
    ),
    (
        "StrokeDraw.with_aliasing_threshold(threshold: u8) -> StrokeDraw",
        "Turns off anti-aliasing, painting only pixels whose coverage is at least `threshold` out of 255.",
    ),
    (
        "Clip::new(shape: Shape) -> Clip",
        "Creates a clip with the non-zero fill rule.",
    ),
    (
        "Clip.with_fill_rule(rule: Fill) -> Clip",
        "Sets the fill rule of the clip shape.",
    ),
    (
        "Clip.with_aliasing_threshold(threshold: u8) -> Clip",
        "Turns off anti-aliasing, keeping only pixels whose coverage is at least `threshold` out of 255.",
    ),
    (
        "Layer::default() -> Layer",
        "A layer with no clip, filter or blending, and full opacity.",
    ),
    (
        "Layer.with_clip(clip: Clip | Shape) -> Layer",
        "Clips the layer to a shape.",
    ),
    (
        "Layer.with_blend_mode(mode: BlendMode | Mix | Compose) -> Layer",
        "Sets how the layer blends with what is below it.",
    ),
    (
        "Layer.with_opacity(opacity: f64) -> Layer",
        "Sets the opacity of the layer, in 0..1.",
    ),
    (
        "Layer.with_filter(filter: Filter) -> Layer",
        "Applies a filter, such as a blur, to the layer.",
    ),
    (
        "BlurredRoundedRect::new(rect: Rect, radius: f64, std_dev: f64, color: Color) -> BlurredRoundedRect",
        "Creates a blurred rounded rectangle. Rust builds it as a struct; scripts can't write struct literals.",
    ),
    (
        "BlurredRoundedRectDraw::new(shape: BlurredRoundedRect) -> BlurredRoundedRectDraw",
        "Describes filling the area the blur reaches, with the identity transform.",
    ),
    (
        "BlurredRoundedRectDraw.with_path(path: Shape) -> BlurredRoundedRectDraw",
        "Fills a shape with the blur's coverage instead of the area it reaches.",
    ),
    (
        "BlurredRoundedRectDraw.with_fill_rule(rule: Fill) -> BlurredRoundedRectDraw",
        "Sets the fill rule of the path.",
    ),
    (
        "BlurredRoundedRectDraw.with_inverted(inverted: bool) -> BlurredRoundedRectDraw",
        "Applies the inverse of the blur's coverage, as for an inset shadow.",
    ),
    (
        "BlurredRoundedRectDraw.with_blend_mode(mode: BlendMode | Mix | Compose) -> BlurredRoundedRectDraw",
        "Sets how the shadow blends with what is below it.",
    ),
    (
        "BlurredRoundedRectDraw.with_transform(transform: Affine) -> BlurredRoundedRectDraw",
        "Sets the transform of the rectangle and the path.",
    ),
    (
        "GlyphRunBuilder.font_size(size: f64) -> GlyphRunBuilder",
        "Sets the font size, 16 by default.",
    ),
    (
        "GlyphRunBuilder.hint(hint: bool) -> GlyphRunBuilder",
        "Sets whether glyph outlines are hinted, which they are by default.",
    ),
    (
        "GlyphRunBuilder.fill_text(text: &str, origin: Point)",
        "Fills text, starting the first line's baseline at `origin`. Rust takes positioned glyphs instead; the playground lays out the text, without shaping.",
    ),
    (
        "GlyphRunBuilder.stroke_text(stroke: Stroke, text: &str, origin: Point)",
        "Strokes the outlines of text, starting the first line's baseline at `origin`.",
    ),
    // Points and vectors.
    ("Point::new(x: f64, y: f64) -> Point", "Creates a point."),
    ("Point::ORIGIN: Point", "The point (0, 0)."),
    ("Point::ZERO: Point", "The point (0, 0)."),
    ("Point.x: f64", "The x coordinate."),
    ("Point.y: f64", "The y coordinate."),
    (
        "Point.distance(other: Point) -> f64",
        "The distance to another point.",
    ),
    (
        "Point.midpoint(other: Point) -> Point",
        "The point halfway to another point.",
    ),
    (
        "Point.lerp(other: Point, t: f64) -> Point",
        "Interpolates toward another point: `t` = 0 gives this point and 1 gives `other`.",
    ),
    (
        "Point.to_vec2() -> Vec2",
        "The vector from the origin to this point.",
    ),
    ("Vec2::new(x: f64, y: f64) -> Vec2", "Creates a vector."),
    ("Vec2::ZERO: Vec2", "The vector (0, 0)."),
    (
        "Vec2::from_angle(angle: f64) -> Vec2",
        "The unit vector at an angle in radians from the x axis.",
    ),
    ("Vec2.x: f64", "The x component."),
    ("Vec2.y: f64", "The y component."),
    ("Vec2.length() -> f64", "The length of the vector."),
    ("Vec2.normalize() -> Vec2", "The vector scaled to length 1."),
    (
        "Vec2.angle() -> f64",
        "The angle of the vector in radians from the x axis.",
    ),
    (
        "Vec2.to_point() -> Point",
        "The point at this offset from the origin.",
    ),
    ("Vec2.dot(other: Vec2) -> f64", "The dot product."),
    (
        "Vec2.cross(other: Vec2) -> f64",
        "The cross product: positive when `other` is clockwise from this vector on screen.",
    ),
    // Transforms.
    (
        "Affine::new(coeffs: [f64; 6]) -> Affine",
        "A transform from its coefficients `[a, b, c, d, e, f]`, which map (x, y) to (ax + cy + e, bx + dy + f).",
    ),
    (
        "Affine::IDENTITY: Affine",
        "The transform that changes nothing.",
    ),
    ("Affine::FLIP_X: Affine", "Negates x coordinates."),
    ("Affine::FLIP_Y: Affine", "Negates y coordinates."),
    (
        "Affine::translate(offset: Vec2) -> Affine",
        "Moves by an offset.",
    ),
    ("Affine::translate(x: f64, y: f64) -> Affine", ""),
    (
        "Affine::rotate(angle: f64) -> Affine",
        "Rotates about the origin by an angle in radians; positive angles turn clockwise on screen.",
    ),
    (
        "Affine::rotate_about(angle: f64, center: Point) -> Affine",
        "Rotates about a point by an angle in radians.",
    ),
    (
        "Affine::scale(s: f64) -> Affine",
        "Scales about the origin, by `s` in both directions or by `sx` and `sy`.",
    ),
    ("Affine::scale(sx: f64, sy: f64) -> Affine", ""),
    (
        "Affine::scale_non_uniform(sx: f64, sy: f64) -> Affine",
        "Scales about the origin by `sx` horizontally and `sy` vertically.",
    ),
    (
        "Affine::scale_about(s: f64, center: Point) -> Affine",
        "Scales about a point.",
    ),
    (
        "Affine::skew(kx: f64, ky: f64) -> Affine",
        "Skews, adding `kx * y` to x and `ky * x` to y.",
    ),
    (
        "Affine.then_translate(offset: Vec2) -> Affine",
        "This transform followed by a translation.",
    ),
    ("Affine.then_translate(x: f64, y: f64) -> Affine", ""),
    (
        "Affine.then_rotate(angle: f64) -> Affine",
        "This transform followed by a rotation about the origin.",
    ),
    (
        "Affine.then_scale(s: f64) -> Affine",
        "This transform followed by a scale about the origin.",
    ),
    (
        "Affine.pre_translate(offset: Vec2) -> Affine",
        "A translation followed by this transform.",
    ),
    (
        "Affine.pre_rotate(angle: f64) -> Affine",
        "A rotation about the origin followed by this transform.",
    ),
    (
        "Affine.pre_scale(s: f64) -> Affine",
        "A scale about the origin followed by this transform.",
    ),
    (
        "Affine.inverse() -> Affine",
        "The transform that undoes this one.",
    ),
    (
        "Affine.determinant() -> f64",
        "The determinant, the factor by which the transform scales areas.",
    ),
    (
        "Affine.translation() -> Vec2",
        "The translation part of the transform.",
    ),
    (
        "Affine.as_coeffs() -> [f64; 6]",
        "The coefficients `[a, b, c, d, e, f]`.",
    ),
    // Shapes.
    (
        "Rect::new(x0: f64, y0: f64, x1: f64, y1: f64) -> Rect",
        "A rectangle from its left, top, right and bottom edges.",
    ),
    ("Rect::ZERO: Rect", "The empty rectangle at the origin."),
    (
        "Rect::from_points(p0: Point, p1: Point) -> Rect",
        "The rectangle with two opposite corners.",
    ),
    (
        "Rect::from_origin_size(origin: Point, size: Vec2) -> Rect",
        "A rectangle from its top-left corner and size.",
    ),
    (
        "Rect::from_center_size(center: Point, size: Vec2) -> Rect",
        "A rectangle from its center and size.",
    ),
    ("Rect.x0: f64", "The left edge."),
    ("Rect.y0: f64", "The top edge."),
    ("Rect.x1: f64", "The right edge."),
    ("Rect.y1: f64", "The bottom edge."),
    ("Rect.width: f64", "The width."),
    ("Rect.height: f64", "The height."),
    ("Rect.width() -> f64", "The width."),
    ("Rect.height() -> f64", "The height."),
    ("Rect.center() -> Point", "The center."),
    ("Rect.origin() -> Point", "The top-left corner."),
    (
        "Rect.inset(amount: f64) -> Rect",
        "Moves every edge outward by `amount`, or inward when it is negative.",
    ),
    (
        "Rect.inflate(width: f64, height: f64) -> Rect",
        "Moves the left and right edges outward by `width`, and the top and bottom by `height`.",
    ),
    (
        "Rect.union(other: Rect) -> Rect",
        "The smallest rectangle that contains both.",
    ),
    (
        "Rect.intersect(other: Rect) -> Rect",
        "The overlap of both rectangles.",
    ),
    (
        "Rect.to_rounded_rect(radius: f64 | [f64; 4]) -> RoundedRect",
        "Rounds the corners by one radius, or by four in the order top-left, top-right, bottom-right, bottom-left.",
    ),
    (
        "Rect.abs() -> Rect",
        "The same rectangle with x0 <= x1 and y0 <= y1.",
    ),
    (
        "RoundedRect::new(x0: f64, y0: f64, x1: f64, y1: f64, radius: f64 | [f64; 4]) -> RoundedRect",
        "A rectangle from its edges, with corners rounded by one radius or four.",
    ),
    (
        "RoundedRect::from_rect(rect: Rect, radius: f64 | [f64; 4]) -> RoundedRect",
        "Rounds the corners of a rectangle.",
    ),
    (
        "RoundedRect.rect() -> Rect",
        "The rectangle without rounded corners.",
    ),
    (
        "Circle::new(center: Point, radius: f64) -> Circle",
        "A circle from its center and radius.",
    ),
    ("Circle::new(x: f64, y: f64, radius: f64) -> Circle", ""),
    ("Circle.center: Point", "The center."),
    ("Circle.radius: f64", "The radius."),
    (
        "Circle.segment(inner_radius: f64, start_angle: f64, sweep_angle: f64) -> CircleSegment",
        "A slice of this circle with a hole of `inner_radius`, with angles in radians.",
    ),
    (
        "CircleSegment::new(center: Point, outer_radius: f64, inner_radius: f64, start_angle: f64, sweep_angle: f64) -> CircleSegment",
        "A slice of a ring; angles are in radians, and an inner radius of 0 gives a pie slice.",
    ),
    (
        "Ellipse::new(center: Point, radii: Vec2, rotation: f64) -> Ellipse",
        "An ellipse from its center, its x and y radii, and a rotation in radians.",
    ),
    (
        "Ellipse::new(cx: f64, cy: f64, rx: f64, ry: f64) -> Ellipse",
        "",
    ),
    (
        "Ellipse::from_rect(rect: Rect) -> Ellipse",
        "The ellipse that fills a rectangle.",
    ),
    (
        "Line::new(p0: Point, p1: Point) -> Line",
        "A line segment between two points.",
    ),
    ("Line::new(x0: f64, y0: f64, x1: f64, y1: f64) -> Line", ""),
    ("Line.p0: Point", "The start point."),
    ("Line.p1: Point", "The end point."),
    ("Line.length() -> f64", "The length."),
    (
        "Arc::new(center: Point, radii: Vec2, start_angle: f64, sweep_angle: f64, rotation: f64) -> Arc",
        "An arc of an ellipse; angles are in radians.",
    ),
    (
        "Arc::new(center: Point, radius: f64, start_angle: f64, sweep_angle: f64) -> Arc",
        "An arc of a circle; angles are in radians.",
    ),
    (
        "QuadBez::new(p0: Point, p1: Point, p2: Point) -> QuadBez",
        "A quadratic Bézier curve from `p0` to `p2` with control point `p1`.",
    ),
    (
        "CubicBez::new(p0: Point, p1: Point, p2: Point, p3: Point) -> CubicBez",
        "A cubic Bézier curve from `p0` to `p3` with control points `p1` and `p2`.",
    ),
    ("BezPath::new() -> BezPath", "An empty path."),
    (
        "BezPath::from_svg(data: &str) -> BezPath",
        "Parses SVG path data, such as `\"M 0 0 L 10 0 Z\"`.",
    ),
    (
        "BezPath.move_to(point: Point)",
        "Starts a new subpath at a point.",
    ),
    ("BezPath.move_to(x: f64, y: f64)", ""),
    ("BezPath.line_to(point: Point)", "Adds a line to a point."),
    ("BezPath.line_to(x: f64, y: f64)", ""),
    (
        "BezPath.quad_to(p1: Point, p2: Point)",
        "Adds a quadratic Bézier curve to `p2` with control point `p1`.",
    ),
    ("BezPath.quad_to(x1: f64, y1: f64, x2: f64, y2: f64)", ""),
    (
        "BezPath.curve_to(p1: Point, p2: Point, p3: Point)",
        "Adds a cubic Bézier curve to `p3` with control points `p1` and `p2`.",
    ),
    (
        "BezPath.curve_to(x1: f64, y1: f64, x2: f64, y2: f64, x3: f64, y3: f64)",
        "",
    ),
    (
        "BezPath.close_path()",
        "Closes the current subpath with a line to its start.",
    ),
    (
        "BezPath.is_empty() -> bool",
        "Whether the path has no elements.",
    ),
    (
        "BezPath.len() -> i64",
        "The number of elements: moves, lines, curves and closes.",
    ),
    ("BezPath.to_svg() -> String", "The path as SVG path data."),
    (
        "BezPath.apply_affine(transform: Affine)",
        "Transforms the path in place.",
    ),
    (
        "BezPath.extend(shape: Shape)",
        "Appends the elements of another shape.",
    ),
    // Strokes.
    (
        "Stroke::new(width: f64) -> Stroke",
        "A stroke of a width, with butt caps and miter joins.",
    ),
    ("Stroke.width: f64", "The width."),
    (
        "Stroke.with_caps(cap: Cap) -> Stroke",
        "Sets both caps: `Cap::Butt`, `Cap::Square` or `Cap::Round`.",
    ),
    (
        "Stroke.with_start_cap(cap: Cap) -> Stroke",
        "Sets the cap at the start of each line.",
    ),
    (
        "Stroke.with_end_cap(cap: Cap) -> Stroke",
        "Sets the cap at the end of each line.",
    ),
    (
        "Stroke.with_join(join: Join) -> Stroke",
        "Sets the joins: `Join::Miter`, `Join::Bevel` or `Join::Round`.",
    ),
    (
        "Stroke.with_miter_limit(limit: f64) -> Stroke",
        "Sets the ratio of miter length to width beyond which miter joins are beveled.",
    ),
    (
        "Stroke.with_dashes(offset: f64, pattern: [f64]) -> Stroke",
        "Dashes the stroke with alternating dash and gap lengths, starting `offset` into the pattern.",
    ),
    ("Cap::Butt: Cap", "Lines end flat at their end points."),
    (
        "Cap::Square: Cap",
        "Lines end flat, half the width past their end points.",
    ),
    ("Cap::Round: Cap", "Lines end in a half circle."),
    (
        "Join::Miter: Join",
        "Corners are sharp, up to the miter limit.",
    ),
    ("Join::Bevel: Join", "Corners are cut off."),
    ("Join::Round: Join", "Corners are rounded."),
    (
        "Fill::NonZero: Fill",
        "A point is inside when the path winds around it a nonzero number of times.",
    ),
    (
        "Fill::EvenOdd: Fill",
        "A point is inside when a ray from it crosses the path an odd number of times.",
    ),
    // Colors and paints.
    (
        "Color::new(components: [f64; 4]) -> Color",
        "A color from red, green, blue and alpha in 0..1.",
    ),
    (
        "Color::from_rgb8(r: i64, g: i64, b: i64) -> Color",
        "An opaque color from red, green and blue in 0..=255.",
    ),
    (
        "Color::from_rgba8(r: i64, g: i64, b: i64, a: i64) -> Color",
        "A color from red, green, blue and alpha in 0..=255.",
    ),
    (
        "Color::parse(css: &str) -> Color",
        "Parses a CSS color, such as `\"#2ec4b6\"`, `\"rgb(255 0 0)\"` or `\"teal\"`.",
    ),
    (
        "Color::hsl(hue: f64, saturation: f64, lightness: f64) -> Color",
        "A color from a hue in degrees, and saturation and lightness in 0..1.",
    ),
    (
        "Color::hsla(hue: f64, saturation: f64, lightness: f64, alpha: f64) -> Color",
        "A color from a hue in degrees, and saturation, lightness and alpha in 0..1.",
    ),
    (
        "Color::oklch(lightness: f64, chroma: f64, hue: f64) -> Color",
        "A color in Oklch: lightness in 0..1, chroma around 0..0.4, and a hue in degrees.",
    ),
    ("Color.r: f64", "The red component, in 0..1."),
    ("Color.g: f64", "The green component, in 0..1."),
    ("Color.b: f64", "The blue component, in 0..1."),
    ("Color.a: f64", "The alpha, in 0..1."),
    (
        "Color.with_alpha(alpha: f64) -> Color",
        "The color with another alpha.",
    ),
    (
        "Color.multiply_alpha(factor: f64) -> Color",
        "The color with its alpha multiplied by a factor.",
    ),
    (
        "Color.lerp(other: Color, t: f64) -> Color",
        "Interpolates toward another color: `t` = 0 gives this color and 1 gives `other`.",
    ),
    (
        "Color.lighten(amount: f64) -> Color",
        "The color with its HSL lightness raised by `amount` in 0..1.",
    ),
    (
        "Color.darken(amount: f64) -> Color",
        "The color with its HSL lightness lowered by `amount` in 0..1.",
    ),
    (
        "Color.to_rgba8() -> [i64; 4]",
        "The red, green, blue and alpha components in 0..=255.",
    ),
    (
        "Gradient::new_linear(start: Point, end: Point) -> Gradient",
        "A gradient along a line.",
    ),
    (
        "Gradient::new_radial(center: Point, radius: f64) -> Gradient",
        "A gradient outward from a center.",
    ),
    (
        "Gradient::new_two_point_radial(start_center: Point, start_radius: f64, end_center: Point, end_radius: f64) -> Gradient",
        "A gradient between two circles.",
    ),
    (
        "Gradient::new_sweep(center: Point, start_angle: f64, end_angle: f64) -> Gradient",
        "A gradient around a center, between two angles in radians.",
    ),
    (
        "Gradient.with_stops(stops: [Color] | [[f64, Color]]) -> Gradient",
        "Sets the stops: colors spaced evenly, or `[offset, color]` pairs with offsets in 0..1.",
    ),
    (
        "Gradient.with_extend(extend: Extend) -> Gradient",
        "Sets what the gradient paints beyond its ends.",
    ),
    (
        "Gradient.with_alpha(alpha: f64) -> Gradient",
        "The gradient with every stop's alpha multiplied by `alpha`.",
    ),
    (
        "Extend::Pad: Extend",
        "Beyond the edges, the edge colors continue.",
    ),
    (
        "Extend::Repeat: Extend",
        "Beyond the edges, the gradient or image repeats.",
    ),
    (
        "Extend::Reflect: Extend",
        "Beyond the edges, the gradient or image repeats, mirrored every other time.",
    ),
    (
        "Image::new(id: i64) -> Image",
        "The image with an ID from the Resources panel. Image 0 is bundled.",
    ),
    ("Image.id: i64", "The image's ID."),
    ("Image.width: f64", "The width in pixels."),
    ("Image.height: f64", "The height in pixels."),
    (
        "Image.with_extend(extend: Extend) -> Image",
        "Sets what the image paints beyond its edges, as a paint.",
    ),
    (
        "Image.with_x_extend(extend: Extend) -> Image",
        "Sets what the image paints beyond its left and right edges.",
    ),
    (
        "Image.with_y_extend(extend: Extend) -> Image",
        "Sets what the image paints beyond its top and bottom edges.",
    ),
    (
        "Image.with_quality(quality: ImageQuality) -> Image",
        "Sets how the image is filtered when scaled.",
    ),
    (
        "Image.with_alpha(alpha: f64) -> Image",
        "The image with an opacity in 0..1.",
    ),
    (
        "ImageQuality::Low: ImageQuality",
        "Nearest-neighbor filtering, for crisp pixels.",
    ),
    ("ImageQuality::Medium: ImageQuality", "Bilinear filtering."),
    (
        "ImageQuality::High: ImageQuality",
        "Bicubic filtering, the default.",
    ),
    // Text.
    (
        "Font::new(id: i64) -> Font",
        "The font with an ID from the Resources panel.",
    ),
    ("Font::default() -> Font", "The bundled font, Roboto."),
    (
        "Font.id: i64",
        "The font's ID, or `()` for the bundled font.",
    ),
    (
        "Font.name: String",
        "The font's full name, such as \"Roboto\".",
    ),
    (
        "Font.ascent(size: f64) -> f64",
        "How far the font rises above the baseline at a size.",
    ),
    (
        "Font.descent(size: f64) -> f64",
        "How far the font reaches below the baseline at a size, as a positive number.",
    ),
    (
        "Font.line_height(size: f64) -> f64",
        "The distance between baselines at a size.",
    ),
    (
        "measure_text(text: &str, size: f64) -> f64",
        "The width of the widest line of text, in Roboto or in a font or font ID.",
    ),
    (
        "measure_text(text: &str, size: f64, font: Font | i64) -> f64",
        "",
    ),
    // Filters and blending.
    (
        "Filter::blur(std_dev: f64) -> Filter",
        "A Gaussian blur with a standard deviation, or one for each direction.",
    ),
    ("Filter::blur(std_dev_x: f64, std_dev_y: f64) -> Filter", ""),
    (
        "Filter::drop_shadow(dx: f64, dy: f64, std_dev: f64, color: Color) -> Filter",
        "A shadow offset by `(dx, dy)` and blurred with a standard deviation.",
    ),
    (
        "BlendMode::new(mix: Mix, compose: Compose) -> BlendMode",
        "A blend mode from a mix and a compose mode.",
    ),
    (
        "Mix::Normal: Mix",
        "The layer's colors replace the colors below.",
    ),
    (
        "Mix::Multiply: Mix",
        "Multiplies the colors, which darkens.",
    ),
    (
        "Mix::Screen: Mix",
        "Inverts, multiplies and inverts the colors, which lightens.",
    ),
    (
        "Mix::Overlay: Mix",
        "Multiplies dark colors below and screens light ones.",
    ),
    ("Mix::Darken: Mix", "Keeps the darker of each component."),
    ("Mix::Lighten: Mix", "Keeps the lighter of each component."),
    (
        "Mix::ColorDodge: Mix",
        "Brightens the colors below to reflect the layer.",
    ),
    (
        "Mix::ColorBurn: Mix",
        "Darkens the colors below to reflect the layer.",
    ),
    (
        "Mix::HardLight: Mix",
        "Multiplies or screens, depending on the layer's colors.",
    ),
    (
        "Mix::SoftLight: Mix",
        "Darkens or lightens, depending on the layer's colors.",
    ),
    (
        "Mix::Difference: Mix",
        "Subtracts the darker color from the lighter one.",
    ),
    (
        "Mix::Exclusion: Mix",
        "Like `Difference`, with lower contrast.",
    ),
    (
        "Mix::Hue: Mix",
        "The layer's hue with the saturation and luminosity below.",
    ),
    (
        "Mix::Saturation: Mix",
        "The layer's saturation with the hue and luminosity below.",
    ),
    (
        "Mix::Color: Mix",
        "The layer's hue and saturation with the luminosity below.",
    ),
    (
        "Mix::Luminosity: Mix",
        "The layer's luminosity with the hue and saturation below.",
    ),
    ("Compose::Clear: Compose", "Clears what is below the layer."),
    ("Compose::Copy: Compose", "Only the layer remains."),
    (
        "Compose::Dest: Compose",
        "Only what is below the layer remains.",
    ),
    (
        "Compose::SrcOver: Compose",
        "The layer goes over what is below it, the default.",
    ),
    (
        "Compose::DestOver: Compose",
        "The layer goes under what is below it.",
    ),
    (
        "Compose::SrcIn: Compose",
        "The layer, where what is below it is opaque.",
    ),
    (
        "Compose::DestIn: Compose",
        "What is below the layer, where the layer is opaque.",
    ),
    (
        "Compose::SrcOut: Compose",
        "The layer, where what is below it is transparent.",
    ),
    (
        "Compose::DestOut: Compose",
        "What is below the layer, where the layer is transparent.",
    ),
    (
        "Compose::SrcAtop: Compose",
        "The layer over what is below it, only where that is opaque.",
    ),
    (
        "Compose::DestAtop: Compose",
        "What is below the layer over it, only where the layer is opaque.",
    ),
    (
        "Compose::Xor: Compose",
        "The layer and what is below it, where they do not overlap.",
    ),
    (
        "Compose::Plus: Compose",
        "Adds the layer's colors to the colors below.",
    ),
    (
        "Compose::PlusLighter: Compose",
        "Adds the colors, clamped to 1.",
    ),
    // Math.
    ("f64::consts::PI: f64", "Half a turn in radians, π."),
    ("f64::consts::TAU: f64", "A full turn in radians, 2π."),
    ("f64::consts::E: f64", "Euler's number, e."),
    ("f64::consts::SQRT_2: f64", "The square root of 2."),
    (
        "f64::consts::FRAC_PI_2: f64",
        "A quarter turn in radians, π/2.",
    ),
    (
        "f64::consts::FRAC_PI_4: f64",
        "An eighth of a turn in radians, π/4.",
    ),
    ("f64::INFINITY: f64", "Positive infinity."),
    (
        "f64::EPSILON: f64",
        "The difference between 1.0 and the next larger float.",
    ),
    ("f64.abs() -> f64", "The absolute value."),
    (
        "f64.floor() -> f64",
        "The largest integer less than or equal to the number.",
    ),
    (
        "f64.ceil() -> f64",
        "The smallest integer greater than or equal to the number.",
    ),
    (
        "f64.round() -> f64",
        "The nearest integer, rounding half-way cases away from zero.",
    ),
    ("f64.trunc() -> f64", "The integer part."),
    ("f64.fract() -> f64", "The fractional part."),
    ("f64.sqrt() -> f64", "The square root."),
    ("f64.cbrt() -> f64", "The cube root."),
    (
        "f64.powf(exponent: f64) -> f64",
        "Raises the number to a power.",
    ),
    (
        "f64.powi(exponent: i64) -> f64",
        "Raises the number to an integer power.",
    ),
    ("f64.exp() -> f64", "e to the power of the number."),
    ("f64.ln() -> f64", "The natural logarithm."),
    ("f64.log2() -> f64", "The base-2 logarithm."),
    ("f64.log10() -> f64", "The base-10 logarithm."),
    ("f64.sin() -> f64", "The sine of an angle in radians."),
    ("f64.cos() -> f64", "The cosine of an angle in radians."),
    ("f64.tan() -> f64", "The tangent of an angle in radians."),
    ("f64.asin() -> f64", "The arcsine, in radians."),
    ("f64.acos() -> f64", "The arccosine, in radians."),
    ("f64.atan() -> f64", "The arctangent, in radians."),
    (
        "f64.atan2(x: f64) -> f64",
        "The angle in radians of the point (x, y), where the number is y.",
    ),
    (
        "f64.hypot(other: f64) -> f64",
        "The length of the hypotenuse of a right triangle with these two sides.",
    ),
    (
        "f64.min(other: f64) -> f64",
        "The smaller of the two numbers.",
    ),
    (
        "f64.max(other: f64) -> f64",
        "The larger of the two numbers.",
    ),
    (
        "f64.clamp(min: f64, max: f64) -> f64",
        "The number limited to the range `min..=max`.",
    ),
    (
        "f64.signum() -> f64",
        "1 for positive numbers, -1 for negative ones.",
    ),
    (
        "f64.rem_euclid(divisor: f64) -> f64",
        "The remainder of a division, which is never negative.",
    ),
    ("f64.to_radians() -> f64", "Converts degrees to radians."),
    ("f64.to_degrees() -> f64", "Converts radians to degrees."),
    ("f64.is_nan() -> bool", "Whether the number is NaN."),
    (
        "f64.is_finite() -> bool",
        "Whether the number is neither infinite nor NaN.",
    ),
    ("i64.abs() -> i64", "The absolute value."),
    (
        "i64.min(other: i64) -> i64",
        "The smaller of the two numbers.",
    ),
    (
        "i64.max(other: i64) -> i64",
        "The larger of the two numbers.",
    ),
    (
        "i64.clamp(min: i64, max: i64) -> i64",
        "The number limited to the range `min..=max`.",
    ),
    (
        "i64.signum() -> i64",
        "1 for positive numbers, -1 for negative ones, and 0 for 0.",
    ),
    (
        "i64.rem_euclid(divisor: i64) -> i64",
        "The remainder of a division, which is never negative.",
    ),
    ("i64.is_even() -> bool", "Whether the number is even."),
    ("i64.is_odd() -> bool", "Whether the number is odd."),
    (
        "lerp(a: f64, b: f64, t: f64) -> f64",
        "Interpolates from `a` to `b`: `t` = 0 gives `a` and 1 gives `b`.",
    ),
    (
        "smoothstep(edge0: f64, edge1: f64, x: f64) -> f64",
        "0 below `edge0`, 1 above `edge1`, and a smooth curve between them.",
    ),
    (
        "rand(seed: f64) -> f64",
        "A pseudo-random number in 0..1. The same seed always gives the same number.",
    ),
    (
        "noise(x: f64) -> f64",
        "Smooth value noise in 0..1, in one or two dimensions.",
    ),
    ("noise(x: f64, y: f64) -> f64", ""),
    // Collections and strings.
    ("Array.len() -> i64", "The number of elements."),
    (
        "Array.is_empty() -> bool",
        "Whether the array has no elements.",
    ),
    ("Array.push(value: any)", "Appends an element."),
    (
        "Array.pop() -> any",
        "Removes and returns the last element, or `()` if there is none.",
    ),
    (
        "Array.insert(index: i64, value: any)",
        "Inserts an element at an index.",
    ),
    (
        "Array.remove(index: i64) -> any",
        "Removes and returns the element at an index.",
    ),
    ("Array.clear()", "Removes every element."),
    (
        "Array.contains(value: any) -> bool",
        "Whether an element equals `value`.",
    ),
    ("Array.reverse()", "Reverses the array in place."),
    ("Array.sort()", "Sorts the array in place."),
    (
        "Array.map(f: Fn) -> Array",
        "An array of `f(element)` for each element, as in `a.map(|x| x * 2)`.",
    ),
    (
        "Array.filter(f: Fn) -> Array",
        "The elements for which `f(element)` is true.",
    ),
    (
        "Array.reduce(f: Fn, initial: any) -> any",
        "Combines the elements with `f(accumulator, element)`, starting from `initial`.",
    ),
    (
        "Array.iter() -> Array",
        "The array itself, so that Rust's `for x in a.iter()` works.",
    ),
    (
        "Array.into_iter() -> Array",
        "The array itself, so that Rust's `for x in a.into_iter()` works.",
    ),
    ("Array.rev() -> Array", "The elements in reverse order."),
    (
        "Range.iter() -> Range",
        "The range itself, so that Rust's `(0..n).iter()` works.",
    ),
    (
        "Range.rev() -> Array",
        "The numbers in the range, in reverse order.",
    ),
    (
        "Range.step_by(step: i64) -> Array",
        "Every `step`-th number in the range, starting with the first.",
    ),
    ("String.len() -> i64", "The number of characters."),
    (
        "String.is_empty() -> bool",
        "Whether the string has no characters.",
    ),
    (
        "String.contains(text: &str) -> bool",
        "Whether the string contains some text.",
    ),
    (
        "String.starts_with(text: &str) -> bool",
        "Whether the string starts with some text.",
    ),
    (
        "String.ends_with(text: &str) -> bool",
        "Whether the string ends with some text.",
    ),
    ("String.to_upper() -> String", "The string in upper case."),
    ("String.to_lower() -> String", "The string in lower case."),
    (
        "String.trim()",
        "Removes white space from both ends in place.",
    ),
    (
        "String.split(separator: &str) -> [String]",
        "The parts of the string between separators.",
    ),
    ("String.chars() -> [char]", "The characters of the string."),
    (
        "String.parse_float() -> f64",
        "Parses the string as a number.",
    ),
    (
        "any.clone() -> any",
        "A copy of the value. Assignment already copies, so this is never needed.",
    ),
    // Output.
    (
        "println!(format: &str, args...)",
        "Prints a line to the console under the canvas. `{}`, `{:?}` and `{:.2}` work as in Rust.",
    ),
    (
        "print!(format: &str, args...)",
        "Prints to the console under the canvas.",
    ),
    (
        "eprintln!(format: &str, args...)",
        "Prints a line to the console under the canvas, marked as an error.",
    ),
    (
        "eprint!(format: &str, args...)",
        "Prints to the console under the canvas, marked as an error.",
    ),
    (
        "format!(format: &str, args...) -> String",
        "Formats a string, as `println!` does.",
    ),
    (
        "dbg!(value: any) -> any",
        "Prints a value with its debug format, and returns it.",
    ),
    (
        "assert!(condition: bool)",
        "Stops the script with an error if the condition is false.",
    ),
    ("assert!(condition: bool, message: &str)", ""),
    ("panic!(message: &str)", "Stops the script with an error."),
];

/// What a reference item is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Type,
    Variable,
    Constant,
    Function,
    Macro,
    Method,
    Field,
}

#[cfg(target_arch = "wasm32")]
impl Kind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Type => "type",
            Self::Variable => "variable",
            Self::Constant => "constant",
            Self::Function => "function",
            Self::Macro => "macro",
            Self::Method => "method",
            Self::Field => "field",
        }
    }
}

/// One documented item of the script API.
#[derive(Clone, Debug)]
pub(crate) struct Item {
    pub(crate) kind: Kind,
    /// The receiver type of a method or field, the module of a constant, type or function, or an
    /// empty string for variables and functions outside any module.
    pub(crate) owner: String,
    pub(crate) name: String,
    /// The signature as written in the reference.
    pub(crate) signature: String,
    /// The number of parameters, not counting the receiver or a final `args...`.
    pub(crate) arity: usize,
    /// Whether the last parameter is `args...`, which takes any number of arguments.
    pub(crate) variadic: bool,
    /// The type after `->` or `:`, if any.
    pub(crate) returns: Option<String>,
    /// One sentence; empty for an overload of the item before it.
    pub(crate) doc: String,
}

/// Returns every item of the reference, in the order of the table, with the CSS colors and the
/// shape queries expanded.
pub(crate) fn items() -> Vec<Item> {
    let mut items: Vec<Item> = ITEMS
        .iter()
        .map(|&(signature, doc)| parse(signature, doc))
        .collect();
    for shape in SHAPES {
        for (signature, doc) in SHAPE_QUERIES {
            items.push(parse(&format!("{shape}.{signature}"), doc));
        }
    }
    for name in CSS_COLORS.split_whitespace() {
        let css_name = name.replace('_', "").to_lowercase();
        let doc = format!("The CSS color `{css_name}`.");
        items.push(parse(&format!("css::{name}: Color"), &doc));
        items.push(parse(&format!("palette::css::{name}: Color"), &doc));
    }
    items
}

/// Parses a signature in one of the forms that [`ITEMS`] lists.
///
/// # Panics
///
/// If the signature has none of those forms.
fn parse(signature: &str, doc: &str) -> Item {
    let (head, params, returns) = match signature.find('(') {
        Some(open) => {
            let close = signature.rfind(')').expect("a `(` has a matching `)`");
            let returns = signature[close + 1..]
                .trim()
                .strip_prefix("->")
                .map(|r| r.trim().to_owned());
            (
                &signature[..open],
                Some(&signature[open + 1..close]),
                returns,
            )
        }
        None => match signature.split_once(": ") {
            Some((head, ty)) => (head, None, Some(ty.to_owned())),
            None => (signature, None, None),
        },
    };
    let (owner, name, is_member) = if let Some((owner, name)) = head.rsplit_once("::") {
        (owner, name, false)
    } else if let Some((owner, name)) = head.split_once('.') {
        (owner, name, true)
    } else {
        ("", head, false)
    };
    let (name, is_macro) = match name.strip_suffix('!') {
        Some(name) => (name, true),
        None => (name, false),
    };
    assert!(
        !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_'),
        "invalid reference signature {signature:?}"
    );
    let kind = match (params.is_some(), is_member, is_macro) {
        (true, _, true) => Kind::Macro,
        (true, true, _) => Kind::Method,
        (true, false, _) => Kind::Function,
        (false, true, _) => Kind::Field,
        (false, false, _) if returns.is_none() => Kind::Type,
        (false, false, _) if owner.is_empty() => Kind::Variable,
        (false, false, _) => Kind::Constant,
    };
    let mut params = params.map(split_params).unwrap_or_default();
    let variadic = params.last() == Some(&"args...");
    if variadic {
        params.pop();
    }
    Item {
        kind,
        owner: owner.to_owned(),
        name: name.to_owned(),
        signature: signature.to_owned(),
        arity: params.len(),
        variadic,
        returns,
        doc: doc.to_owned(),
    }
}

/// Splits a parameter list at the commas that are not nested in brackets.
fn split_params(params: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let (mut depth, mut start) = (0_i32, 0);
    for (i, c) in params.char_indices() {
        match c {
            '(' | '[' | '<' => depth += 1,
            ')' | ']' | '>' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(params[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let last = params[start..].trim();
    if !last.is_empty() {
        parts.push(last);
    }
    parts
}

#[cfg(test)]
mod tests {
    use rhai::Dynamic;
    use serde_json::Value;

    use super::{Item, Kind, items};
    use crate::{INPUT_NAMES, Playground};

    /// The numeric casts that `x as T` is rewritten into, which scripts do not call by name.
    const CASTS: &[&str] = &[
        "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64", "u128", "usize",
        "f32", "f64",
    ];

    /// A function from the engine's metadata.
    #[derive(Debug)]
    struct Function {
        name: String,
        arity: usize,
        /// The normalized type of the first parameter, or an empty string.
        receiver: String,
    }

    fn metadata(include_packages: bool) -> Value {
        let json = Playground::new()
            .engine
            .gen_fn_metadata_to_json(include_packages)
            .unwrap();
        serde_json::from_str(&json).unwrap()
    }

    fn functions(metadata: &Value) -> Vec<Function> {
        metadata["functions"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|f| f["namespace"] == "global")
            .map(|f| {
                let first = f["params"].get(0).and_then(|p| p["type"].as_str());
                Function {
                    name: f["name"].as_str().unwrap().to_owned(),
                    arity: usize::try_from(f["numParams"].as_u64().unwrap()).unwrap(),
                    receiver: first.map_or("", normalize).to_owned(),
                }
            })
            .collect()
    }

    /// Maps the engine's type names to the names in the reference.
    fn normalize(ty: &str) -> &str {
        let ty = ty.trim_start_matches("&mut ");
        match ty {
            "types::dynamic::Dynamic" | "Dynamic" => "any",
            "ImmutableString" | "&str" | "String" | "string" => "String",
            "array" | "Array" => "Array",
            "range" | "range=" => "Range",
            _ if ty.starts_with("Range<") || ty.starts_with("RangeInclusive<") => "Range",
            _ => ty,
        }
    }

    fn is_number(ty: &str) -> bool {
        matches!(ty, "f64" | "i64" | "any")
    }

    /// Whether a method or field of `owner` in the reference can be a function with `receiver`.
    fn receiver_matches(owner: &str, receiver: &str) -> bool {
        owner == receiver || (matches!(owner, "f64" | "i64") && is_number(receiver))
    }

    fn arity_matches(item: &Item, arity: usize) -> bool {
        arity == item.arity || (item.variadic && arity > item.arity)
    }

    fn module<'a>(metadata: &'a Value, path: &str) -> Option<&'a Value> {
        let mut modules = &metadata["modules"];
        let mut found = None;
        for part in path.split("::") {
            let module = modules.get(part)?;
            modules = &module["modules"];
            found = Some(module);
        }
        found
    }

    fn type_names(metadata: &Value) -> Vec<&str> {
        metadata["customTypes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["displayName"].as_str().unwrap())
            .collect()
    }

    /// The name `type_name` gives values of a type in the reference.
    fn value_type(ty: &str) -> &str {
        match ty {
            "f64" => "float",
            "i64" => "integer",
            "Cap" | "Join" | "Fill" | "Extend" | "ImageQuality" | "Mix" | "Compose" => "enum value",
            _ => ty,
        }
    }

    #[test]
    fn documented_items_exist() {
        let metadata = metadata(true);
        let functions = functions(&metadata);
        let types = type_names(&metadata);
        let engine = Playground::new().engine;
        let mut missing = Vec::new();
        let has = |name: &str, accepts: &dyn Fn(&Function) -> bool| {
            functions.iter().any(|f| f.name == name && accepts(f))
        };
        for item in items() {
            let exists = match item.kind {
                Kind::Method => has(&item.name, &|f| {
                    f.arity == item.arity + 1 && receiver_matches(&item.owner, &f.receiver)
                }),
                Kind::Field => has(&format!("get${}", item.name), &|f| {
                    receiver_matches(&item.owner, &f.receiver)
                }),
                Kind::Function if item.owner.is_empty() => {
                    has(&item.name, &|f| f.arity == item.arity)
                }
                Kind::Function => has(&format!("{}__{}", item.owner, item.name), &|f| {
                    f.arity == item.arity
                }),
                Kind::Macro => has(&item.name, &|f| arity_matches(&item, f.arity)),
                Kind::Constant => {
                    let path = format!("{}::{}", item.owner, item.name);
                    let expected = value_type(item.returns.as_deref().unwrap());
                    engine
                        .eval::<Dynamic>(&path)
                        .is_ok_and(|value| crate::values::type_name(&value) == expected)
                }
                Kind::Variable => {
                    INPUT_NAMES.contains(&item.name.as_str())
                        || item.owner.is_empty() && ["PI", "TAU"].contains(&item.name.as_str())
                }
                Kind::Type if item.owner.is_empty() => {
                    module(&metadata, &item.name).is_some() || types.contains(&item.name.as_str())
                }
                Kind::Type => {
                    module(&metadata, &format!("{}::{}", item.owner, item.name)).is_some()
                }
            };
            if !exists {
                missing.push(item.signature);
            }
        }
        assert!(
            missing.is_empty(),
            "documented items that do not exist:\n{}",
            missing.join("\n")
        );
    }

    #[test]
    fn registered_functions_are_documented() {
        let items = items();
        let documented = |kind: Kind, owner: &dyn Fn(&str) -> bool, name: &str, arity: usize| {
            items.iter().any(|item| {
                item.kind == kind
                    && owner(&item.owner)
                    && item.name == name
                    && (kind == Kind::Field || arity_matches(item, arity))
            })
        };
        let metadata = metadata(false);
        let mut missing = Vec::new();
        for f in functions(&metadata) {
            let starts_like_a_name = f.name.starts_with(|c: char| c.is_alphabetic() || c == '_');
            if !starts_like_a_name
                || ["to_string", "to_debug"].contains(&f.name.as_str())
                || CASTS.contains(&f.name.as_str())
            {
                continue;
            }
            let receiver = f.receiver.as_str();
            let ok = if let Some(field) =
                f.name.strip_prefix("get$").or(f.name.strip_prefix("set$"))
            {
                documented(Kind::Field, &|o| o == receiver, field, 0)
            } else if let Some((owner, name)) = f.name.split_once("__") {
                documented(Kind::Function, &|o| o == owner, name, f.arity)
            } else {
                let global = |o: &str| o.is_empty();
                let method_owner = |o: &str| {
                    o == receiver || is_number(receiver) && matches!(o, "f64" | "i64" | "any")
                };
                documented(Kind::Function, &global, &f.name, f.arity)
                    || documented(Kind::Macro, &global, &f.name, f.arity)
                    || f.arity > 0 && documented(Kind::Method, &method_owner, &f.name, f.arity - 1)
            };
            if !ok {
                missing.push(format!("{f:?}"));
            }
        }
        let modules = metadata["modules"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str);
        let types = type_names(&metadata).into_iter().filter(|&t| t != "Enum");
        for name in modules.chain(types) {
            if !documented(Kind::Type, &|o| o.is_empty(), name, 0) {
                missing.push(format!("the type or module {name}"));
            }
        }
        for name in INPUT_NAMES {
            if !documented(Kind::Variable, &|o| o.is_empty(), name, 0) {
                missing.push(format!("the variable {name}"));
            }
        }
        assert!(
            missing.is_empty(),
            "registered but not documented:\n{}",
            missing.join("\n")
        );
    }

    #[test]
    fn only_overloads_lack_docs() {
        let items = items();
        for (i, item) in items.iter().enumerate() {
            if item.doc.is_empty() {
                let first = items[..i].last().unwrap();
                assert!(
                    (first.kind, &first.owner, &first.name) == (item.kind, &item.owner, &item.name),
                    "{:?} has no doc, but is not an overload of the item before it",
                    item.signature
                );
            }
        }
    }

    #[test]
    fn parses_signatures() {
        let item = |signature: &str| super::parse(signature, "");
        let method = item("Rect.inflate(width: f64, height: f64) -> Rect");
        assert_eq!(
            (method.kind, method.owner.as_str(), method.name.as_str()),
            (Kind::Method, "Rect", "inflate")
        );
        assert_eq!((method.arity, method.returns.as_deref()), (2, Some("Rect")));
        let stops = item("Gradient.with_stops(stops: [Color] | [[f64, Color]]) -> Gradient");
        assert_eq!(stops.arity, 1);
        let constant = item("f64::consts::PI: f64");
        assert_eq!(
            (
                constant.kind,
                constant.owner.as_str(),
                constant.name.as_str()
            ),
            (Kind::Constant, "f64::consts", "PI")
        );
        let print = item("println!(format: &str, args...)");
        assert_eq!(
            (print.kind, print.arity, print.variadic),
            (Kind::Macro, 1, true)
        );
        assert_eq!(item("width: f64").kind, Kind::Variable);
        assert_eq!(item("Rect.x0: f64").kind, Kind::Field);
        assert_eq!(item("palette::css").kind, Kind::Type);
        assert_eq!(item("BezPath::new() -> BezPath").arity, 0);
    }
}
