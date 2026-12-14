// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Conversions from script values to Vello types.
//!
//! Script functions take [`Dynamic`] arguments so that integers are accepted where floats are
//! expected (Rhai does not convert between them), and so that arrays such as `[1.0, 2.0]`, which
//! tuples are rewritten into, are accepted where kurbo accepts a tuple.

use rhai::{Array, Dynamic, EvalAltResult, ImmutableString, Position};
use vello_cpu::filter_effects::Filter;
use vello_cpu::kurbo::{
    Affine, Arc, BezPath, Circle, CircleSegment, CubicBez, Ellipse, Line, PathEl, Point, QuadBez,
    Rect, RoundedRect, Shape, Stroke, Vec2,
};
use vello_cpu::peniko::color::{AlphaColor, Srgb, parse_color};
use vello_cpu::peniko::{BlendMode, Compose, Extend, Fill, Gradient, ImageQuality, Mix};
use vello_cpu::{BlurredRoundedRect, Image};

use crate::draw::{BlurredRoundedRectDraw, Clip, FillDraw, GlyphRun, Layer, Paint, StrokeDraw};

/// Tolerance used to convert shapes such as circles into paths, in user-space units.
const PATH_TOLERANCE: f64 = 0.05;

pub(crate) type Color = AlphaColor<Srgb>;
pub(crate) type Res<T> = Result<T, Box<EvalAltResult>>;

/// An image paint that refers to an image uploaded to the playground.
#[derive(Clone, Debug)]
pub(crate) struct ImagePaint {
    pub(crate) id: i64,
    pub(crate) brush: Image,
    pub(crate) width: u16,
    pub(crate) height: u16,
}

/// A line cap, line join, fill rule, extend mode, image quality or blend mode.
///
/// Script enum values are wrapped so that they print as, for example, `Cap::Round`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum EnumValue {
    Cap(vello_cpu::kurbo::Cap),
    Join(vello_cpu::kurbo::Join),
    Fill(Fill),
    Extend(Extend),
    Quality(ImageQuality),
    Mix(Mix),
    Compose(Compose),
}

pub(crate) fn error<T>(message: impl Into<String>) -> Res<T> {
    Err(Box::new(EvalAltResult::ErrorRuntime(
        ImmutableString::from(message.into()).into(),
        Position::NONE,
    )))
}

/// Returns a short name for the type of `value`, as it is written in scripts.
pub(crate) fn type_name(value: &Dynamic) -> &'static str {
    macro_rules! check {
        ($($ty:ty => $name:literal),* $(,)?) => {
            $(if value.is::<$ty>() { return $name; })*
        };
    }
    check!(
        rhai::INT => "integer",
        rhai::FLOAT => "float",
        bool => "bool",
        ImmutableString => "string",
        char => "char",
        Array => "array",
        rhai::Map => "object map",
        () => "()",
        Point => "Point",
        Vec2 => "Vec2",
        Affine => "Affine",
        Rect => "Rect",
        RoundedRect => "RoundedRect",
        Circle => "Circle",
        Ellipse => "Ellipse",
        Line => "Line",
        Arc => "Arc",
        CircleSegment => "CircleSegment",
        QuadBez => "QuadBez",
        CubicBez => "CubicBez",
        BezPath => "BezPath",
        Stroke => "Stroke",
        Color => "Color",
        Gradient => "Gradient",
        ImagePaint => "Image",
        crate::canvas::Font => "Font",
        Filter => "Filter",
        BlendMode => "BlendMode",
        Paint => "Paint",
        FillDraw => "FillDraw",
        StrokeDraw => "StrokeDraw",
        Clip => "Clip",
        Layer => "Layer",
        BlurredRoundedRect => "BlurredRoundedRect",
        BlurredRoundedRectDraw => "BlurredRoundedRectDraw",
        GlyphRun => "GlyphRunBuilder",
        crate::canvas::Ctx => "RenderContext",
        EnumValue => "enum value",
    );
    "value"
}

fn expected<T>(what: &str, value: &Dynamic) -> Res<T> {
    error(format!("expected {what}, found {}", type_name(value)))
}

pub(crate) fn num(value: &Dynamic) -> Res<f64> {
    if let Some(v) = value.clone().try_cast::<rhai::FLOAT>() {
        Ok(v)
    } else if let Some(v) = value.clone().try_cast::<rhai::INT>() {
        Ok(v as f64)
    } else {
        expected("a number", value)
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Vello takes these values as f32"
)]
pub(crate) fn num_f32(value: &Dynamic) -> Res<f32> {
    num(value).map(|v| v as f32)
}

pub(crate) fn int(value: &Dynamic) -> Res<i64> {
    match value.clone().try_cast::<rhai::INT>() {
        Some(v) => Ok(v),
        None => expected("an integer", value),
    }
}

/// Reads two numbers from an array such as `[x, y]`.
fn pair(value: &Dynamic) -> Option<Res<(f64, f64)>> {
    let array = value.read_lock::<Array>()?;
    if array.len() != 2 {
        return Some(error(format!(
            "expected an array of 2 numbers, found an array of {}",
            array.len()
        )));
    }
    Some(num(&array[0]).and_then(|x| Ok((x, num(&array[1])?))))
}

pub(crate) fn point(value: &Dynamic) -> Res<Point> {
    if let Some(p) = value.clone().try_cast::<Point>() {
        Ok(p)
    } else if let Some(v) = value.clone().try_cast::<Vec2>() {
        Ok(v.to_point())
    } else if let Some(xy) = pair(value) {
        xy.map(Point::from)
    } else {
        expected("a Point or (x, y)", value)
    }
}

pub(crate) fn vec2(value: &Dynamic) -> Res<Vec2> {
    if let Some(v) = value.clone().try_cast::<Vec2>() {
        Ok(v)
    } else if let Some(p) = value.clone().try_cast::<Point>() {
        Ok(p.to_vec2())
    } else if let Some(xy) = pair(value) {
        xy.map(Vec2::from)
    } else {
        expected("a Vec2 or (x, y)", value)
    }
}

/// Converts any kurbo shape, or a string of SVG path data, into a path.
pub(crate) fn shape(value: &Dynamic) -> Res<BezPath> {
    macro_rules! shapes {
        ($($ty:ty),*) => {
            $(if let Some(s) = value.read_lock::<$ty>() {
                return Ok(s.to_path(PATH_TOLERANCE));
            })*
        };
    }
    if let Some(path) = value.read_lock::<BezPath>() {
        return Ok(path.clone());
    }
    shapes!(
        Rect,
        RoundedRect,
        Circle,
        Ellipse,
        Line,
        Arc,
        CircleSegment,
        QuadBez,
        CubicBez
    );
    if let Some(svg) = value.read_lock::<ImmutableString>() {
        return BezPath::from_svg(&svg).or_else(|e| error(format!("invalid SVG path data: {e}")));
    }
    expected(
        "a shape (Rect, Circle, Ellipse, RoundedRect, Line, Arc, BezPath, ...)",
        value,
    )
}

pub(crate) fn color(value: &Dynamic) -> Res<Color> {
    if let Some(c) = value.clone().try_cast::<Color>() {
        Ok(c)
    } else if let Some(s) = value.read_lock::<ImmutableString>() {
        parse_css_color(&s)
    } else {
        expected("a Color", value)
    }
}

pub(crate) fn parse_css_color(s: &str) -> Res<Color> {
    match parse_color(s) {
        Ok(c) => Ok(c.to_alpha_color::<Srgb>()),
        Err(e) => error(format!("cannot parse color {s:?}: {e}")),
    }
}

pub(crate) fn paint(value: &Dynamic) -> Res<Paint> {
    if let Some(paint) = value.read_lock::<Paint>() {
        return Ok(paint.clone());
    }
    if let Some(g) = value.read_lock::<Gradient>() {
        if g.stops.is_empty() {
            return error("this gradient has no color stops; add them with `.with_stops([...])`");
        }
        return Ok(Paint::new_gradient(g.clone()));
    }
    if let Some(image) = value.read_lock::<ImagePaint>() {
        return Ok(Paint::new_image(image.brush.clone()));
    }
    match color(value) {
        Ok(c) => Ok(Paint::new_color(c)),
        Err(_) => expected("a Color, Gradient, Image or Paint", value),
    }
}

pub(crate) fn stroke(value: &Dynamic) -> Res<Stroke> {
    let Some(stroke) = value.clone().try_cast::<Stroke>() else {
        return expected("a Stroke, such as `&Stroke::new(2.0)`", value);
    };
    if !stroke.width.is_finite() || stroke.width < 0.0 {
        return error(format!(
            "stroke width must be a non-negative number, found {}",
            stroke.width
        ));
    }
    Ok(stroke)
}

pub(crate) fn aliasing_threshold(value: &Dynamic) -> Res<u8> {
    let threshold = int(value)?;
    u8::try_from(threshold).or_else(|_| {
        error(format!(
            "the aliasing threshold is a coverage from 0 to 255, found {threshold}"
        ))
    })
}

pub(crate) fn transform(value: &Dynamic) -> Res<Affine> {
    let Some(transform) = value.clone().try_cast::<Affine>() else {
        return expected("an Affine", value);
    };
    if !transform.is_finite() {
        return error("the transform has non-finite (NaN or infinite) coefficients");
    }
    Ok(transform)
}

pub(crate) fn blend_mode(value: &Dynamic) -> Res<BlendMode> {
    if let Some(mode) = value.clone().try_cast::<BlendMode>() {
        return Ok(mode);
    }
    match value.clone().try_cast::<EnumValue>() {
        Some(EnumValue::Mix(mix)) => Ok(BlendMode::new(mix, Compose::SrcOver)),
        Some(EnumValue::Compose(compose)) => Ok(BlendMode::new(Mix::Normal, compose)),
        _ => expected("a BlendMode, Mix or Compose", value),
    }
}

/// Whether drawing `path` cannot misbehave because of non-finite coordinates.
pub(crate) fn is_finite_path(path: &BezPath) -> bool {
    path.elements().iter().all(|el| match *el {
        PathEl::MoveTo(p) | PathEl::LineTo(p) => p.is_finite(),
        PathEl::QuadTo(p1, p2) => p1.is_finite() && p2.is_finite(),
        PathEl::CurveTo(p1, p2, p3) => p1.is_finite() && p2.is_finite() && p3.is_finite(),
        PathEl::ClosePath => true,
    })
}
