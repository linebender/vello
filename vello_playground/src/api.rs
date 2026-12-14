// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Registers the Vello API with the script engine.
//!
//! Names follow the Rust API, so that `Rect::new(0.0, 0.0, 10.0, 10.0)` or
//! `ctx.fill(FillDraw::new(&rect, css::RED))` mean the same in a script as in Rust. Where a Rust
//! function takes a point or a tuple, scripts can also pass the coordinates as separate arguments.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;

use rhai::{
    Array, Dynamic, Engine, FLOAT, INT, ImmutableString, Module, NativeCallContext, RhaiNativeFunc,
    Variant,
};
use vello_cpu::filter_effects::{EdgeMode, Filter, FilterPrimitive};
use vello_cpu::kurbo::{
    Affine, Arc, BezPath, Cap, Circle, CircleSegment, CubicBez, Ellipse, Join, Line, Point,
    QuadBez, Rect, RoundedRect, RoundedRectRadii, Shape, Size, Stroke, Vec2,
};
use vello_cpu::peniko::color::{AlphaColor, DynamicColor, Hsl, Oklch};
use vello_cpu::peniko::{
    BlendMode, ColorStop, ColorStops, Compose, Extend, Fill, Gradient, ImageQuality, ImageSampler,
    Mix,
};
use vello_cpu::{BlurredRoundedRect, Image, ImageSource};

use crate::canvas::{Ctx, Font};
use crate::draw::{
    BlurredRoundedRectDraw, Clip, DrawShape, FillDraw, GlyphRun, Layer, Paint, StrokeDraw,
};
use crate::rustish::NAMESPACE_SEPARATOR;
use crate::values::{
    Color, EnumValue, ImagePaint, Res, aliasing_threshold, blend_mode, color, error, int, num,
    num_f32, paint, parse_css_color, point, shape, stroke, transform, type_name, vec2,
};

/// An image uploaded to the playground.
#[derive(Clone, Debug)]
pub(crate) struct ImageEntry {
    pub(crate) source: ImageSource,
    pub(crate) width: u16,
    pub(crate) height: u16,
}

/// A resource uploaded to the playground. Images and fonts share one set of IDs.
#[derive(Clone, Debug)]
pub(crate) enum Resource {
    Image(ImageEntry),
    Font(Font),
}

/// The uploaded resources, and the IDs that scripts have looked up since `used` was last cleared.
#[derive(Debug, Default)]
pub(crate) struct ResourceStore {
    pub(crate) entries: HashMap<i64, Resource>,
    pub(crate) used: BTreeSet<i64>,
}

impl ResourceStore {
    /// Explains that there is no `kind` ("image" or "font") with ID `id`.
    fn missing(&self, kind: &str, id: i64) -> String {
        let mut ids: Vec<_> = self
            .entries
            .iter()
            .filter(|(_, resource)| match resource {
                Resource::Image(_) => kind == "image",
                Resource::Font(_) => kind == "font",
            })
            .map(|(&id, _)| id)
            .collect();
        ids.sort_unstable();
        if ids.is_empty() {
            format!("there is no {kind} with ID {id}; upload one in the Resources panel first")
        } else {
            format!("there is no {kind} with ID {id}; the uploaded {kind}s have IDs {ids:?}")
        }
    }
}

pub(crate) type Resources = Rc<RefCell<ResourceStore>>;

/// Lines printed by the script during the current frame.
pub(crate) type Output = Rc<RefCell<Vec<String>>>;

/// The maximum number of lines a script can print in one frame.
const MAX_OUTPUT_LINES: usize = 500;

pub(crate) fn push_output(output: &Output, line: String) {
    let mut output = output.borrow_mut();
    if output.len() < MAX_OUTPUT_LINES {
        output.push(line);
    } else if output.len() == MAX_OUTPUT_LINES {
        output.push(format!(
            "... output truncated after {MAX_OUTPUT_LINES} lines"
        ));
    }
}

pub(crate) const CSS_COLORS: &str = "ALICE_BLUE ANTIQUE_WHITE AQUA AQUAMARINE AZURE BEIGE BISQUE BLACK \
    BLANCHED_ALMOND BLUE BLUE_VIOLET BROWN BURLYWOOD CADET_BLUE CHARTREUSE CHOCOLATE CORAL \
    CORNFLOWER_BLUE CORNSILK CRIMSON CYAN DARK_BLUE DARK_CYAN DARK_GOLDENROD DARK_GRAY DARK_GREEN \
    DARK_KHAKI DARK_MAGENTA DARK_OLIVE_GREEN DARK_ORANGE DARK_ORCHID DARK_RED DARK_SALMON \
    DARK_SEA_GREEN DARK_SLATE_BLUE DARK_SLATE_GRAY DARK_TURQUOISE DARK_VIOLET DEEP_PINK \
    DEEP_SKY_BLUE DIM_GRAY DODGER_BLUE FIREBRICK FLORAL_WHITE FOREST_GREEN FUCHSIA GAINSBORO \
    GHOST_WHITE GOLD GOLDENROD GRAY GREEN GREEN_YELLOW HONEYDEW HOT_PINK INDIAN_RED INDIGO IVORY \
    KHAKI LAVENDER LAVENDER_BLUSH LAWN_GREEN LEMON_CHIFFON LIGHT_BLUE LIGHT_CORAL LIGHT_CYAN \
    LIGHT_GOLDENROD_YELLOW LIGHT_GRAY LIGHT_GREEN LIGHT_PINK LIGHT_SALMON LIGHT_SEA_GREEN \
    LIGHT_SKY_BLUE LIGHT_SLATE_GRAY LIGHT_STEEL_BLUE LIGHT_YELLOW LIME LIME_GREEN LINEN MAGENTA \
    MAROON MEDIUM_AQUAMARINE MEDIUM_BLUE MEDIUM_ORCHID MEDIUM_PURPLE MEDIUM_SEA_GREEN \
    MEDIUM_SLATE_BLUE MEDIUM_SPRING_GREEN MEDIUM_TURQUOISE MEDIUM_VIOLET_RED MIDNIGHT_BLUE \
    MINT_CREAM MISTY_ROSE MOCCASIN NAVAJO_WHITE NAVY OLD_LACE OLIVE OLIVE_DRAB ORANGE ORANGE_RED \
    ORCHID PALE_GOLDENROD PALE_GREEN PALE_TURQUOISE PALE_VIOLET_RED PAPAYA_WHIP PEACH_PUFF PERU \
    PINK PLUM POWDER_BLUE PURPLE REBECCA_PURPLE RED ROSY_BROWN ROYAL_BLUE SADDLE_BROWN SALMON \
    SANDY_BROWN SEA_GREEN SEASHELL SIENNA SILVER SKY_BLUE SLATE_BLUE SLATE_GRAY SNOW SPRING_GREEN \
    STEEL_BLUE TAN TEAL THISTLE TOMATO TRANSPARENT TURQUOISE VIOLET WHEAT WHITE WHITE_SMOKE \
    YELLOW YELLOW_GREEN";

pub(crate) fn register(engine: &mut Engine, resources: &Resources, output: &Output) {
    register_types(engine);
    register_geometry(engine);
    register_paints(engine, resources);
    register_draws(engine);
    register_render_context(engine, resources);
    register_fonts(engine, resources);
    register_math(engine);
    register_output(engine, output);
}

/// Constants and functions under a type-like namespace, such as `Rect::ZERO` and `Rect::new`.
///
/// Rhai does not report where errors raised by namespaced functions occur, so functions are
/// registered globally as `Rect__new` instead, and the source rewrite turns `Rect::new(` into
/// `Rect__new(`.
struct Namespace<'a> {
    engine: &'a mut Engine,
    name: &'a str,
    constants: Module,
}

impl Namespace<'_> {
    fn set_var(&mut self, name: impl Into<rhai::Identifier>, value: impl Variant + Clone) {
        self.constants.set_var(name, value);
    }

    fn set_sub_module(&mut self, name: &str, module: Module) {
        self.constants.set_sub_module(name, module);
    }

    fn set_native_fn<
        A: 'static,
        const N: usize,
        const X: bool,
        R: Variant + Clone,
        const F: bool,
    >(
        &mut self,
        name: &str,
        func: impl RhaiNativeFunc<A, N, X, R, F> + 'static,
    ) {
        self.engine
            .register_fn(format!("{}{NAMESPACE_SEPARATOR}{name}", self.name), func);
    }
}

fn module(engine: &mut Engine, name: &str, build: impl FnOnce(&mut Namespace<'_>)) {
    let mut namespace = Namespace {
        engine,
        name,
        constants: Module::new(),
    };
    build(&mut namespace);
    let constants = namespace.constants;
    engine.register_static_module(name, constants.into());
}

fn register_types(engine: &mut Engine) {
    macro_rules! types {
        ($($ty:ty => $name:literal),* $(,)?) => {$(
            engine.register_type_with_name::<$ty>($name);
            engine.register_fn("to_string", |v: &mut $ty| format!("{v:?}"));
            engine.register_fn("to_debug", |v: &mut $ty| format!("{v:?}"));
        )*};
    }
    types!(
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
        Gradient => "Gradient",
        Filter => "Filter",
        BlendMode => "BlendMode",
        Ctx => "RenderContext",
        Paint => "Paint",
        FillDraw => "FillDraw",
        StrokeDraw => "StrokeDraw",
        Clip => "Clip",
        Layer => "Layer",
        BlurredRoundedRect => "BlurredRoundedRect",
        BlurredRoundedRectDraw => "BlurredRoundedRectDraw",
        GlyphRun => "GlyphRunBuilder",
    );
    engine.register_type_with_name::<Color>("Color");
    let color_string = |c: &mut Color| {
        let [r, g, b, a] = c.to_rgba8().to_u8_array();
        format!("Color::from_rgba8({r}, {g}, {b}, {a})")
    };
    engine.register_fn("to_string", color_string);
    engine.register_fn("to_debug", color_string);
    engine.register_type_with_name::<ImagePaint>("Image");
    let image_string =
        |i: &mut ImagePaint| format!("Image::new({}) /* {}x{} */", i.id, i.width, i.height);
    engine.register_fn("to_string", image_string);
    engine.register_fn("to_debug", image_string);
    engine.register_type_with_name::<EnumValue>("Enum");
    let enum_string = |e: &mut EnumValue| match e {
        EnumValue::Cap(v) => format!("Cap::{v:?}"),
        EnumValue::Join(v) => format!("Join::{v:?}"),
        EnumValue::Fill(v) => format!("Fill::{v:?}"),
        EnumValue::Extend(v) => format!("Extend::{v:?}"),
        EnumValue::Quality(v) => format!("ImageQuality::{v:?}"),
        EnumValue::Mix(v) => format!("Mix::{v:?}"),
        EnumValue::Compose(v) => format!("Compose::{v:?}"),
    };
    engine.register_fn("to_string", enum_string);
    engine.register_fn("to_debug", enum_string);
    engine.register_fn("==", |a: EnumValue, b: EnumValue| a == b);
    engine.register_fn("!=", |a: EnumValue, b: EnumValue| a != b);

    module(engine, "Cap", |m| {
        m.set_var("Butt", EnumValue::Cap(Cap::Butt));
        m.set_var("Square", EnumValue::Cap(Cap::Square));
        m.set_var("Round", EnumValue::Cap(Cap::Round));
    });
    module(engine, "Join", |m| {
        m.set_var("Bevel", EnumValue::Join(Join::Bevel));
        m.set_var("Miter", EnumValue::Join(Join::Miter));
        m.set_var("Round", EnumValue::Join(Join::Round));
    });
    module(engine, "Fill", |m| {
        m.set_var("NonZero", EnumValue::Fill(Fill::NonZero));
        m.set_var("EvenOdd", EnumValue::Fill(Fill::EvenOdd));
    });
    module(engine, "Extend", |m| {
        m.set_var("Pad", EnumValue::Extend(Extend::Pad));
        m.set_var("Repeat", EnumValue::Extend(Extend::Repeat));
        m.set_var("Reflect", EnumValue::Extend(Extend::Reflect));
    });
    module(engine, "ImageQuality", |m| {
        m.set_var("Low", EnumValue::Quality(ImageQuality::Low));
        m.set_var("Medium", EnumValue::Quality(ImageQuality::Medium));
        m.set_var("High", EnumValue::Quality(ImageQuality::High));
    });
    module(engine, "Mix", |m| {
        for mix in [
            Mix::Normal,
            Mix::Multiply,
            Mix::Screen,
            Mix::Overlay,
            Mix::Darken,
            Mix::Lighten,
            Mix::ColorDodge,
            Mix::ColorBurn,
            Mix::HardLight,
            Mix::SoftLight,
            Mix::Difference,
            Mix::Exclusion,
            Mix::Hue,
            Mix::Saturation,
            Mix::Color,
            Mix::Luminosity,
        ] {
            m.set_var(format!("{mix:?}"), EnumValue::Mix(mix));
        }
    });
    module(engine, "Compose", |m| {
        for compose in [
            Compose::Clear,
            Compose::Copy,
            Compose::Dest,
            Compose::SrcOver,
            Compose::DestOver,
            Compose::SrcIn,
            Compose::DestIn,
            Compose::SrcOut,
            Compose::DestOut,
            Compose::SrcAtop,
            Compose::DestAtop,
            Compose::Xor,
            Compose::Plus,
            Compose::PlusLighter,
        ] {
            m.set_var(format!("{compose:?}"), EnumValue::Compose(compose));
        }
    });
    module(engine, "BlendMode", |m| {
        m.set_native_fn("new", |mix: Dynamic, compose: Dynamic| -> Res<BlendMode> {
            match (
                mix.clone().try_cast::<EnumValue>(),
                compose.clone().try_cast::<EnumValue>(),
            ) {
                (Some(EnumValue::Mix(mix)), Some(EnumValue::Compose(compose))) => {
                    Ok(BlendMode::new(mix, compose))
                }
                _ => error("expected `BlendMode::new(Mix::..., Compose::...)`"),
            }
        });
    });
}

/// Returns the value of a script enum, or an error naming the expected enum.
fn enum_value<T>(value: &Dynamic, name: &str, get: impl Fn(EnumValue) -> Option<T>) -> Res<T> {
    value
        .clone()
        .try_cast::<EnumValue>()
        .and_then(get)
        .map_or_else(
            || {
                error(format!(
                    "expected a `{name}::...` value, found {}",
                    type_name(value)
                ))
            },
            Ok,
        )
}

/// Registers getters for the shape queries that every kurbo shape supports.
fn register_shape_queries<S: Shape + Variant + Clone>(engine: &mut Engine) {
    engine.register_fn("bounding_box", |s: &mut S| s.bounding_box());
    engine.register_fn("area", |s: &mut S| s.area());
    engine.register_fn("perimeter", |s: &mut S| s.perimeter(0.1));
    engine.register_fn("contains", |s: &mut S, p: Dynamic| -> Res<bool> {
        Ok(s.contains(point(&p)?))
    });
    engine.register_fn("to_path", |s: &mut S| s.to_path(0.05));
}

#[expect(
    clippy::too_many_lines,
    reason = "a flat list of registrations is easiest to scan"
)]
fn register_geometry(engine: &mut Engine) {
    module(engine, "Point", |m| {
        m.set_var("ORIGIN", Point::ORIGIN);
        m.set_var("ZERO", Point::ZERO);
        m.set_native_fn("new", |x: Dynamic, y: Dynamic| -> Res<Point> {
            Ok(Point::new(num(&x)?, num(&y)?))
        });
    });
    engine.register_get_set("x", |p: &mut Point| p.x, |p: &mut Point, v: FLOAT| p.x = v);
    engine.register_get_set("y", |p: &mut Point| p.y, |p: &mut Point, v: FLOAT| p.y = v);
    engine.register_fn("distance", |p: &mut Point, q: Dynamic| -> Res<FLOAT> {
        Ok(p.distance(point(&q)?))
    });
    engine.register_fn("midpoint", |p: &mut Point, q: Dynamic| -> Res<Point> {
        Ok(p.midpoint(point(&q)?))
    });
    engine.register_fn(
        "lerp",
        |p: &mut Point, q: Dynamic, t: Dynamic| -> Res<Point> { Ok(p.lerp(point(&q)?, num(&t)?)) },
    );
    engine.register_fn("to_vec2", |p: &mut Point| p.to_vec2());
    engine.register_fn("+", |p: Point, v: Vec2| p + v);
    engine.register_fn("-", |p: Point, v: Vec2| p - v);
    engine.register_fn("-", |p: Point, q: Point| p - q);

    module(engine, "Vec2", |m| {
        m.set_var("ZERO", Vec2::ZERO);
        m.set_native_fn("new", |x: Dynamic, y: Dynamic| -> Res<Vec2> {
            Ok(Vec2::new(num(&x)?, num(&y)?))
        });
        m.set_native_fn("from_angle", |theta: Dynamic| -> Res<Vec2> {
            Ok(Vec2::from_angle(num(&theta)?))
        });
    });
    engine.register_get_set("x", |v: &mut Vec2| v.x, |v: &mut Vec2, x: FLOAT| v.x = x);
    engine.register_get_set("y", |v: &mut Vec2| v.y, |v: &mut Vec2, y: FLOAT| v.y = y);
    engine.register_fn("length", |v: &mut Vec2| v.length());
    engine.register_fn("normalize", |v: &mut Vec2| v.normalize());
    engine.register_fn("angle", |v: &mut Vec2| v.angle());
    engine.register_fn("to_point", |v: &mut Vec2| v.to_point());
    engine.register_fn("dot", |v: &mut Vec2, w: Dynamic| -> Res<FLOAT> {
        Ok(v.dot(vec2(&w)?))
    });
    engine.register_fn("cross", |v: &mut Vec2, w: Dynamic| -> Res<FLOAT> {
        Ok(v.cross(vec2(&w)?))
    });
    engine.register_fn("+", |a: Vec2, b: Vec2| a + b);
    engine.register_fn("-", |a: Vec2, b: Vec2| a - b);
    engine.register_fn("-", |a: Vec2| -a);
    engine.register_fn("*", |a: Vec2, s: FLOAT| a * s);
    engine.register_fn("*", |s: FLOAT, a: Vec2| a * s);
    engine.register_fn("*", |a: Vec2, s: INT| a * s as f64);
    engine.register_fn("*", |s: INT, a: Vec2| a * s as f64);
    engine.register_fn("/", |a: Vec2, s: FLOAT| a / s);
    engine.register_fn("/", |a: Vec2, s: INT| a / s as f64);

    module(engine, "Affine", |m| {
        m.set_var("IDENTITY", Affine::IDENTITY);
        m.set_var("FLIP_X", Affine::FLIP_X);
        m.set_var("FLIP_Y", Affine::FLIP_Y);
        m.set_native_fn("new", |coeffs: Array| -> Res<Affine> {
            let coeffs: Vec<f64> = coeffs.iter().map(num).collect::<Res<_>>()?;
            match <[f64; 6]>::try_from(coeffs) {
                Ok(c) => Ok(Affine::new(c)),
                Err(_) => error("`Affine::new` takes an array of 6 coefficients"),
            }
        });
        m.set_native_fn("translate", |v: Dynamic| -> Res<Affine> {
            Ok(Affine::translate(vec2(&v)?))
        });
        m.set_native_fn("translate", |x: Dynamic, y: Dynamic| -> Res<Affine> {
            Ok(Affine::translate((num(&x)?, num(&y)?)))
        });
        m.set_native_fn("rotate", |angle: Dynamic| -> Res<Affine> {
            Ok(Affine::rotate(num(&angle)?))
        });
        m.set_native_fn(
            "rotate_about",
            |angle: Dynamic, center: Dynamic| -> Res<Affine> {
                Ok(Affine::rotate_about(num(&angle)?, point(&center)?))
            },
        );
        m.set_native_fn("scale", |s: Dynamic| -> Res<Affine> {
            Ok(Affine::scale(num(&s)?))
        });
        m.set_native_fn("scale", |sx: Dynamic, sy: Dynamic| -> Res<Affine> {
            Ok(Affine::scale_non_uniform(num(&sx)?, num(&sy)?))
        });
        m.set_native_fn(
            "scale_non_uniform",
            |sx: Dynamic, sy: Dynamic| -> Res<Affine> {
                Ok(Affine::scale_non_uniform(num(&sx)?, num(&sy)?))
            },
        );
        m.set_native_fn(
            "scale_about",
            |s: Dynamic, center: Dynamic| -> Res<Affine> {
                Ok(Affine::scale_about(num(&s)?, point(&center)?))
            },
        );
        m.set_native_fn("skew", |kx: Dynamic, ky: Dynamic| -> Res<Affine> {
            Ok(Affine::skew(num(&kx)?, num(&ky)?))
        });
    });
    engine.register_fn(
        "then_translate",
        |a: &mut Affine, v: Dynamic| -> Res<Affine> { Ok(a.then_translate(vec2(&v)?)) },
    );
    engine.register_fn(
        "then_translate",
        |a: &mut Affine, x: Dynamic, y: Dynamic| -> Res<Affine> {
            Ok(a.then_translate(Vec2::new(num(&x)?, num(&y)?)))
        },
    );
    engine.register_fn("then_rotate", |a: &mut Affine, t: Dynamic| -> Res<Affine> {
        Ok(a.then_rotate(num(&t)?))
    });
    engine.register_fn("then_scale", |a: &mut Affine, s: Dynamic| -> Res<Affine> {
        Ok(a.then_scale(num(&s)?))
    });
    engine.register_fn(
        "pre_translate",
        |a: &mut Affine, v: Dynamic| -> Res<Affine> { Ok(a.pre_translate(vec2(&v)?)) },
    );
    engine.register_fn("pre_rotate", |a: &mut Affine, t: Dynamic| -> Res<Affine> {
        Ok(a.pre_rotate(num(&t)?))
    });
    engine.register_fn("pre_scale", |a: &mut Affine, s: Dynamic| -> Res<Affine> {
        Ok(a.pre_scale(num(&s)?))
    });
    engine.register_fn("inverse", |a: &mut Affine| a.inverse());
    engine.register_fn("determinant", |a: &mut Affine| a.determinant());
    engine.register_fn("translation", |a: &mut Affine| a.translation());
    engine.register_fn("as_coeffs", |a: &mut Affine| -> Array {
        a.as_coeffs().into_iter().map(Dynamic::from).collect()
    });
    engine.register_fn("*", |a: Affine, b: Affine| a * b);
    engine.register_fn("*", |a: Affine, p: Point| a * p);
    engine.register_fn("*", |a: Affine, s: Dynamic| -> Res<BezPath> {
        Ok(a * shape(&s)?)
    });

    module(engine, "Rect", |m| {
        m.set_var("ZERO", Rect::ZERO);
        m.set_native_fn(
            "new",
            |x0: Dynamic, y0: Dynamic, x1: Dynamic, y1: Dynamic| -> Res<Rect> {
                Ok(Rect::new(num(&x0)?, num(&y0)?, num(&x1)?, num(&y1)?))
            },
        );
        m.set_native_fn("from_points", |p0: Dynamic, p1: Dynamic| -> Res<Rect> {
            Ok(Rect::from_points(point(&p0)?, point(&p1)?))
        });
        m.set_native_fn(
            "from_origin_size",
            |origin: Dynamic, size: Dynamic| -> Res<Rect> {
                let size = vec2(&size)?;
                Ok(Rect::from_origin_size(
                    point(&origin)?,
                    Size::new(size.x, size.y),
                ))
            },
        );
        m.set_native_fn(
            "from_center_size",
            |center: Dynamic, size: Dynamic| -> Res<Rect> {
                let size = vec2(&size)?;
                Ok(Rect::from_center_size(
                    point(&center)?,
                    Size::new(size.x, size.y),
                ))
            },
        );
    });
    engine.register_get("x0", |r: &mut Rect| r.x0);
    engine.register_get("y0", |r: &mut Rect| r.y0);
    engine.register_get("x1", |r: &mut Rect| r.x1);
    engine.register_get("y1", |r: &mut Rect| r.y1);
    engine.register_get("width", |r: &mut Rect| r.width());
    engine.register_get("height", |r: &mut Rect| r.height());
    engine.register_fn("width", |r: &mut Rect| r.width());
    engine.register_fn("height", |r: &mut Rect| r.height());
    engine.register_fn("center", |r: &mut Rect| r.center());
    engine.register_fn("origin", |r: &mut Rect| r.origin());
    engine.register_fn("inset", |r: &mut Rect, d: Dynamic| -> Res<Rect> {
        Ok(r.inset(num(&d)?))
    });
    engine.register_fn(
        "inflate",
        |r: &mut Rect, w: Dynamic, h: Dynamic| -> Res<Rect> { Ok(r.inflate(num(&w)?, num(&h)?)) },
    );
    engine.register_fn("union", |r: &mut Rect, o: Rect| r.union(o));
    engine.register_fn("intersect", |r: &mut Rect, o: Rect| r.intersect(o));
    engine.register_fn(
        "to_rounded_rect",
        |r: &mut Rect, radius: Dynamic| -> Res<RoundedRect> {
            Ok(r.to_rounded_rect(radii(&radius)?))
        },
    );
    engine.register_fn("abs", |r: &mut Rect| r.abs());
    engine.register_fn("+", |r: Rect, v: Vec2| r + v);
    engine.register_fn("-", |r: Rect, v: Vec2| r - v);

    module(engine, "RoundedRect", |m| {
        m.set_native_fn(
            "new",
            |x0: Dynamic, y0: Dynamic, x1: Dynamic, y1: Dynamic, r: Dynamic| -> Res<RoundedRect> {
                Ok(RoundedRect::new(
                    num(&x0)?,
                    num(&y0)?,
                    num(&x1)?,
                    num(&y1)?,
                    radii(&r)?,
                ))
            },
        );
        m.set_native_fn("from_rect", |rect: Rect, r: Dynamic| -> Res<RoundedRect> {
            Ok(RoundedRect::from_rect(rect, radii(&r)?))
        });
    });
    engine.register_fn("rect", |r: &mut RoundedRect| r.rect());

    module(engine, "Circle", |m| {
        m.set_native_fn("new", |center: Dynamic, r: Dynamic| -> Res<Circle> {
            Ok(Circle::new(point(&center)?, num(&r)?))
        });
        m.set_native_fn("new", |x: Dynamic, y: Dynamic, r: Dynamic| -> Res<Circle> {
            Ok(Circle::new((num(&x)?, num(&y)?), num(&r)?))
        });
    });
    engine.register_get_set(
        "center",
        |c: &mut Circle| c.center,
        |c: &mut Circle, p: Point| c.center = p,
    );
    engine.register_get_set(
        "radius",
        |c: &mut Circle| c.radius,
        |c: &mut Circle, r: FLOAT| c.radius = r,
    );
    engine.register_fn(
        "segment",
        |c: &mut Circle, inner: Dynamic, start: Dynamic, sweep: Dynamic| -> Res<CircleSegment> {
            Ok(c.segment(num(&inner)?, num(&start)?, num(&sweep)?))
        },
    );

    module(engine, "CircleSegment", |m| {
        m.set_native_fn(
            "new",
            |center: Dynamic,
             outer: Dynamic,
             inner: Dynamic,
             start: Dynamic,
             sweep: Dynamic|
             -> Res<CircleSegment> {
                Ok(CircleSegment::new(
                    point(&center)?,
                    num(&outer)?,
                    num(&inner)?,
                    num(&start)?,
                    num(&sweep)?,
                ))
            },
        );
    });

    module(engine, "Ellipse", |m| {
        m.set_native_fn(
            "new",
            |center: Dynamic, radii: Dynamic, rotation: Dynamic| -> Res<Ellipse> {
                Ok(Ellipse::new(
                    point(&center)?,
                    vec2(&radii)?,
                    num(&rotation)?,
                ))
            },
        );
        m.set_native_fn(
            "new",
            |cx: Dynamic, cy: Dynamic, rx: Dynamic, ry: Dynamic| -> Res<Ellipse> {
                Ok(Ellipse::new(
                    (num(&cx)?, num(&cy)?),
                    (num(&rx)?, num(&ry)?),
                    0.0,
                ))
            },
        );
        m.set_native_fn("from_rect", |rect: Rect| -> Res<Ellipse> {
            Ok(Ellipse::from_rect(rect))
        });
    });

    module(engine, "Line", |m| {
        m.set_native_fn("new", |p0: Dynamic, p1: Dynamic| -> Res<Line> {
            Ok(Line::new(point(&p0)?, point(&p1)?))
        });
        m.set_native_fn(
            "new",
            |x0: Dynamic, y0: Dynamic, x1: Dynamic, y1: Dynamic| -> Res<Line> {
                Ok(Line::new((num(&x0)?, num(&y0)?), (num(&x1)?, num(&y1)?)))
            },
        );
    });
    engine.register_get("p0", |l: &mut Line| l.p0);
    engine.register_get("p1", |l: &mut Line| l.p1);
    engine.register_fn("length", |l: &mut Line| l.length());

    module(engine, "Arc", |m| {
        m.set_native_fn(
            "new",
            |center: Dynamic,
             radii: Dynamic,
             start: Dynamic,
             sweep: Dynamic,
             rotation: Dynamic|
             -> Res<Arc> {
                Ok(Arc::new(
                    point(&center)?,
                    vec2(&radii)?,
                    num(&start)?,
                    num(&sweep)?,
                    num(&rotation)?,
                ))
            },
        );
        m.set_native_fn(
            "new",
            |center: Dynamic, radius: Dynamic, start: Dynamic, sweep: Dynamic| -> Res<Arc> {
                let r = num(&radius)?;
                Ok(Arc::new(
                    point(&center)?,
                    (r, r),
                    num(&start)?,
                    num(&sweep)?,
                    0.0,
                ))
            },
        );
    });

    module(engine, "QuadBez", |m| {
        m.set_native_fn(
            "new",
            |p0: Dynamic, p1: Dynamic, p2: Dynamic| -> Res<QuadBez> {
                Ok(QuadBez::new(point(&p0)?, point(&p1)?, point(&p2)?))
            },
        );
    });
    module(engine, "CubicBez", |m| {
        m.set_native_fn(
            "new",
            |p0: Dynamic, p1: Dynamic, p2: Dynamic, p3: Dynamic| -> Res<CubicBez> {
                Ok(CubicBez::new(
                    point(&p0)?,
                    point(&p1)?,
                    point(&p2)?,
                    point(&p3)?,
                ))
            },
        );
    });

    module(engine, "BezPath", |m| {
        m.set_native_fn("new", || -> Res<BezPath> { Ok(BezPath::new()) });
        m.set_native_fn("from_svg", |svg: ImmutableString| -> Res<BezPath> {
            BezPath::from_svg(&svg).or_else(|e| error(format!("invalid SVG path data: {e}")))
        });
    });
    engine.register_fn("move_to", |p: &mut BezPath, q: Dynamic| -> Res<()> {
        p.move_to(point(&q)?);
        Ok(())
    });
    engine.register_fn(
        "move_to",
        |p: &mut BezPath, x: Dynamic, y: Dynamic| -> Res<()> {
            p.move_to((num(&x)?, num(&y)?));
            Ok(())
        },
    );
    engine.register_fn("line_to", |p: &mut BezPath, q: Dynamic| -> Res<()> {
        p.line_to(point(&q)?);
        Ok(())
    });
    engine.register_fn(
        "line_to",
        |p: &mut BezPath, x: Dynamic, y: Dynamic| -> Res<()> {
            p.line_to((num(&x)?, num(&y)?));
            Ok(())
        },
    );
    engine.register_fn(
        "quad_to",
        |p: &mut BezPath, p1: Dynamic, p2: Dynamic| -> Res<()> {
            p.quad_to(point(&p1)?, point(&p2)?);
            Ok(())
        },
    );
    engine.register_fn(
        "quad_to",
        |p: &mut BezPath, x1: Dynamic, y1: Dynamic, x2: Dynamic, y2: Dynamic| -> Res<()> {
            p.quad_to((num(&x1)?, num(&y1)?), (num(&x2)?, num(&y2)?));
            Ok(())
        },
    );
    engine.register_fn(
        "curve_to",
        |p: &mut BezPath, p1: Dynamic, p2: Dynamic, p3: Dynamic| -> Res<()> {
            p.curve_to(point(&p1)?, point(&p2)?, point(&p3)?);
            Ok(())
        },
    );
    engine.register_fn(
        "curve_to",
        |p: &mut BezPath,
         x1: Dynamic,
         y1: Dynamic,
         x2: Dynamic,
         y2: Dynamic,
         x3: Dynamic,
         y3: Dynamic|
         -> Res<()> {
            p.curve_to(
                (num(&x1)?, num(&y1)?),
                (num(&x2)?, num(&y2)?),
                (num(&x3)?, num(&y3)?),
            );
            Ok(())
        },
    );
    engine.register_fn("close_path", |p: &mut BezPath| p.close_path());
    engine.register_fn("is_empty", |p: &mut BezPath| p.is_empty());
    engine.register_fn("len", |p: &mut BezPath| p.elements().len() as INT);
    engine.register_fn("to_svg", |p: &mut BezPath| p.to_svg());
    engine.register_fn("apply_affine", |p: &mut BezPath, a: Affine| {
        p.apply_affine(a);
    });
    engine.register_fn("extend", |p: &mut BezPath, s: Dynamic| -> Res<()> {
        p.extend(shape(&s)?);
        Ok(())
    });

    register_shape_queries::<Rect>(engine);
    register_shape_queries::<RoundedRect>(engine);
    register_shape_queries::<Circle>(engine);
    register_shape_queries::<Ellipse>(engine);
    register_shape_queries::<CircleSegment>(engine);
    register_shape_queries::<BezPath>(engine);

    module(engine, "Stroke", |m| {
        m.set_native_fn("new", |width: Dynamic| -> Res<Stroke> {
            Ok(Stroke::new(num(&width)?))
        });
    });
    engine.register_get("width", |s: &mut Stroke| s.width);
    let cap = |v: &Dynamic| {
        enum_value(v, "Cap", |e| {
            if let EnumValue::Cap(c) = e {
                Some(c)
            } else {
                None
            }
        })
    };
    engine.register_fn(
        "with_caps",
        move |s: &mut Stroke, c: Dynamic| -> Res<Stroke> { Ok(s.clone().with_caps(cap(&c)?)) },
    );
    engine.register_fn(
        "with_start_cap",
        move |s: &mut Stroke, c: Dynamic| -> Res<Stroke> { Ok(s.clone().with_start_cap(cap(&c)?)) },
    );
    engine.register_fn(
        "with_end_cap",
        move |s: &mut Stroke, c: Dynamic| -> Res<Stroke> { Ok(s.clone().with_end_cap(cap(&c)?)) },
    );
    engine.register_fn("with_join", |s: &mut Stroke, j: Dynamic| -> Res<Stroke> {
        let join = enum_value(&j, "Join", |e| {
            if let EnumValue::Join(j) = e {
                Some(j)
            } else {
                None
            }
        })?;
        Ok(s.clone().with_join(join))
    });
    engine.register_fn(
        "with_miter_limit",
        |s: &mut Stroke, limit: Dynamic| -> Res<Stroke> {
            Ok(s.clone().with_miter_limit(num(&limit)?))
        },
    );
    engine.register_fn(
        "with_dashes",
        |s: &mut Stroke, offset: Dynamic, pattern: Array| -> Res<Stroke> {
            let pattern: Vec<f64> = pattern.iter().map(num).collect::<Res<_>>()?;
            if pattern.iter().any(|d| !d.is_finite() || *d < 0.0)
                || pattern.iter().sum::<f64>() <= 0.0
            {
                return error(
                    "dash lengths must be non-negative, and at least one must be positive",
                );
            }
            Ok(s.clone().with_dashes(num(&offset)?, pattern))
        },
    );
}

fn radii(value: &Dynamic) -> Res<RoundedRectRadii> {
    if let Some(array) = value.read_lock::<Array>() {
        if let [tl, tr, br, bl] = array.as_slice() {
            return Ok(RoundedRectRadii::new(
                num(tl)?,
                num(tr)?,
                num(br)?,
                num(bl)?,
            ));
        }
        return error("expected a radius, or an array of 4 radii");
    }
    Ok(RoundedRectRadii::from_single_radius(num(value)?))
}

#[expect(
    clippy::too_many_lines,
    reason = "a flat list of registrations is easiest to scan"
)]
fn register_paints(engine: &mut Engine, resources: &Resources) {
    let byte = |v: &Dynamic| -> Res<u8> {
        let v = int(v)?;
        u8::try_from(v)
            .or_else(|_| error(format!("color components must be in 0..=255, found {v}")))
    };
    module(engine, "Color", move |m| {
        m.set_native_fn(
            "from_rgb8",
            move |r: Dynamic, g: Dynamic, b: Dynamic| -> Res<Color> {
                Ok(Color::from_rgb8(byte(&r)?, byte(&g)?, byte(&b)?))
            },
        );
        m.set_native_fn(
            "from_rgba8",
            move |r: Dynamic, g: Dynamic, b: Dynamic, a: Dynamic| -> Res<Color> {
                Ok(Color::from_rgba8(
                    byte(&r)?,
                    byte(&g)?,
                    byte(&b)?,
                    byte(&a)?,
                ))
            },
        );
        m.set_native_fn("new", |components: Array| -> Res<Color> {
            let c: Vec<f32> = components.iter().map(num_f32).collect::<Res<_>>()?;
            match <[f32; 4]>::try_from(c) {
                Ok(c) => Ok(Color::new(c)),
                Err(_) => error("`Color::new` takes an array of 4 components: [r, g, b, a]"),
            }
        });
        m.set_native_fn("parse", |s: ImmutableString| -> Res<Color> {
            parse_css_color(&s)
        });
        m.set_native_fn("hsl", |h: Dynamic, s: Dynamic, l: Dynamic| -> Res<Color> {
            hsl(num_f32(&h)?, num_f32(&s)?, num_f32(&l)?, 1.0)
        });
        m.set_native_fn(
            "hsla",
            |h: Dynamic, s: Dynamic, l: Dynamic, a: Dynamic| -> Res<Color> {
                hsl(num_f32(&h)?, num_f32(&s)?, num_f32(&l)?, num_f32(&a)?)
            },
        );
        m.set_native_fn(
            "oklch",
            |l: Dynamic, c: Dynamic, h: Dynamic| -> Res<Color> {
                let color =
                    AlphaColor::<Oklch>::new([num_f32(&l)?, num_f32(&c)?, num_f32(&h)?, 1.0]);
                Ok(color.convert())
            },
        );
    });
    engine.register_fn("with_alpha", |c: &mut Color, a: Dynamic| -> Res<Color> {
        Ok(c.with_alpha(num_f32(&a)?))
    });
    engine.register_fn(
        "multiply_alpha",
        |c: &mut Color, a: Dynamic| -> Res<Color> { Ok(c.multiply_alpha(num_f32(&a)?)) },
    );
    engine.register_fn(
        "lerp",
        |c: &mut Color, other: Dynamic, t: Dynamic| -> Res<Color> {
            Ok(c.lerp_rect(color(&other)?, num_f32(&t)?))
        },
    );
    engine.register_fn("lighten", |c: &mut Color, amount: Dynamic| -> Res<Color> {
        let amount = num_f32(&amount)?;
        Ok(c.map_lightness(|l| l + amount))
    });
    engine.register_fn("darken", |c: &mut Color, amount: Dynamic| -> Res<Color> {
        let amount = num_f32(&amount)?;
        Ok(c.map_lightness(|l| l - amount))
    });
    engine.register_fn("to_rgba8", |c: &mut Color| -> Array {
        c.to_rgba8()
            .to_u8_array()
            .into_iter()
            .map(|v| Dynamic::from(INT::from(v)))
            .collect()
    });
    engine.register_get("r", |c: &mut Color| FLOAT::from(c.components[0]));
    engine.register_get("g", |c: &mut Color| FLOAT::from(c.components[1]));
    engine.register_get("b", |c: &mut Color| FLOAT::from(c.components[2]));
    engine.register_get("a", |c: &mut Color| FLOAT::from(c.components[3]));

    let css = || {
        let mut css = Module::new();
        for name in CSS_COLORS.split_whitespace() {
            let css_name = name.replace('_', "").to_lowercase();
            let color = parse_css_color(&css_name).expect("CSS color names are valid");
            css.set_var(name, color);
        }
        css
    };
    engine.register_static_module("css", css().into());
    module(engine, "palette", |m| {
        m.set_sub_module("css", css());
    });

    module(engine, "Gradient", |m| {
        m.set_native_fn(
            "new_linear",
            |start: Dynamic, end: Dynamic| -> Res<Gradient> {
                Ok(Gradient::new_linear(point(&start)?, point(&end)?))
            },
        );
        m.set_native_fn(
            "new_radial",
            |center: Dynamic, radius: Dynamic| -> Res<Gradient> {
                Ok(Gradient::new_radial(point(&center)?, num_f32(&radius)?))
            },
        );
        m.set_native_fn(
            "new_two_point_radial",
            |c0: Dynamic, r0: Dynamic, c1: Dynamic, r1: Dynamic| -> Res<Gradient> {
                Ok(Gradient::new_two_point_radial(
                    point(&c0)?,
                    num_f32(&r0)?,
                    point(&c1)?,
                    num_f32(&r1)?,
                ))
            },
        );
        m.set_native_fn(
            "new_sweep",
            |center: Dynamic, start: Dynamic, end: Dynamic| -> Res<Gradient> {
                Ok(Gradient::new_sweep(
                    point(&center)?,
                    num_f32(&start)?,
                    num_f32(&end)?,
                ))
            },
        );
    });
    engine.register_fn(
        "with_stops",
        |g: &mut Gradient, stops: Array| -> Res<Gradient> {
            let mut g = g.clone();
            g.stops = color_stops(&stops)?;
            Ok(g)
        },
    );
    engine.register_fn(
        "with_extend",
        |g: &mut Gradient, e: Dynamic| -> Res<Gradient> {
            let mut g = g.clone();
            g.extend = extend(&e)?;
            Ok(g)
        },
    );
    engine.register_fn(
        "with_alpha",
        |g: &mut Gradient, a: Dynamic| -> Res<Gradient> { Ok(g.clone().with_alpha(num_f32(&a)?)) },
    );

    let resources = resources.clone();
    module(engine, "Image", move |m| {
        m.set_native_fn("new", move |id: Dynamic| -> Res<ImagePaint> {
            lookup_image(&resources, int(&id)?)
        });
    });
    engine.register_get("id", |i: &mut ImagePaint| i.id);
    engine.register_get("width", |i: &mut ImagePaint| FLOAT::from(i.width));
    engine.register_get("height", |i: &mut ImagePaint| FLOAT::from(i.height));
    engine.register_fn(
        "with_extend",
        |i: &mut ImagePaint, e: Dynamic| -> Res<ImagePaint> {
            let mut i = i.clone();
            i.brush.sampler = i.brush.sampler.with_extend(extend(&e)?);
            Ok(i)
        },
    );
    engine.register_fn(
        "with_x_extend",
        |i: &mut ImagePaint, e: Dynamic| -> Res<ImagePaint> {
            let mut i = i.clone();
            i.brush.sampler = i.brush.sampler.with_x_extend(extend(&e)?);
            Ok(i)
        },
    );
    engine.register_fn(
        "with_y_extend",
        |i: &mut ImagePaint, e: Dynamic| -> Res<ImagePaint> {
            let mut i = i.clone();
            i.brush.sampler = i.brush.sampler.with_y_extend(extend(&e)?);
            Ok(i)
        },
    );
    engine.register_fn(
        "with_quality",
        |i: &mut ImagePaint, q: Dynamic| -> Res<ImagePaint> {
            let quality = enum_value(&q, "ImageQuality", |e| {
                if let EnumValue::Quality(q) = e {
                    Some(q)
                } else {
                    None
                }
            })?;
            let mut i = i.clone();
            i.brush.sampler = i.brush.sampler.with_quality(quality);
            Ok(i)
        },
    );
    engine.register_fn(
        "with_alpha",
        |i: &mut ImagePaint, a: Dynamic| -> Res<ImagePaint> {
            let mut i = i.clone();
            i.brush.sampler = i.brush.sampler.with_alpha(num_f32(&a)?.clamp(0.0, 1.0));
            Ok(i)
        },
    );

    module(engine, "Filter", |m| {
        m.set_native_fn("blur", |std_dev: Dynamic| -> Res<Filter> {
            let s = filter_std_dev(&std_dev)?;
            Ok(blur(s, s))
        });
        m.set_native_fn("blur", |sx: Dynamic, sy: Dynamic| -> Res<Filter> {
            Ok(blur(filter_std_dev(&sx)?, filter_std_dev(&sy)?))
        });
        m.set_native_fn(
            "drop_shadow",
            |dx: Dynamic, dy: Dynamic, std_dev: Dynamic, c: Dynamic| -> Res<Filter> {
                Ok(Filter::from_primitive(FilterPrimitive::DropShadow {
                    dx: num_f32(&dx)?,
                    dy: num_f32(&dy)?,
                    std_deviation: filter_std_dev(&std_dev)?,
                    color: color(&c)?,
                    edge_mode: EdgeMode::None,
                }))
            },
        );
    });
}

fn hsl(h: f32, s: f32, l: f32, a: f32) -> Res<Color> {
    Ok(AlphaColor::<Hsl>::new([h, s * 100.0, l * 100.0, a]).convert())
}

fn extend(value: &Dynamic) -> Res<Extend> {
    enum_value(value, "Extend", |e| {
        if let EnumValue::Extend(x) = e {
            Some(x)
        } else {
            None
        }
    })
}

/// Blur standard deviations are limited, because the cost of a blur grows with it.
const MAX_STD_DEV: f32 = 100.0;

fn filter_std_dev(value: &Dynamic) -> Res<f32> {
    let s = num_f32(value)?;
    if !s.is_finite() || s < 0.0 {
        return error(format!(
            "blur standard deviation must be non-negative, found {s}"
        ));
    }
    Ok(s.min(MAX_STD_DEV))
}

fn blur(sx: f32, sy: f32) -> Filter {
    Filter::from_primitive(FilterPrimitive::GaussianBlur {
        std_deviation_x: sx,
        std_deviation_y: sy,
        edge_mode: EdgeMode::None,
    })
}

/// Reads gradient stops from an array of colors, which are spaced evenly, or of
/// `[offset, color]` pairs.
fn color_stops(stops: &Array) -> Res<ColorStops> {
    if stops.is_empty() {
        return error("a gradient needs at least one color stop");
    }
    let last = (stops.len() - 1).max(1) as f32;
    let stops: Vec<ColorStop> = stops
        .iter()
        .enumerate()
        .map(|(i, stop)| {
            let (offset, c) = if let Some(pair) = stop.read_lock::<Array>() {
                let [offset, c] = pair.as_slice() else {
                    return error("a gradient stop is a color, or an [offset, color] pair");
                };
                (num_f32(offset)?, color(c)?)
            } else {
                (i as f32 / last, color(stop)?)
            };
            Ok(ColorStop {
                offset: offset.clamp(0.0, 1.0),
                color: DynamicColor::from_alpha_color(c),
            })
        })
        .collect::<Res<_>>()?;
    Ok(ColorStops::from(&stops[..]))
}

fn lookup_image(resources: &Resources, id: i64) -> Res<ImagePaint> {
    let store = &mut *resources.borrow_mut();
    let entry = match store.entries.get(&id) {
        Some(Resource::Image(entry)) => entry,
        Some(Resource::Font(_)) => {
            return error(format!(
                "resource {id} is a font, not an image; draw text with it: \
                 `ctx.glyph_run(&Font::new({id}), css::BLACK, Affine::IDENTITY)`"
            ));
        }
        None => return error(store.missing("image", id)),
    };
    store.used.insert(id);
    Ok(ImagePaint {
        id,
        brush: Image {
            image: entry.source.clone(),
            sampler: ImageSampler::new().with_quality(ImageQuality::High),
        },
        width: entry.width,
        height: entry.height,
    })
}

fn fill_rule(value: &Dynamic) -> Res<Fill> {
    enum_value(value, "Fill", |e| {
        if let EnumValue::Fill(f) = e {
            Some(f)
        } else {
            None
        }
    })
}

fn opacity(value: &Dynamic) -> Res<f32> {
    let opacity = num_f32(value)?;
    if !opacity.is_finite() {
        return error(format!(
            "opacity must be a number from 0 to 1, found {opacity}"
        ));
    }
    Ok(opacity.clamp(0.0, 1.0))
}

/// Registers the paint, draw, clip and layer descriptions, built as in Rust with `new` and
/// `with_*` methods.
#[expect(
    clippy::too_many_lines,
    reason = "a flat list of registrations is easiest to scan"
)]
fn register_draws(engine: &mut Engine) {
    module(engine, "Paint", |m| {
        m.set_native_fn("new", |brush: Dynamic| paint(&brush));
        m.set_native_fn("from", |brush: Dynamic| paint(&brush));
    });
    engine.register_fn(
        "with_transform",
        |p: &mut Paint, a: Dynamic| -> Res<Paint> { Ok(p.clone().with_transform(transform(&a)?)) },
    );
    engine.register_fn(
        "with_blend_mode",
        |p: &mut Paint, m: Dynamic| -> Res<Paint> {
            Ok(p.clone().with_blend_mode(blend_mode(&m)?))
        },
    );

    module(engine, "FillDraw", |m| {
        m.set_native_fn("new", |s: Dynamic, p: Dynamic| -> Res<FillDraw> {
            Ok(FillDraw::new(DrawShape::from_value(&s)?, paint(&p)?))
        });
    });
    engine.register_fn(
        "with_transform",
        |d: &mut FillDraw, a: Dynamic| -> Res<FillDraw> {
            Ok(FillDraw {
                transform: transform(&a)?,
                ..d.clone()
            })
        },
    );
    engine.register_fn(
        "with_fill_rule",
        |d: &mut FillDraw, f: Dynamic| -> Res<FillDraw> {
            Ok(FillDraw {
                fill_rule: fill_rule(&f)?,
                ..d.clone()
            })
        },
    );
    engine.register_fn(
        "with_aliasing_threshold",
        |d: &mut FillDraw, t: Dynamic| -> Res<FillDraw> {
            Ok(FillDraw {
                aliasing_threshold: Some(aliasing_threshold(&t)?),
                ..d.clone()
            })
        },
    );

    module(engine, "StrokeDraw", |m| {
        m.set_native_fn(
            "new",
            |s: Dynamic, st: Dynamic, p: Dynamic| -> Res<StrokeDraw> {
                Ok(StrokeDraw::new(
                    DrawShape::from_value(&s)?,
                    stroke(&st)?,
                    paint(&p)?,
                ))
            },
        );
    });
    engine.register_fn(
        "with_transform",
        |d: &mut StrokeDraw, a: Dynamic| -> Res<StrokeDraw> {
            Ok(StrokeDraw {
                transform: transform(&a)?,
                ..d.clone()
            })
        },
    );
    engine.register_fn(
        "with_aliasing_threshold",
        |d: &mut StrokeDraw, t: Dynamic| -> Res<StrokeDraw> {
            Ok(StrokeDraw {
                aliasing_threshold: Some(aliasing_threshold(&t)?),
                ..d.clone()
            })
        },
    );

    module(engine, "Clip", |m| {
        m.set_native_fn("new", |s: Dynamic| -> Res<Clip> {
            DrawShape::from_value(&s).map(Clip::new)
        });
    });
    engine.register_fn("with_fill_rule", |c: &mut Clip, f: Dynamic| -> Res<Clip> {
        Ok(Clip {
            fill_rule: fill_rule(&f)?,
            ..c.clone()
        })
    });
    engine.register_fn(
        "with_aliasing_threshold",
        |c: &mut Clip, t: Dynamic| -> Res<Clip> {
            Ok(Clip {
                aliasing_threshold: Some(aliasing_threshold(&t)?),
                ..c.clone()
            })
        },
    );

    module(engine, "Layer", |m| {
        m.set_native_fn("default", Layer::default);
    });
    engine.register_fn("with_clip", |l: &mut Layer, c: Dynamic| -> Res<Layer> {
        Ok(Layer {
            clip: Some(Clip::from_value(&c)?),
            ..l.clone()
        })
    });
    engine.register_fn(
        "with_blend_mode",
        |l: &mut Layer, m: Dynamic| -> Res<Layer> {
            Ok(Layer {
                blend_mode: blend_mode(&m)?,
                ..l.clone()
            })
        },
    );
    engine.register_fn("with_opacity", |l: &mut Layer, a: Dynamic| -> Res<Layer> {
        Ok(Layer {
            opacity: opacity(&a)?,
            ..l.clone()
        })
    });
    engine.register_fn("with_filter", |l: &mut Layer, f: Filter| Layer {
        filter: Some(f),
        ..l.clone()
    });

    module(engine, "BlurredRoundedRect", |m| {
        m.set_native_fn(
            "new",
            |r: Rect, radius: Dynamic, std_dev: Dynamic, c: Dynamic| -> Res<BlurredRoundedRect> {
                Ok(BlurredRoundedRect {
                    rect: r,
                    radius: num_f32(&radius)?.max(0.0),
                    std_dev: num_f32(&std_dev)?.clamp(0.0, MAX_STD_DEV),
                    color: color(&c)?,
                })
            },
        );
    });
    module(engine, "BlurredRoundedRectDraw", |m| {
        m.set_native_fn("new", BlurredRoundedRectDraw::new);
    });
    engine.register_fn(
        "with_path",
        |d: &mut BlurredRoundedRectDraw, s: Dynamic| -> Res<BlurredRoundedRectDraw> {
            Ok(BlurredRoundedRectDraw {
                path: Some(shape(&s)?),
                ..d.clone()
            })
        },
    );
    engine.register_fn(
        "with_fill_rule",
        |d: &mut BlurredRoundedRectDraw, f: Dynamic| -> Res<BlurredRoundedRectDraw> {
            Ok(BlurredRoundedRectDraw {
                fill_rule: fill_rule(&f)?,
                ..d.clone()
            })
        },
    );
    engine.register_fn(
        "with_inverted",
        |d: &mut BlurredRoundedRectDraw, inverted: bool| BlurredRoundedRectDraw {
            inverted,
            ..d.clone()
        },
    );
    engine.register_fn(
        "with_blend_mode",
        |d: &mut BlurredRoundedRectDraw, m: Dynamic| -> Res<BlurredRoundedRectDraw> {
            Ok(BlurredRoundedRectDraw {
                blend_mode: blend_mode(&m)?,
                ..d.clone()
            })
        },
    );
    engine.register_fn(
        "with_transform",
        |d: &mut BlurredRoundedRectDraw, a: Dynamic| -> Res<BlurredRoundedRectDraw> {
            Ok(BlurredRoundedRectDraw {
                transform: transform(&a)?,
                ..d.clone()
            })
        },
    );
}

fn register_render_context(engine: &mut Engine, resources: &Resources) {
    engine.register_get("width", |c: &mut Ctx| c.0.borrow().width);
    engine.register_get("height", |c: &mut Ctx| c.0.borrow().height);
    engine.register_fn("fill", |c: &mut Ctx, d: FillDraw| -> Res<()> {
        c.0.borrow_mut().fill(&d)
    });
    engine.register_fn("stroke", |c: &mut Ctx, d: StrokeDraw| -> Res<()> {
        c.0.borrow_mut().stroke(&d)
    });
    engine.register_fn(
        "fill_blurred_rounded_rect",
        |c: &mut Ctx, d: BlurredRoundedRectDraw| -> Res<()> {
            c.0.borrow_mut().fill_blurred_rounded_rect(&d)
        },
    );
    engine.register_fn(
        "push_layer",
        |c: &mut Ctx, l: Layer, a: Dynamic| -> Res<()> {
            c.0.borrow_mut().push_layer(&l, transform(&a)?)
        },
    );
    engine.register_fn("pop_layer", |c: &mut Ctx| -> Res<()> {
        c.0.borrow_mut().pop_layer()
    });
    engine.register_fn(
        "push_clip",
        |c: &mut Ctx, clip: Dynamic, a: Dynamic| -> Res<()> {
            let clip = Clip::from_value(&clip)?;
            c.0.borrow_mut().push_clip(&clip, transform(&a)?)
        },
    );
    engine.register_fn("pop_clip", |c: &mut Ctx| -> Res<()> {
        c.0.borrow_mut().pop_clip()
    });

    let res = resources.clone();
    engine.register_fn(
        "glyph_run",
        move |c: &mut Ctx, f: Dynamic, p: Dynamic, a: Dynamic| -> Res<GlyphRun> {
            Ok(GlyphRun {
                ctx: c.clone(),
                font: font_value(&f, &res)?,
                paint: paint(&p)?,
                transform: transform(&a)?,
                font_size: 16.0,
                hint: true,
            })
        },
    );
    engine.register_fn(
        "font_size",
        |r: &mut GlyphRun, size: Dynamic| -> Res<GlyphRun> {
            Ok(GlyphRun {
                font_size: num_f32(&size)?,
                ..r.clone()
            })
        },
    );
    engine.register_fn("hint", |r: &mut GlyphRun, hint: bool| GlyphRun {
        hint,
        ..r.clone()
    });
    engine.register_fn(
        "fill_text",
        |r: &mut GlyphRun, text: Dynamic, origin: Dynamic| -> Res<()> {
            let origin = point(&origin)?;
            r.ctx
                .0
                .borrow_mut()
                .draw_text(r, &text.to_string(), origin, None)
        },
    );
    engine.register_fn(
        "stroke_text",
        |r: &mut GlyphRun, s: Dynamic, text: Dynamic, origin: Dynamic| -> Res<()> {
            let (stroke, origin) = (stroke(&s)?, point(&origin)?);
            r.ctx
                .0
                .borrow_mut()
                .draw_text(r, &text.to_string(), origin, Some(&stroke))
        },
    );
}

/// Registers `Font` and `measure_text`, which need the uploaded fonts to accept a font ID.
fn register_fonts(engine: &mut Engine, resources: &Resources) {
    engine.register_type_with_name::<Font>("Font");
    let font_string = |f: &mut Font| match f.id {
        Some(id) => format!("Font::new({id}) /* {} */", f.name),
        None => format!("Font::default() /* {} */", f.name),
    };
    engine.register_fn("to_string", font_string);
    engine.register_fn("to_debug", font_string);

    let res = resources.clone();
    module(engine, "Font", move |m| {
        m.set_native_fn("new", move |id: Dynamic| -> Res<Font> {
            lookup_font(&res, int(&id)?)
        });
        m.set_native_fn("default", Font::bundled);
    });
    engine.register_get("id", |f: &mut Font| {
        f.id.map_or(Dynamic::UNIT, Dynamic::from_int)
    });
    engine.register_get("name", |f: &mut Font| f.name.to_string());
    type Metric = fn(&Font, f32) -> f64;
    let metrics: [(&str, Metric); 3] = [
        ("ascent", Font::ascent),
        ("descent", Font::descent),
        ("line_height", Font::line_height),
    ];
    for (name, metric) in metrics {
        engine.register_fn(name, move |f: &mut Font, size: Dynamic| -> Res<FLOAT> {
            at_size(&size, |size| metric(f, size))
        });
    }

    engine.register_fn(
        "measure_text",
        |text: Dynamic, size: Dynamic| -> Res<FLOAT> {
            at_size(&size, |size| {
                Font::bundled().measure(&text.to_string(), size)
            })
        },
    );
    let res = resources.clone();
    engine.register_fn(
        "measure_text",
        move |text: Dynamic, size: Dynamic, f: Dynamic| -> Res<FLOAT> {
            let font = font_value(&f, &res)?;
            at_size(&size, |size| font.measure(&text.to_string(), size))
        },
    );
}

/// Returns `measure(size)` for a text size, or zero if `size` is not positive, since text of
/// such a size draws nothing.
fn at_size(size: &Dynamic, measure: impl FnOnce(f32) -> f64) -> Res<FLOAT> {
    let size = num_f32(size)?;
    Ok(if size.is_finite() && size > 0.0 {
        measure(size)
    } else {
        0.0
    })
}

fn lookup_font(resources: &Resources, id: i64) -> Res<Font> {
    let store = &mut *resources.borrow_mut();
    let font = match store.entries.get(&id) {
        Some(Resource::Font(font)) => font.clone(),
        Some(Resource::Image(_)) => {
            return error(format!(
                "resource {id} is an image, not a font; paint with it: \
                 `FillDraw::new(&rect, &Image::new({id}))`"
            ));
        }
        None => return error(store.missing("font", id)),
    };
    store.used.insert(id);
    Ok(font)
}

fn font_value(value: &Dynamic, resources: &Resources) -> Res<Font> {
    if let Some(font) = value.read_lock::<Font>() {
        return Ok(font.clone());
    }
    match value.clone().try_cast::<INT>() {
        Some(id) => lookup_font(resources, id),
        None => error(format!(
            "expected a Font or a font ID, found {}",
            type_name(value)
        )),
    }
}

/// Registers the numeric casts that `x as T` is rewritten into, as in `x.u8()`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "Rust's `as` saturates floats and wraps integers, and scripts' casts do the same"
)]
fn register_casts(engine: &mut Engine) {
    macro_rules! casts {
        ($($ty:ident),*) => {$(
            engine.register_fn(stringify!($ty), |x: INT| x as $ty as INT);
            engine.register_fn(stringify!($ty), |x: FLOAT| x as $ty as INT);
        )*};
    }
    casts!(i8, i16, i32, i128, isize, u8, u16, u32, u64, u128, usize);
    engine.register_fn("i64", |x: INT| x);
    engine.register_fn("i64", |x: FLOAT| x as INT);
    engine.register_fn("f64", |x: INT| x as FLOAT);
    engine.register_fn("f64", |x: FLOAT| x);
    engine.register_fn("f32", |x: INT| FLOAT::from(x as f32));
    engine.register_fn("f32", |x: FLOAT| FLOAT::from(x as f32));
}

#[expect(
    clippy::too_many_lines,
    reason = "a flat list of registrations is easiest to scan"
)]
fn register_math(engine: &mut Engine) {
    let mut consts = Module::new();
    for (name, value) in [
        ("PI", std::f64::consts::PI),
        ("TAU", std::f64::consts::TAU),
        ("E", std::f64::consts::E),
        ("SQRT_2", std::f64::consts::SQRT_2),
        ("FRAC_PI_2", std::f64::consts::FRAC_PI_2),
        ("FRAC_PI_4", std::f64::consts::FRAC_PI_4),
    ] {
        consts.set_var(name, value);
    }
    let mut f64_module = Module::new();
    f64_module.set_sub_module("consts", consts);
    f64_module.set_var("INFINITY", f64::INFINITY);
    f64_module.set_var("EPSILON", f64::EPSILON);
    let f64_module: rhai::Shared<Module> = f64_module.into();
    engine.register_static_module("f64", f64_module.clone());
    let mut std_module = Module::new();
    std_module.set_sub_module("f64", f64_module);
    engine.register_static_module("std", std_module.into());

    macro_rules! unary {
        ($($name:ident),*) => {$(
            engine.register_fn(stringify!($name), |x: INT| (x as FLOAT).$name());
        )*};
    }
    unary!(
        sin, cos, tan, asin, acos, atan, sqrt, exp, ln, to_radians, to_degrees
    );
    register_casts(engine);
    engine.register_fn("to_radians", |x: FLOAT| x.to_radians());
    engine.register_fn("to_degrees", |x: FLOAT| x.to_degrees());
    engine.register_fn("powf", |x: Dynamic, y: Dynamic| -> Res<FLOAT> {
        Ok(num(&x)?.powf(num(&y)?))
    });
    engine.register_fn("powi", |x: Dynamic, n: INT| -> Res<FLOAT> {
        let n = i32::try_from(n).or_else(|_| error("exponent out of range"))?;
        Ok(num(&x)?.powi(n))
    });
    engine.register_fn("atan2", |y: Dynamic, x: Dynamic| -> Res<FLOAT> {
        Ok(num(&y)?.atan2(num(&x)?))
    });
    engine.register_fn("hypot", |x: Dynamic, y: Dynamic| -> Res<FLOAT> {
        Ok(num(&x)?.hypot(num(&y)?))
    });
    engine.register_fn("min", |a: INT, b: FLOAT| (a as FLOAT).min(b));
    engine.register_fn("min", |a: FLOAT, b: INT| a.min(b as FLOAT));
    engine.register_fn("max", |a: INT, b: FLOAT| (a as FLOAT).max(b));
    engine.register_fn("max", |a: FLOAT, b: INT| a.max(b as FLOAT));
    engine.register_fn("clamp", |x: INT, lo: INT, hi: INT| {
        x.clamp(lo.min(hi), hi.max(lo))
    });
    engine.register_fn(
        "clamp",
        |x: Dynamic, lo: Dynamic, hi: Dynamic| -> Res<FLOAT> {
            let (x, lo, hi) = (num(&x)?, num(&lo)?, num(&hi)?);
            Ok(x.clamp(lo.min(hi), hi.max(lo)))
        },
    );
    engine.register_fn("lerp", |a: Dynamic, b: Dynamic, t: Dynamic| -> Res<FLOAT> {
        let (a, b, t) = (num(&a)?, num(&b)?, num(&t)?);
        Ok(a + (b - a) * t)
    });
    engine.register_fn(
        "smoothstep",
        |e0: Dynamic, e1: Dynamic, x: Dynamic| -> Res<FLOAT> {
            let (e0, e1, x) = (num(&e0)?, num(&e1)?, num(&x)?);
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            Ok(t * t * (3.0 - 2.0 * t))
        },
    );
    // Rust names for the float functions that Rhai lacks or names differently.
    engine.register_fn("fract", FLOAT::fract);
    engine.register_fn("ceil", FLOAT::ceil);
    engine.register_fn("trunc", FLOAT::trunc);
    engine.register_fn("signum", FLOAT::signum);
    engine.register_fn("cbrt", FLOAT::cbrt);
    engine.register_fn("log2", FLOAT::log2);
    engine.register_fn("log10", FLOAT::log10);
    engine.register_fn("rem_euclid", |x: FLOAT, y: Dynamic| -> Res<FLOAT> {
        Ok(x.rem_euclid(num(&y)?))
    });
    engine.register_fn("signum", INT::signum);
    engine.register_fn("rem_euclid", |x: INT, y: INT| -> Res<INT> {
        x.checked_rem_euclid(y)
            .map_or_else(|| error("`rem_euclid` by zero"), Ok)
    });
    engine.register_fn("rand", |seed: Dynamic| -> Res<FLOAT> {
        Ok(hash_to_unit(num(&seed)?))
    });
    engine.register_fn("noise", |x: Dynamic| -> Res<FLOAT> {
        Ok(value_noise(num(&x)?, 0.0))
    });
    engine.register_fn("noise", |x: Dynamic, y: Dynamic| -> Res<FLOAT> {
        Ok(value_noise(num(&x)?, num(&y)?))
    });

    // Assignment already copies values, so `clone` only needs to exist for Rust code.
    engine.register_fn("clone", |v: &mut Dynamic| v.clone());
    engine.register_fn("iter", |a: &mut Array| a.clone());
    engine.register_fn("into_iter", |a: Array| a);
    engine.register_fn("rev", |a: &mut Array| -> Array {
        a.iter().rev().cloned().collect()
    });
    engine.register_fn("iter", |r: std::ops::Range<INT>| r);
    engine.register_fn("iter", |r: std::ops::RangeInclusive<INT>| r);
    engine.register_fn("rev", |r: std::ops::Range<INT>| -> Res<Array> {
        let len = r.end.saturating_sub(r.start);
        range_array(r.rev(), len)
    });
    engine.register_fn("rev", |r: std::ops::RangeInclusive<INT>| -> Res<Array> {
        let len = r.end().saturating_sub(*r.start()).saturating_add(1);
        range_array(r.rev(), len)
    });
    engine.register_fn(
        "step_by",
        |r: std::ops::Range<INT>, step: INT| -> Res<Array> {
            let step = usize::try_from(step).ok().filter(|s| *s > 0);
            let Some(step) = step else {
                return error("`step_by` needs a positive step");
            };
            let len = r.end.saturating_sub(r.start) / step as INT;
            range_array(r.step_by(step), len)
        },
    );
}

/// The maximum length of an array created from a range.
const MAX_RANGE_ARRAY: INT = 1_000_000;

fn range_array(values: impl Iterator<Item = INT>, len: INT) -> Res<Array> {
    if len > MAX_RANGE_ARRAY {
        return error(format!(
            "the range is too long (more than {MAX_RANGE_ARRAY} items)"
        ));
    }
    Ok(values.map(Dynamic::from).collect())
}

/// Maps `x` to a pseudo-random number in `0.0..1.0`; the same `x` always gives the same number.
fn hash_to_unit(x: f64) -> f64 {
    let mut h = x.to_bits() ^ 0x9E37_79B9_7F4A_7C15;
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    h ^= h >> 33;
    (h >> 11) as f64 / (1_u64 << 53) as f64
}

/// Smooth 2D value noise in `0.0..=1.0`.
fn value_noise(x: f64, y: f64) -> f64 {
    let (xi, yi) = (x.floor(), y.floor());
    let (xf, yf) = (x - xi, y - yi);
    let corner = |dx: f64, dy: f64| hash_to_unit((xi + dx) * 157.0 + (yi + dy) * 113.0);
    let fade = |t: f64| t * t * (3.0 - 2.0 * t);
    let (u, v) = (fade(xf), fade(yf));
    let top = corner(0.0, 0.0) + (corner(1.0, 0.0) - corner(0.0, 0.0)) * u;
    let bottom = corner(0.0, 1.0) + (corner(1.0, 1.0) - corner(0.0, 1.0)) * u;
    top + (bottom - top) * v
}

/// Formats `args` into a Rust-style format string: `{}` (display), `{:?}` (debug) and `{:.N}`
/// (N decimal places) are supported, and `{{` and `}}` are escapes.
fn rust_format(ctx: &NativeCallContext<'_>, fmt: &str, args: &[Dynamic]) -> Res<String> {
    let mut out = String::with_capacity(fmt.len());
    let mut args = args.iter();
    let mut chars = fmt.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                out.push('{');
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                out.push('}');
            }
            '{' => {
                let spec: String = chars.by_ref().take_while(|&c| c != '}').collect();
                let Some(arg) = args.next() else {
                    return error(format!(
                        "the format string {fmt:?} has more `{{}}` than arguments"
                    ));
                };
                let (name, spec) = spec.split_once(':').unwrap_or((&spec, ""));
                if !name.is_empty() {
                    return error(format!(
                        "named arguments like {{{name}}} are not supported; write {{}} and pass `{name}` as an argument"
                    ));
                }
                if let Some(precision) = spec.strip_prefix('.') {
                    let precision: usize = precision
                        .parse()
                        .or_else(|_| error(format!("unsupported format spec {{:{spec}}}")))?;
                    out.push_str(&format!("{:.*}", precision, num(arg)?));
                } else {
                    out.push_str(&display(ctx, arg, spec == "?"));
                }
            }
            _ => out.push(ch),
        }
    }
    Ok(out)
}

fn display(ctx: &NativeCallContext<'_>, value: &Dynamic, debug: bool) -> String {
    if !debug && let Some(s) = value.read_lock::<ImmutableString>() {
        return s.to_string();
    }
    let name = if debug { "to_debug" } else { "to_string" };
    ctx.call_native_fn::<ImmutableString>(name, (value.clone(),))
        .map_or_else(|_| value.to_string(), |s| s.to_string())
}

fn register_output(engine: &mut Engine, output: &Output) {
    macro_rules! printers {
        ($($arg:ident),*) => {{
            for name in ["println", "eprintln", "eprint"] {
                let output = output.clone();
                engine.register_fn(
                    name,
                    move |ctx: NativeCallContext<'_>, fmt: ImmutableString $(, $arg: Dynamic)*| -> Res<()> {
                        push_output(&output, rust_format(&ctx, &fmt, &[$($arg),*])?);
                        Ok(())
                    },
                );
            }
            // Rhai passes what a `print` function returns to `Engine::on_print`, which adds it to
            // the output.
            engine.register_fn(
                "print",
                |ctx: NativeCallContext<'_>, fmt: ImmutableString $(, $arg: Dynamic)*| -> Res<String> {
                    rust_format(&ctx, &fmt, &[$($arg),*])
                },
            );
            engine.register_fn(
                "format",
                |ctx: NativeCallContext<'_>, fmt: ImmutableString $(, $arg: Dynamic)*| -> Res<String> {
                    rust_format(&ctx, &fmt, &[$($arg),*])
                },
            );
        }};
    }
    printers!();
    printers!(a);
    printers!(a, b);
    printers!(a, b, c);
    printers!(a, b, c, d);
    printers!(a, b, c, d, e);
    printers!(a, b, c, d, e, f);

    let out = output.clone();
    engine.register_fn(
        "dbg",
        move |ctx: NativeCallContext<'_>, value: Dynamic| -> Dynamic {
            push_output(&out, format!("[dbg] {}", display(&ctx, &value, true)));
            value
        },
    );
    engine.register_fn("assert", |cond: bool| -> Res<()> {
        if cond {
            Ok(())
        } else {
            error("assertion failed")
        }
    });
    engine.register_fn(
        "assert",
        |cond: bool, message: ImmutableString| -> Res<()> {
            if cond {
                Ok(())
            } else {
                error(format!("assertion failed: {message}"))
            }
        },
    );
    engine.register_fn("panic", |message: ImmutableString| -> Res<()> {
        error(format!("panicked: {message}"))
    });
}
