// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Vello Playground is a browser playground, in the spirit of Shadertoy, for drawing 2D vector
//! scenes with [Vello CPU](vello_cpu) or Vello GPU.
//!
//! Scenes are written in [Rhai](https://rhai.rs), a scripting language with Rust syntax, against
//! an API that mirrors Vello's Rust API:
//!
//! ```rust
//! use vello_playground::{FrameInputs, Playground};
//!
//! let mut playground = Playground::new();
//! let script = r#"
//!     let circle = Circle::new((width / 2.0, height / 2.0), 20.0);
//!     ctx.fill(FillDraw::new(&circle, css::TOMATO));
//! "#;
//! let info = playground.run(script, &FrameInputs::new(64, 64)).unwrap();
//! assert_eq!(info.draw_calls, 1);
//! let pixmap = playground.render();
//! assert_eq!(pixmap.sample(32, 32).r, 255);
//! ```
//!
//! Scripts can use common Rust syntax that Rhai lacks, such as `let mut`, references, type
//! annotations and tuples; it is rewritten into Rhai before the script is compiled. Each frame,
//! the script runs from the top with these variables in scope:
//!
//! - `ctx`: the render context, with methods such as `fill`, `stroke` and `push_layer`.
//! - `width` and `height`: the size of the canvas in logical pixels.
//! - `time`: seconds since the scene started; `frame`: the frame number.
//! - `mouse`: the pointer position as a `Point`; `mouse_down`: whether a button is pressed.
//! - `state`: an object map whose contents last from one frame to the next, until the script
//!   changes or a frame with number 0 is run.
//!
//! The browser front end lives in the `web` directory of this crate; see the crate README.

mod api;
mod canvas;
mod draw;
#[cfg(any(test, target_arch = "wasm32"))]
mod reference;
mod rustish;
mod values;
#[cfg(target_arch = "wasm32")]
pub mod web;

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use rhai::{AST, Dynamic, Engine, EvalAltResult, Map, ParseError, Position, Scope};
use vello_cpu::kurbo::Point;
use vello_cpu::peniko::ImageAlphaType;
use vello_cpu::{ImageSource, PixelMetadata, Pixmap};

use crate::api::{ImageEntry, Output, Resource, Resources};
use crate::canvas::{Canvas, Ctx, Font};
use crate::rustish::NAMESPACE_SEPARATOR;

/// The maximum number of script operations in one frame, which stops endless loops.
const MAX_OPERATIONS: u64 = 20_000_000;

/// The maximum number of scripts whose `state` is kept. Pages such as the guide run several
/// scripts in one playground, taking turns frame by frame.
const MAX_STATES: usize = 16;

/// The names of the variables that the playground defines for every frame.
const INPUT_NAMES: &[&str] = &[
    "ctx",
    "width",
    "height",
    "time",
    "frame",
    "mouse",
    "mouse_down",
    "pixel_ratio",
    "state",
];

/// A bundled example script.
#[derive(Clone, Copy, Debug)]
pub struct Example {
    /// A short identifier for links, such as `bar-chart`. Identifiers are unique across
    /// [`EXAMPLES`] and [`GALLERY`].
    pub id: &'static str,
    /// The name shown in menus.
    pub name: &'static str,
    /// One sentence about what the example shows.
    pub description: &'static str,
    /// The script source.
    pub source: &'static str,
}

/// Examples that tour the API, one topic each. The first one is shown when the playground
/// opens.
///
/// The "Images" example draws the image with ID 0, which the web front end uploads at startup.
pub const EXAMPLES: &[Example] = &[
    Example {
        id: "hello",
        name: "Hello, Vello!",
        description: "A first scene, with comments that explain how scripts work.",
        source: include_str!("../scripts/basics/hello.rhai"),
    },
    Example {
        id: "flower",
        name: "Animated flower",
        description: "Petals drawn as Bézier paths with transforms, turning over time.",
        source: include_str!("../scripts/basics/flower.rhai"),
    },
    Example {
        id: "gradients",
        name: "Gradients",
        description: "Linear, radial and sweep gradients with each extend mode.",
        source: include_str!("../scripts/basics/gradients.rhai"),
    },
    Example {
        id: "strokes",
        name: "Strokes and dashes",
        description: "Stroke widths, caps, joins and dash patterns.",
        source: include_str!("../scripts/basics/strokes.rhai"),
    },
    Example {
        id: "paths",
        name: "Paths and SVG",
        description: "Paths built point by point or parsed from SVG, and the two fill rules.",
        source: include_str!("../scripts/basics/paths.rhai"),
    },
    Example {
        id: "layers",
        name: "Clips, layers and blending",
        description: "Clip layers, opacity layers and blend modes.",
        source: include_str!("../scripts/basics/layers.rhai"),
    },
    Example {
        id: "images",
        name: "Images",
        description: "Uploaded images drawn at a point, scaled into a rectangle, or used as paint.",
        source: include_str!("../scripts/basics/images.rhai"),
    },
    Example {
        id: "filters",
        name: "Filters and shadows",
        description: "Blurs and drop shadows from filter layers, and fast soft shadows.",
        source: include_str!("../scripts/basics/filters.rhai"),
    },
    Example {
        id: "mouse",
        name: "Mouse and noise",
        description: "A field of strokes, turned by noise, that grow and brighten near the pointer.",
        source: include_str!("../scripts/basics/interactive.rhai"),
    },
];

/// Scenes of the kinds that 2D graphics is typically used for, such as charts, user
/// interfaces, maps and generative art.
///
/// The "User interface" scene draws the image with ID 0.
pub const GALLERY: &[Example] = &[
    Example {
        id: "bar-chart",
        name: "Bar chart",
        description: "Bars that grow in, gridlines, labels, and a tooltip on hover.",
        source: include_str!("../scripts/gallery/bar_chart.rhai"),
    },
    Example {
        id: "line-chart",
        name: "Line chart",
        description: "A smooth curve through data points, a gradient area, and a crosshair.",
        source: include_str!("../scripts/gallery/line_chart.rhai"),
    },
    Example {
        id: "donut-chart",
        name: "Donut chart",
        description: "Annular slices with a legend; the slice under the pointer moves out.",
        source: include_str!("../scripts/gallery/donut_chart.rhai"),
    },
    Example {
        id: "gauges",
        name: "Dashboard gauges",
        description: "Arc gauges with ticks, sweep gradients and needles.",
        source: include_str!("../scripts/gallery/gauges.rhai"),
    },
    Example {
        id: "clock",
        name: "Analog clock",
        description: "A clock face drawn around the origin, with hands that keep time.",
        source: include_str!("../scripts/gallery/clock.rhai"),
    },
    Example {
        id: "ui-kit",
        name: "User interface",
        description: "A card with buttons, a toggle, a slider, checkboxes and a progress bar.",
        source: include_str!("../scripts/gallery/ui_kit.rhai"),
    },
    Example {
        id: "spinners",
        name: "Loading indicators",
        description: "Six spinners and progress indicators driven by time.",
        source: include_str!("../scripts/gallery/spinners.rhai"),
    },
    Example {
        id: "icons",
        name: "Icon set",
        description: "Stroked icons from SVG path data on a 24-unit grid.",
        source: include_str!("../scripts/gallery/icons.rhai"),
    },
    Example {
        id: "map",
        name: "Map with a route",
        description: "Land, roads, a dashed route that moves, and pins with drop shadows.",
        source: include_str!("../scripts/gallery/map.rhai"),
    },
    Example {
        id: "node-graph",
        name: "Node graph",
        description: "Nodes joined by Bézier wires with dots flowing along them.",
        source: include_str!("../scripts/gallery/flowchart.rhai"),
    },
    Example {
        id: "truchet",
        name: "Truchet tiles",
        description: "Generative art from randomly turned tiles of quarter circles.",
        source: include_str!("../scripts/gallery/truchet.rhai"),
    },
    Example {
        id: "typography",
        name: "Typography",
        description: "A poster with gradient, outlined and clipped text.",
        source: include_str!("../scripts/gallery/typography.rhai"),
    },
    Example {
        id: "visualizer",
        name: "Audio visualizer",
        description: "Bars around a pulsing disc, and a waveform clipped to it.",
        source: include_str!("../scripts/gallery/visualizer.rhai"),
    },
];

/// The values a script sees for one frame.
#[derive(Clone, Copy, Debug)]
pub struct FrameInputs {
    /// Width of the render target in device pixels.
    pub width: u16,
    /// Height of the render target in device pixels.
    pub height: u16,
    /// Device pixels per logical pixel. Scripts draw in logical pixels.
    pub pixel_ratio: f64,
    /// Seconds since the scene started.
    pub time: f64,
    /// The number of frames rendered since the scene started.
    pub frame: i64,
    /// Pointer position in logical pixels.
    pub mouse: (f64, f64),
    /// Whether a pointer button is pressed.
    pub mouse_down: bool,
}

impl FrameInputs {
    /// Inputs for the first frame of a `width` by `height` render target, at a pixel ratio of 1.
    pub fn new(width: u16, height: u16) -> Self {
        Self {
            width,
            height,
            pixel_ratio: 1.0,
            time: 0.0,
            frame: 0,
            mouse: (0.0, 0.0),
            mouse_down: false,
        }
    }
}

/// What a script did in a frame that ran successfully.
#[derive(Clone, Debug, Default)]
pub struct FrameInfo {
    /// The number of shapes, images and text runs drawn.
    pub draw_calls: usize,
    /// Lines printed with `println!` and friends.
    pub output: Vec<String>,
    /// Problems that did not stop the script, such as layers that were never popped.
    pub warnings: Vec<String>,
    /// The IDs of the uploaded resources that the script looked up, in increasing order.
    pub resources: Vec<i64>,
}

/// An error that stopped a script from compiling or running.
#[derive(Clone, Debug)]
pub struct ScriptError {
    /// What went wrong.
    pub message: String,
    /// A suggestion for fixing common mistakes, such as Rust syntax that scripts don't support.
    pub hint: Option<String>,
    /// The 1-based line of the error, if known.
    pub line: Option<usize>,
    /// The 1-based column of the error, if known.
    pub column: Option<usize>,
    /// Lines printed before the error.
    pub output: Vec<String>,
}

impl std::fmt::Display for ScriptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(line) = self.line {
            write!(f, "line {line}: ")?;
        }
        f.write_str(&self.message)?;
        if let Some(hint) = &self.hint {
            write!(f, " (hint: {hint})")?;
        }
        Ok(())
    }
}

impl std::error::Error for ScriptError {}

/// Which per-frame inputs a script refers to, which tells the front end when to re-render.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScriptInputs {
    /// The script uses `time` or `frame`, so it should be re-rendered every frame.
    pub animated: bool,
    /// The script uses `mouse` or `mouse_down`, so it should be re-rendered when they change.
    pub interactive: bool,
}

impl ScriptInputs {
    /// Finds the inputs that `source` refers to.
    pub fn of(source: &str) -> Self {
        let mut inputs = Self::default();
        for ident in rustish::identifiers(source) {
            match ident {
                "time" | "frame" => inputs.animated = true,
                "mouse" | "mouse_down" => inputs.interactive = true,
                _ => {}
            }
        }
        inputs
    }
}

struct Compiled {
    source: String,
    ast: AST,
    /// Whether the script refers to `state`, so that its contents need to be kept.
    uses_state: bool,
}

/// Compiles and runs playground scripts, and renders the scenes they draw.
pub struct Playground {
    engine: Engine,
    canvas: Rc<RefCell<Canvas>>,
    resources: Resources,
    output: Output,
    compiled: Option<Compiled>,
    /// The `state` of recently run scripts, by source, least recently run first.
    states: Vec<(String, Dynamic)>,
    pixmap: Pixmap,
    rgba: Vec<u8>,
}

impl std::fmt::Debug for Playground {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Playground")
            .field("canvas", &self.canvas)
            .field("resources", &self.resource_ids())
            .finish_non_exhaustive()
    }
}

impl Default for Playground {
    fn default() -> Self {
        Self::new()
    }
}

impl Playground {
    /// Creates a playground with no resources.
    pub fn new() -> Self {
        let resources = Resources::default();
        let output = Output::default();
        let mut engine = Engine::new();
        engine.set_max_operations(MAX_OPERATIONS);
        engine.set_max_string_size(1 << 20);
        engine.set_max_array_size(1 << 20);
        engine.set_max_map_size(1 << 16);
        // Rhai lowers these limits in debug builds; use its release defaults in every build
        // so that scripts which run on the web also run in debug tests.
        engine.set_max_expr_depths(64, 32);
        engine.set_max_call_levels(64);
        engine.set_strict_variables(true);
        let print_output = output.clone();
        engine.on_print(move |s| api::push_output(&print_output, s.to_owned()));
        let debug_output = output.clone();
        engine.on_debug(move |s, _, _| api::push_output(&debug_output, s.to_owned()));
        api::register(&mut engine, &resources, &output);

        Self {
            engine,
            canvas: Rc::new(RefCell::new(Canvas::new())),
            resources,
            output,
            compiled: None,
            states: Vec::new(),
            pixmap: Pixmap::new(1, 1),
            rgba: Vec::new(),
        }
    }

    /// Adds an image that scripts can draw with `Image::new(id)`, replacing any resource with
    /// the same ID.
    ///
    /// `rgba` holds `width * height` pixels of 8-bit RGBA with straight (not premultiplied)
    /// alpha, row by row.
    pub fn add_image(
        &mut self,
        id: i64,
        width: u16,
        height: u16,
        rgba: Vec<u8>,
    ) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Err("images must be at least 1x1 pixels".into());
        }
        let expected = usize::from(width) * usize::from(height) * 4;
        if rgba.len() != expected {
            return Err(format!(
                "a {width}x{height} image needs {expected} bytes of RGBA data, but {} were given",
                rgba.len()
            ));
        }
        let pixmap = Pixmap::from_parts(
            rgba,
            width,
            height,
            PixelMetadata::new(ImageAlphaType::Alpha, true),
        );
        self.resources.borrow_mut().entries.insert(
            id,
            Resource::Image(ImageEntry {
                source: ImageSource::Pixmap(Arc::new(pixmap)),
                width,
                height,
            }),
        );
        Ok(())
    }

    /// Adds a font that scripts can draw text with through `ctx.glyph_run(&Font::new(id), ..)`,
    /// replacing any resource with the same ID, and returns the font's full name.
    ///
    /// `bytes` holds a TrueType or OpenType font file, or a collection, of which the first font
    /// is used.
    pub fn add_font(&mut self, id: i64, bytes: Vec<u8>) -> Result<String, String> {
        let font = Font::from_bytes(id, bytes)?;
        let name = font.name.to_string();
        self.resources
            .borrow_mut()
            .entries
            .insert(id, Resource::Font(font));
        Ok(name)
    }

    /// Removes the resource with ID `id`, returning whether there was one.
    pub fn remove_resource(&mut self, id: i64) -> bool {
        self.resources.borrow_mut().entries.remove(&id).is_some()
    }

    /// Returns the IDs of the resources that scripts can use, in increasing order.
    pub fn resource_ids(&self) -> Vec<i64> {
        let mut ids: Vec<_> = self.resources.borrow().entries.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// Runs `source` for one frame, recording the scene it draws.
    ///
    /// The script is only recompiled when `source` changes. If it fails, the scene is left
    /// incomplete; call [`render`](Self::render) only after a successful run.
    ///
    /// The script's `state` is kept for the next run of the same `source`, unless that run has
    /// frame number 0, which starts with an empty `state`.
    pub fn run(&mut self, source: &str, inputs: &FrameInputs) -> Result<FrameInfo, ScriptError> {
        self.output.borrow_mut().clear();
        self.resources.borrow_mut().used.clear();
        let compiled = match &self.compiled {
            Some(compiled) if compiled.source == source => compiled,
            _ => {
                self.compiled = None;
                let ast = self
                    .engine
                    .compile_with_scope(
                        &input_scope(None, Map::new().into(), inputs),
                        rustish::rewrite(source),
                    )
                    .map_err(|e| parse_error(&e, source))?;
                self.compiled.insert(Compiled {
                    source: source.to_owned(),
                    ast,
                    uses_state: rustish::identifiers(source).any(|ident| ident == "state"),
                })
            }
        };

        let saved = self
            .states
            .iter()
            .position(|(s, _)| s == source)
            .map(|i| self.states.remove(i).1);
        let state = saved
            .filter(|_| inputs.frame != 0)
            .unwrap_or_else(|| Map::new().into());

        self.canvas
            .borrow_mut()
            .begin_frame(inputs.width, inputs.height, inputs.pixel_ratio);
        let mut scope = input_scope(Some(Ctx(self.canvas.clone())), state, inputs);
        let result = self.engine.run_ast_with_scope(&mut scope, &compiled.ast);
        if compiled.uses_state
            && let Some(state) = scope.get_value::<Dynamic>("state")
        {
            if self.states.len() == MAX_STATES {
                drop(self.states.remove(0));
            }
            self.states.push((source.to_owned(), state));
        }
        let output = std::mem::take(&mut *self.output.borrow_mut());
        if let Err(e) = result {
            return Err(ScriptError {
                output,
                ..runtime_error(&e, source)
            });
        }

        let mut canvas = self.canvas.borrow_mut();
        canvas.end_frame();
        Ok(FrameInfo {
            draw_calls: canvas.draw_calls,
            output,
            warnings: canvas.warnings.clone(),
            resources: self.resources.borrow().used.iter().copied().collect(),
        })
    }

    /// Renders the scene recorded by the last successful [`run`](Self::run).
    pub fn render(&mut self) -> &Pixmap {
        self.canvas.borrow_mut().render(&mut self.pixmap);
        &self.pixmap
    }

    /// Renders like [`render`](Self::render), and returns the pixels as 8-bit RGBA with straight
    /// alpha, as browsers' `ImageData` expects.
    pub fn render_rgba(&mut self) -> &[u8] {
        self.render();
        self.rgba.clear();
        self.rgba.extend_from_slice(self.pixmap.data_as_u8_slice());
        for px in self.rgba.as_chunks_mut::<4>().0 {
            let a = u16::from(px[3]);
            if a != 0 && a != 255 {
                for c in &mut px[..3] {
                    *c = u8::try_from((u16::from(*c) * 255 + a / 2) / a).unwrap_or(u8::MAX);
                }
            }
        }
        &self.rgba
    }
}

/// Returns a scope with the per-frame inputs and `state`. When compiling, `ctx` is `None`, and
/// the scope only declares the variables so that strict variable checking accepts them.
fn input_scope(ctx: Option<Ctx>, state: Dynamic, inputs: &FrameInputs) -> Scope<'static> {
    let mut scope = Scope::new();
    let ratio = if inputs.pixel_ratio.is_finite() && inputs.pixel_ratio > 0.0 {
        inputs.pixel_ratio
    } else {
        1.0
    };
    match ctx {
        Some(ctx) => scope.push("ctx", ctx),
        None => scope.push("ctx", ()),
    };
    scope
        .push("width", f64::from(inputs.width.max(1)) / ratio)
        .push("height", f64::from(inputs.height.max(1)) / ratio)
        .push("pixel_ratio", ratio)
        .push("time", inputs.time)
        .push("frame", inputs.frame)
        .push("mouse", Point::from(inputs.mouse))
        .push("mouse_down", inputs.mouse_down)
        .push("state", state)
        .push_constant("PI", std::f64::consts::PI)
        .push_constant("TAU", std::f64::consts::TAU);
    scope
}

fn position(pos: Position) -> (Option<usize>, Option<usize>) {
    (pos.line(), pos.position())
}

fn parse_error(e: &ParseError, source: &str) -> ScriptError {
    let (line, column) = position(e.position());
    let message = e.err_type().to_string().replace(NAMESPACE_SEPARATOR, "::");
    ScriptError {
        hint: hint(&message, source, line),
        message,
        line,
        column,
        output: Vec::new(),
    }
}

fn runtime_error(e: &EvalAltResult, source: &str) -> ScriptError {
    // Errors inside script functions are wrapped once per call; the innermost error has the
    // most precise position.
    let mut innermost = e;
    while let EvalAltResult::ErrorInFunctionCall(_, _, inner, _) = innermost {
        innermost = inner;
    }
    let mut pos = innermost.position();
    if pos.is_none() {
        pos = e.position();
    }
    let (line, column) = position(pos);
    let message = strip_positions(&e.to_string()).replace(NAMESPACE_SEPARATOR, "::");
    let message = message
        .strip_prefix("Runtime error: ")
        .map_or(message.clone(), str::to_owned);
    ScriptError {
        hint: hint(&message, source, line),
        message,
        line,
        column,
        output: Vec::new(),
    }
}

/// Removes the ` (line 3, position 7)` suffixes that Rhai adds to error messages.
fn strip_positions(message: &str) -> String {
    let mut out = String::with_capacity(message.len());
    let mut rest = message;
    while let Some(start) = rest.find(" (line ") {
        let tail = &rest[start..];
        match tail.find(')') {
            Some(end) if tail[..end].contains(", position ") => {
                out.push_str(&rest[..start]);
                rest = &tail[end + 1..];
            }
            _ => {
                out.push_str(&rest[..start + 7]);
                rest = &tail[7..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// Suggests a fix for common mistakes, mostly Rust features that scripts don't support.
fn hint(message: &str, source: &str, line: Option<usize>) -> Option<String> {
    let line_text = line
        .and_then(|l| source.lines().nth(l.checked_sub(1)?))
        .unwrap_or("");
    let not_found = |name: &str| {
        message.contains(&format!("Function not found: {name} "))
            || message.contains(&format!("Function not found: {name}("))
    };

    let first_line = message.lines().next().unwrap_or("");
    if let Some(name) = first_line.strip_prefix("Variable not found: ")
        && INPUT_NAMES.contains(&name.trim())
    {
        return Some(format!(
            "functions cannot see variables from outside them; pass `{}` as a parameter, as in `fn draw(ctx, time) {{ ... }}`",
            name.trim()
        ));
    }
    if message.contains("Too many operations") {
        return Some(
            "the script ran for too long; check for an endless loop, or draw fewer shapes".into(),
        );
    }
    if line_text.split(" as ").skip(1).any(|rest| {
        let ty: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric())
            .collect();
        !rustish::is_numeric_type(&ty)
    }) {
        return Some("only numeric casts such as `x as f64` or `x as u8` are supported".into());
    }
    for (keyword, advice) in [
        (
            "match",
            "use `switch value { 1 => ..., _ => ... }` instead of `match`",
        ),
        (
            "struct",
            "scripts cannot define structs; use object maps such as `#{ x: 1.0, y: 2.0 }`",
        ),
        (
            "impl",
            "scripts cannot have `impl` blocks; write plain functions instead",
        ),
        (
            "enum",
            "scripts cannot define enums; use constants or strings instead",
        ),
        (
            "use",
            "scripts don't need `use`; the whole API is always in scope",
        ),
    ] {
        if message.contains(&format!("'{keyword}'")) {
            return Some(advice.into());
        }
    }
    if message.contains("Function not found")
        && message.contains("i64")
        && (["sin", "cos", "tan", "sqrt", "abs", "floor", "ceil", "round"]
            .iter()
            .any(|f| not_found(f))
            || message.contains("(f64, i64")
            || message.contains("(i64, f64"))
    {
        return Some(
            "integers and floats don't mix here; write `2.0` instead of `2`, or call `.to_float()`"
                .into(),
        );
    }
    for (names, advice) in [
        (
            &["fill_circle", "draw_circle", "circle"][..],
            "use `ctx.fill(FillDraw::new(&Circle::new((x, y), radius), color))`",
        ),
        (
            &[
                "fill_path",
                "fill_rect",
                "set_paint",
                "set_color",
                "set_fill",
                "fill_style",
                "set_fill_color",
            ][..],
            "the render context keeps no drawing state; pass the shape and paint to each draw: \
             `ctx.fill(FillDraw::new(&shape, color))`",
        ),
        (
            &["stroke_path", "stroke_rect", "set_stroke"][..],
            "the render context keeps no drawing state; pass the shape, stroke and paint to each \
             draw: `ctx.stroke(StrokeDraw::new(&shape, &Stroke::new(2.0), color))`",
        ),
        (
            &["clear", "fill_background", "background"][..],
            "fill a rectangle covering the canvas: \
             `ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), color))`",
        ),
        (
            &[
                "set_transform",
                "transform",
                "reset_transform",
                "translate",
                "rotate",
                "scale",
                "save",
                "restore",
            ][..],
            "the render context keeps no transform; give each draw its own: \
             `FillDraw::new(&shape, color).with_transform(Affine::translate((x, y)))`",
        ),
        (
            &["set_paint_transform", "reset_paint_transform"][..],
            "give the paint its own transform: `Paint::new(gradient).with_transform(transform)`",
        ),
        (
            &["set_fill_rule"][..],
            "set the fill rule on the draw: `FillDraw::new(&shape, color).with_fill_rule(Fill::EvenOdd)`",
        ),
        (
            &["set_line_width", "line_width", "set_stroke_width"][..],
            "pass a stroke to each draw: `ctx.stroke(StrokeDraw::new(&shape, &Stroke::new(width), color))`",
        ),
        (
            &[
                "push_opacity_layer",
                "push_blend_layer",
                "push_filter_layer",
                "push_clip_layer",
            ][..],
            "push a `Layer`: `ctx.push_layer(Layer::default().with_opacity(0.5), Affine::IDENTITY)`",
        ),
        (
            &["push_clip_path"][..],
            "use `ctx.push_clip(&shape, Affine::IDENTITY)`",
        ),
        (
            &["draw_image"][..],
            "fill a rectangle with the image: \
             `ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, image.width, image.height), &image))`",
        ),
        (
            &["fill_text", "stroke_text", "draw_text", "text", "set_font"][..],
            "draw text with a glyph run: \
             `ctx.glyph_run(&Font::default(), color, Affine::IDENTITY).font_size(24.0).fill_text(\"text\", (x, y))`",
        ),
        (
            &["enumerate"][..],
            "scripts iterate with the index second: `for (item, i) in array { ... }`",
        ),
    ] {
        if names.iter().any(|n| not_found(n)) {
            return Some(advice.into());
        }
    }
    None
}

#[cfg(test)]
mod tests;
