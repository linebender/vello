// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! JavaScript bindings for the web front end, which runs them in a Web Worker.

use std::sync::Once;

use js_sys::{Array, Object, Reflect};
use vello_gpu::{
    Resources as GpuResources, WebGlRenderOptions, WebGlRenderTarget, WebGlRenderer,
    WebGlTextureBindings,
};
use wasm_bindgen::prelude::*;
use web_sys::{ImageBitmap, OffscreenCanvas};

use crate::{EXAMPLES, FrameInputs, GALLERY, Playground, ScriptInputs};

#[wasm_bindgen]
extern "C" {
    /// Defined by the worker, which reports the panic and restarts with a fresh module, since
    /// a panic leaves the module in an unknown state.
    #[wasm_bindgen(js_name = velloPlaygroundPanic)]
    fn report_panic(message: String);
}

/// The largest render target or image side, in pixels.
const MAX_SIDE: u32 = 8192;

/// A [`Playground`] for JavaScript.
#[wasm_bindgen]
#[derive(Debug)]
pub struct WasmPlayground {
    inner: Playground,
    /// Vello GPU's renderer, once Vello GPU has been chosen.
    gpu: Option<Gpu>,
}

/// Vello GPU's renderer, which draws to a canvas of its own.
#[derive(Debug)]
struct Gpu {
    canvas: OffscreenCanvas,
    renderer: WebGlRenderer,
    /// The renderer's resources while frames are recorded for Vello CPU. They can only be
    /// created with a renderer, and hold its glyph and image caches.
    parked: Option<GpuResources>,
}

#[wasm_bindgen]
impl WasmPlayground {
    /// Creates a playground, and routes panics to `velloPlaygroundPanic`.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        static HOOK: Once = Once::new();
        HOOK.call_once(|| std::panic::set_hook(Box::new(|info| report_panic(info.to_string()))));
        Self {
            inner: Playground::new(),
            gpu: None,
        }
    }

    /// Chooses the renderer for the frames that are run after this: Vello GPU if `gpu` is
    /// `true`, or Vello CPU.
    ///
    /// Vello GPU draws with WebGL2 on an `OffscreenCanvas`. If that's unavailable, this returns
    /// an error and keeps Vello CPU.
    pub fn set_renderer(&mut self, gpu: bool) -> Result<(), JsError> {
        let mut canvas = self.inner.canvas.borrow_mut();
        if !gpu {
            if let Some(resources) = canvas.use_cpu()
                && let Some(gpu) = &mut self.gpu
            {
                gpu.parked = Some(resources);
            }
            return Ok(());
        }
        if canvas.gpu_frame().is_some() {
            return Ok(());
        }
        let gpu = match &mut self.gpu {
            Some(gpu) => gpu,
            None => {
                let surface = OffscreenCanvas::new(1, 1).map_err(js_error)?;
                let (renderer, resources) = WebGlRenderer::new(&surface)?;
                self.gpu.insert(Gpu {
                    canvas: surface,
                    renderer,
                    parked: Some(resources),
                })
            }
        };
        let resources = gpu
            .parked
            .take()
            .expect("the resources are parked while Vello CPU is in use");
        canvas.use_gpu(resources);
        Ok(())
    }

    /// Adds an image that scripts can draw with `Image::new(id)`; see [`Playground::add_image`].
    pub fn add_image(
        &mut self,
        id: u32,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    ) -> Result<(), JsError> {
        let side = |s: u32| {
            u16::try_from(s)
                .ok()
                .filter(|&s| u32::from(s) <= MAX_SIDE)
                .ok_or_else(|| {
                    JsError::new(&format!(
                        "images must be at most {MAX_SIDE} pixels wide and high"
                    ))
                })
        };
        self.inner
            .add_image(i64::from(id), side(width)?, side(height)?, rgba)
            .map_err(|e| JsError::new(&e))
    }

    /// Adds a font that scripts can draw text with, and returns its name; see
    /// [`Playground::add_font`].
    pub fn add_font(&mut self, id: u32, bytes: Vec<u8>) -> Result<String, JsError> {
        self.inner
            .add_font(i64::from(id), bytes)
            .map_err(|e| JsError::new(&e))
    }

    /// Removes the resource with the given ID, if there is one.
    pub fn remove_resource(&mut self, id: u32) {
        self.inner.remove_resource(i64::from(id));
    }

    /// Runs `source` for one frame and returns an object describing the result.
    ///
    /// On success, the object has `ok: true`, `draw_calls`, `output`, `warnings` and
    /// `resources`. On failure, it has `ok: false`, `message`, `hint`, `line`, `column` and
    /// `output`; the missing values are `undefined`. Both also have `animated` and
    /// `interactive`; see [`ScriptInputs`].
    #[expect(
        clippy::too_many_arguments,
        reason = "plain numbers are cheapest to pass from JavaScript"
    )]
    pub fn run(
        &mut self,
        source: &str,
        width: u32,
        height: u32,
        pixel_ratio: f64,
        time: f64,
        frame: u32,
        mouse_x: f64,
        mouse_y: f64,
        mouse_down: bool,
    ) -> Object {
        let side = |s: u32| u16::try_from(s.clamp(1, MAX_SIDE)).expect("clamped to MAX_SIDE");
        let inputs = FrameInputs {
            width: side(width),
            height: side(height),
            pixel_ratio,
            time,
            frame: i64::from(frame),
            mouse: (mouse_x, mouse_y),
            mouse_down,
        };
        let result = Object::new();
        match self.inner.run(source, &inputs) {
            Ok(info) => {
                set(&result, "ok", true);
                set(&result, "draw_calls", info.draw_calls as f64);
                set(&result, "output", strings(&info.output));
                set(&result, "warnings", strings(&info.warnings));
                let resources: Array = info
                    .resources
                    .iter()
                    .map(|&id| JsValue::from(id as f64))
                    .collect();
                set(&result, "resources", resources);
            }
            Err(e) => {
                set(&result, "ok", false);
                set(&result, "message", e.message);
                set(&result, "hint", e.hint);
                set(&result, "line", e.line.map(|l| l as f64));
                set(&result, "column", e.column.map(|c| c as f64));
                set(&result, "output", strings(&e.output));
            }
        }
        let script_inputs = ScriptInputs::of(source);
        set(&result, "animated", script_inputs.animated);
        set(&result, "interactive", script_inputs.interactive);
        result
    }

    /// Renders the scene drawn by the last successful [`run`](Self::run) with Vello CPU, and
    /// returns its pixels as 8-bit RGBA with straight alpha.
    ///
    /// # Panics
    ///
    /// If Vello GPU is the chosen renderer; use [`render_bitmap`](Self::render_bitmap) instead.
    pub fn render(&mut self) -> Vec<u8> {
        self.inner.render_rgba().to_vec()
    }

    /// Renders the scene drawn by the last successful [`run`](Self::run) with Vello GPU.
    ///
    /// Returns an error if Vello CPU is the chosen renderer, or if rendering fails, for example
    /// because the WebGL context was lost or an image doesn't fit into the image atlas.
    pub fn render_bitmap(&mut self) -> Result<ImageBitmap, JsError> {
        let mut canvas = self.inner.canvas.borrow_mut();
        let (Some(gpu), Some((scene, resources))) = (&mut self.gpu, canvas.gpu_frame()) else {
            return Err(JsError::new("Vello GPU is not the chosen renderer"));
        };
        let (width, height) = (u32::from(scene.width()), u32::from(scene.height()));
        if (gpu.canvas.width(), gpu.canvas.height()) != (width, height) {
            gpu.canvas.set_width(width);
            gpu.canvas.set_height(height);
        }
        gpu.renderer.render(
            scene,
            resources,
            WebGlRenderTarget::DrawingBuffer,
            &WebGlTextureBindings::new(),
            WebGlRenderOptions::default(),
        )?;
        gpu.canvas.transfer_to_image_bitmap().map_err(js_error)
    }
}

impl Default for WasmPlayground {
    fn default() -> Self {
        Self::new()
    }
}

/// Returns the bundled examples as an array of `{ id, name, description, source, gallery }`
/// objects: the API tour first, then the gallery, in which `gallery` is `true`.
#[wasm_bindgen]
pub fn examples() -> Array {
    let tour = EXAMPLES.iter().map(|example| (example, false));
    let gallery = GALLERY.iter().map(|example| (example, true));
    tour.chain(gallery)
        .map(|(example, in_gallery)| {
            let object = Object::new();
            set(&object, "id", example.id);
            set(&object, "name", example.name);
            set(&object, "description", example.description);
            set(&object, "source", example.source);
            set(&object, "gallery", in_gallery);
            object
        })
        .collect()
}

/// Returns the script API reference as an array of `{ kind, owner, name, signature, arity,
/// variadic, returns, doc }` objects, for the editor's completions and hover docs. `kind` is one
/// of `type`, `variable`, `constant`, `function`, `macro`, `method` and `field`; `returns` is
/// `undefined` when the item has no type, and `doc` is empty for an overload of the item before
/// it.
#[wasm_bindgen(js_name = apiReference)]
pub fn api_reference() -> Array {
    crate::reference::items()
        .into_iter()
        .map(|item| {
            let object = Object::new();
            set(&object, "kind", item.kind.as_str());
            set(&object, "owner", item.owner);
            set(&object, "name", item.name);
            set(&object, "signature", item.signature);
            set(&object, "arity", item.arity);
            set(&object, "variadic", item.variadic);
            if let Some(returns) = item.returns {
                set(&object, "returns", returns);
            }
            set(&object, "doc", item.doc);
            object
        })
        .collect()
}

fn set(object: &Object, key: &str, value: impl Into<JsValue>) {
    Reflect::set(object, &key.into(), &value.into()).expect("setting a property of a plain object");
}

fn js_error(error: JsValue) -> JsError {
    JsError::new(&error.as_string().unwrap_or_else(|| format!("{error:?}")))
}

fn strings(lines: &[String]) -> Array {
    lines.iter().map(|line| JsValue::from_str(line)).collect()
}
