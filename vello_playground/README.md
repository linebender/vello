# Vello Playground

A browser playground, in the spirit of [Shadertoy](https://www.shadertoy.com), for drawing 2D
vector scenes with [Vello CPU](../vello_cpu) or [Vello GPU](../vello_gpu). Write a scene on the
left and see it rendered on the right as you type. It is deployed with the other web demos at
<https://linebender.org/vello/playground/>.

## Writing scenes

Scenes are written in [Rhai](https://rhai.rs), a scripting language with Rust-like syntax, against
an API that mirrors Vello's stateless Rust API, in which each call describes a complete draw:

```rust
let center = Point::new(width / 2.0, height / 2.0);
for i in 0..12 {
    let angle = i as f64 / 12.0 * TAU + time;
    let dot = Circle::new(center + Vec2::from_angle(angle) * 100.0, 16.0);
    ctx.fill(FillDraw::new(&dot, Color::hsl(i as f64 * 30.0, 0.75, 0.6)));
}
```

The script runs from the top every frame, with `ctx` (the render context), `width`, `height`,
`time`, `frame`, `mouse` and `mouse_down` in scope. `state` is an object map that keeps its
contents from one frame to the next, such as the points that the user drags; it is cleared when
the code changes or time restarts, and share links don't include it. Common Rust syntax that Rhai
lacks, such as `let mut`, references, type annotations, tuples and `as` casts, is rewritten into
Rhai before the script is compiled, keeping lines and columns intact so that errors point at the
right place. The API button in the playground lists the whole API with runnable snippets. The editor completes
names as you type (or on Ctrl+Space), shows the signature of the call under the cursor, and
shows the docs of a name on hover. These come from the API reference in `src/reference.rs`, which
a test checks against the functions registered with the engine, so new API needs docs to pass.

The [guide](https://linebender.org/vello/playground/learn.html) (`web/learn.html`) teaches the
drawing API chapter by chapter, with live examples that readers can edit; a test runs every one
of them. The [gallery](https://linebender.org/vello/playground/gallery.html) shows the bundled
examples, including scenes such as charts, user interfaces and maps from `scripts/gallery/`, and
opens them in the playground with links such as `#example=bar-chart`.

Uploaded images and fonts get an ID, shown in the Resources panel, which scripts use as
`Image::new(id)` or `Font::new(id)`; images and fonts share one set of IDs. Image 0 is a bundled
photo, and `Font::default()` is the bundled Roboto. Fonts can be TrueType or OpenType files or
collections; text is laid out without shaping. Uploads are kept in the browser's IndexedDB.

The CPU and GPU switch in the preview bar picks the renderer, and is remembered. Vello GPU is the
default, and draws with WebGL2 on an `OffscreenCanvas` in the worker; where that is unavailable,
the playground says so and switches to Vello CPU. Images larger than 4094 pixels on a side are scaled down when
they are uploaded, so that they fit into Vello GPU's image atlas. The guide, the gallery and
embedded scenes always use Vello CPU.

Share copies a link that reproduces the frame on screen: the code, the uploaded resources it uses,
the canvas size and pixel ratio, the time, the frame number, the mouse and the renderer. Everything is
compressed into the URL fragment, so nothing is uploaded anywhere. Opening the link renders at the
shared size until you click the size in the preview bar.

Embed gives the HTML of an iframe that shows the scene on another page, such as docs or a blog
post. The frame loads `embed.html`, which takes the same `#scene=` fragment as share links, or
`#example=` and the ID of a bundled example. By default the scene fills the frame, with playback
controls on hover. `?code` shows an editable example instead, and `?width=` draws the scene at that
width and scales it to the frame, so a frame narrower than planned still shows the whole scene.

## Running locally

The build needs the `wasm32-unknown-unknown` target and the `wasm-bindgen` CLI version from
`Cargo.lock`:

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.115 --locked --force
```

Then build and serve:

```sh
vello_playground/build.sh --serve
# open http://localhost:8000/
```

The script builds this crate for `wasm32-unknown-unknown` with `simd128`, runs `wasm-bindgen`,
and copies `web/` and the bundled image into `$CARGO_TARGET_DIR/vello_playground_web` (default
`target/vello_playground_web`). Options: `--profile dev|release`, `--port <port>`; set
`WASM_BINDGEN` to use a CLI that is not on `PATH`.

The scripting engine also runs natively, which is how its tests run:

```sh
cargo test -p vello_playground
```

## Layout

- `src/` is the engine: `rustish.rs` rewrites Rust syntax into Rhai, `api.rs` registers the Vello
  API, `reference.rs` documents it for the editor, `canvas.rs` wraps the Vello CPU or Vello GPU
  render context with the limits that keep scripts from hanging or crashing the page, and `web.rs`
  holds the `wasm-bindgen` bindings and renders with Vello GPU.
- `scripts/` holds the bundled examples: a tour of the API in `scripts/basics/`, and the gallery
  in `scripts/gallery/`.
- `web/` is the front end, plain ES modules with no build step. Scripts run and render in a Web
  Worker (`worker.js`), which `renderer.js` replaces if it crashes or takes too long. The
  playground is `index.html` and `main.js`; the guide, the gallery and `embed.html` show live
  scenes with `scene.js`. The editor is `editor.js`, with completions and hover docs in `completion.js`.
