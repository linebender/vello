<!-- Instructions

This changelog follows the patterns described here: <https://keepachangelog.com/en/>.

Subheadings to categorize changes are `added, changed, deprecated, removed, fixed, security`.

-->

# Changelog

## [Unreleased]

This release has an [MSRV][] of 1.89.

### Added

- Support for pixmap images (`ImageSource::Pixmap`), which are uploaded into the renderer's image atlas when a scene draws them. Rendering fails with `RenderError::PixmapAtlasAllocation` if a pixmap doesn't fit into the atlas. This also lets bitmap glyphs be drawn without glyph atlas caching, and with transforms that the glyph atlas doesn't support. External textures remain the faster choice for other images.
- Pixmap images that use pad extend, nearest or bilinear sampling, and no tint other than opacity are sampled with the GPU's texture sampler, and no longer require the `full_image_support` feature. This includes bitmap glyphs drawn without glyph atlas caching.
- `RenderSettings::with_glyph_maintenance` and `Resources::maintain_glyphs`, to age the glyph caches once per frame instead of after every render, and a re-export of `GlyphMaintenance`. The setting is kept across `reset_and_shrink`. ([#1788][] by [@AdrianEddy][])

### Changed

- Non-isolated clips (`push_clip`) now constrain the visible area instead of each drawn path. Filters near the edge of a clip take the content outside it into account, and filters and destructive blend modes no longer affect pixels outside it. ([#2113][] by [@LaurenzV][])
- Breaking change: `pop_clip` panics for a clip pushed outside the current layer, and `pop_layer` panics while clips pushed inside the layer are still active. ([#2113][] by [@LaurenzV][])
- Breaking change: `Scene` no longer keeps drawing state. `fill` takes a `FillDraw` and replaces `fill_path` and `fill_rect`, and `stroke` takes a `StrokeDraw` and replaces `stroke_path` and `stroke_rect`. Both hold the shape, the paint as a `PaintRef` and the transform. `glyph_run` takes the paint as a `PaintRef` and the transform. `push_clip` takes a `Clip` and a transform and replaces `push_clip_path` and `push_clip_rect`. Layers are pushed with `push_layer` and a `Layer`, and the state setters and getters, `set_filter_effect`, the `push_*_layer` shortcuts and `save_current_state`, `take_current_state` and `restore_state` have been removed. Unsupported paints and destructive blend modes now panic when drawing instead of when set, and draws and layers with a mask panic. ([#2121][] by [@LaurenzV][])
- Breaking change: `Scene` no longer implements `glifo::DrawSink` and `glifo::GlyphRenderer`. Use `Scene::glyph_run` to draw glyphs. ([#2121][] by [@LaurenzV][])
- Breaking change: Anti-aliasing is disabled per draw or clip with `aliasing_threshold` on `FillDraw`, `StrokeDraw` and `Clip` instead of `set_aliasing_threshold`. Glyphs and blurred rounded rectangles are always anti-aliased. ([#2121][] by [@LaurenzV][])
- Breaking change: `Scene::fill_blurred_rounded_rect` takes a `BlurredRoundedRectDraw`, which holds the `BlurredRoundedRect` with its color, and replaces `Scene::fill_blurred_rounded_rect_in`. Set its path to fill a path with the blurred rounded rectangle. No paint transform is applied to it. ([#2121][] by [@LaurenzV][])
- Breaking change: The stroke is passed in a `StrokeDraw` instead of being set with `set_stroke`. `Stroke::default()` uses round joins and caps, while the previous default stroke used bevel joins and butt caps. ([#2121][] by [@LaurenzV][])
- Glyphs evicted from the atlas by age are cleared at the start of the next render, in one pass per atlas page. On wgpu this makes large evictions much faster. ([#2158][] by [@AdrianEddy][])

### Fixed

- Drop shadows no longer fade out at the edge of the viewport they point towards. ([#2150][] by [@LaurenzV][])
- Blurred rounded rectangles are blurred with a standard deviation of `std_dev` instead of `std_dev / √2`, and are painted up to `3 * std_dev` beyond the rectangle. A negative `std_dev` is treated as zero. ([#2062][] by [@YevheniiKotyrlo][])
- `ClearSettings::Rects` uses the unquantized premultiplied color, as `ClearSettings::Viewport` does, instead of an 8-bit approximation. ([#2154][] by [@AdrianEddy][])
- A render that fails after writing the scene's glyphs into the glyph atlas now ages the glyph cache like any other render, so that glyphs cached by a render that failed can be evicted once later renders no longer draw them. ([#2156][] by [@AdrianEddy][])
- Rendering a scene keeps the cached glyphs that it draws in the glyph atlas, so that a scene encoded once and rendered every frame no longer fails with `RenderError::MissingAtlasEntry`, or draws other glyphs, after 65 to 128 renders. A scene that draws a glyph that is no longer cached now also fails with `RenderError::MissingAtlasEntry` when a pixmap took its slot. ([#2156][] by [@AdrianEddy][])

## [0.5.0][] - 2026-12-07

This release has an [MSRV][] of 1.89.

### Added

- `Scene::reset_with`, which resets a scene to a new size and can free the memory it grew in the same step, configured by `ResetOptions`. ([#2083][] by [@LaurenzV][])
- `TextureBindings::get`, `TextureBindings::contains` and `WebGlTextureBindings::contains` for checking which textures are bound. ([#2082][] by [@nicoburns][])
- Linear filter chains. ([#2092][] by [@LaurenzV][])
- `RenderSettings::with_hint_cache_config` and a re-export of `HintCacheConfig`, which set how many glyph hinting instances the renderer's resources cache. The setting is kept across `Renderer::reset_and_shrink` and `WebGlRenderer::reset_and_shrink`. ([#2102][] by [@grebmeg][])
- `WebGlRenderOptions::flip_y`, which can be disabled so that `readPixels` returns rows top-down. ([#2108][] by [@LaurenzV][])

### Changed

- Breaking change: `Scene::reset_and_resize` and `Scene::reset_and_shrink` have been removed in favor of `Scene::reset_with`. ([#2083][] by [@LaurenzV][])
- The WebGL bootstrap module in `webgl_bootstrap::JS_MODULE` uses computed keys (`["gl"]`) for the property names the renderer reads, so formatters and lint fixes that drop redundant quotes can't expose them to minifiers that rename properties. ([#2086][] by [@grebmeg][])

## [0.4.0][] - 2026-11-11

This release has an [MSRV][] of 1.89.

### Added

- Renderer probing in the wgpu backend through `Renderer::probe`, with the `probe` feature. ([#2008][] by [@LaurenzV][])
- `WebGlRenderer::begin_with_precompiled` adopts the canvas, WebGL context, and shader programs set up by the JavaScript module in `vello_gpu_shaders::webgl_bootstrap::JS_MODULE`, so compilation can start before the WebAssembly module is downloaded and instantiated. Programs that can't be adopted are reported with `WebGlError::IncompatiblePrecompiledShaders`. The module quotes the property names the renderer reads, so it can be bundled with minifiers that rename properties. `vello_gpu_shaders::webgl_bootstrap` is re-exported as `webgl_bootstrap`, and ships TypeScript declarations for the module as `DTS_MODULE`. ([#2014][], [#2031][], [#2042][], [#2070][] by [@grebmeg][], [@LaurenzV][])
- `WebGlRendererInit::is_ready` for non-blocking readiness checks. WebGL initialization now flushes compile commands immediately, so compilation starts even if the caller keeps the main thread busy. ([#2014][] by [@grebmeg][])
- `WebGlRenderer::shader_compilation_stats` reports the number of compiled shaders and the time spent compiling them. ([#1984][] by [@grebmeg][])
- Rendering into an offscreen texture with the WebGL renderer, through `WebGlRenderer::create_texture_target` and `WebGlRenderTarget::Texture`. ([#2027][] by [@LaurenzV][])
- Rendering a scene at an arbitrary, possibly negative, offset in the target through `RenderOptions::offset` and `WebGlRenderOptions::offset`. ([#2029][] by [@LaurenzV][])
- `RenderSettings::with_pipeline_cache` for creating the wgpu pipelines with a `wgpu::PipelineCache`, which can substantially reduce startup times. ([#1981][] by [@taj-p][])
- Binding a `wgpu::ExternalTexture`, such as a multi-planar YCbCr video frame, with `TextureBindings::insert_wgpu_external_texture`, with the `wgpu_external_texture` feature. ([#1995][] by [@grebmeg][])
- The `blurred_rounded_rect`, `full_image_support`, `gradient_sweep` and `wgpu_external_texture` features (enabled by default through `all_shader_features`) for compiling unused paints out of the shaders, which reduces shader compilation time on low-end devices. Using a disabled feature panics at render time. ([#1978][], [#1994][] by [@LaurenzV][])
- Anisotropic Gaussian blur: `FilterPrimitive::GaussianBlur` with a different standard deviation per axis, including blurs along one axis only. ([#1997][] by [@theashraf][])
- `Renderer::reset_and_shrink` and `WebGlRenderer::reset_and_shrink` reset the renderer and its `Resources` and free the textures, buffers and caches they grew for earlier scenes, including all cached glyphs. ([#2078][] by [@LaurenzV][])
- `Scene::reset_and_shrink` resets a scene and frees the memory it grew. ([#2078][] by [@LaurenzV][])
- `Scene::fill_blurred_rounded_rect_in` for painting a blurred rounded rectangle inside an arbitrary path, with an `invert` parameter for painting the inverse (`1 - alpha`) of the blur coverage, enabling inset box shadows. ([#1718][] by [@nicoburns][])

### Changed

- Breaking change: `Renderer` now stores the device and queue, so `Renderer::new` and `Renderer::new_with` take the queue, and `Renderer::render` takes the target as a `RenderTarget` and the target initialization as part of `RenderOptions` instead of the device, queue, render size and views. `WgpuPendingProbe::try_finish` no longer takes the device, and `Renderer::create_depth_texture_view` is now a method. ([#2029][] by [@LaurenzV][])
- Breaking change: `WebGlRenderer::render` takes a `WebGlRenderTarget` and `WebGlRenderOptions` instead of the render size and clear color. ([#2027][], [#2029][] by [@LaurenzV][])
- Breaking change: The fields of `RenderSettings` are now private. Use `RenderSettings::with_level` and `RenderSettings::with_memory_settings` instead. ([#1981][] by [@taj-p][])
- Breaking change: `TextureBindings::remove` returns the removed `TextureBinding` instead of a `TextureView`. ([#1995][] by [@grebmeg][])
- Breaking change: The `invert` parameter of `Scene::fill_blurred_rounded_rect` has been removed. Use `Scene::fill_blurred_rounded_rect_in` with `invert` set to `true` instead. ([#1718][] by [@nicoburns][])
- Breaking change: `WebGlError::ResourceTextureTooLarge` has been removed. The WebGL renderer now reports oversized resource textures as `WebGlError::Render(RenderError::ResourceTextureTooLarge)`, which names the overflowing `ResourceTexture`. ([#2058][] by [@LaurenzV][])
- Breaking change: `MemorySettings::image_atlas_config` has been renamed to `glyph_atlas_config`, as the atlas now only holds cached glyphs. ([#2061][] by [@LaurenzV][])
- Breaking change: `RenderError::MissingImage` has been renamed to `RenderError::MissingAtlasEntry`. ([#2061][] by [@LaurenzV][])
- Breaking change: `ImageSource::OpaqueId`, `ImageSource::opaque_id`, and `ImageSource::opaque_id_with_transparency_hint` have been replaced by the hidden `ImageSource::Atlas`, which is only used internally for glyph caching. Use `ImageSource::external_texture` instead. ([#2061][] by [@LaurenzV][])
- Rendering external textures that cover the whole texture is much faster. ([#1964][] by [@LaurenzV][])
- Radial gradients are cheaper to render. ([#2003][] by [@LaurenzV][])
- Reduced allocations when rendering with the wgpu backend. ([#1915][], [#2024][], [#2051][] by [@HigherOrderLogic][])

### Removed

- Breaking change: Uploading images into the renderer's image atlas. `Renderer::upload_image`, `Renderer::destroy_image`, `Renderer::atlas_texture`, `AtlasWriter`, `WebGlRenderer::upload_image`, `WebGlRenderer::destroy_image`, `WebGlRenderer::atlas_texture`, `WebGlRenderer::atlas_info`, `WebGlAtlasWriter`, `WebGlTextureWithDimensions`, `AtlasTextureInfo`, and `RenderError::AtlasError` have been removed, and `AtlasError`, `AtlasId`, `AtlasLayerDiagnostics`, `AtlasSpaceDiagnostics`, and `ImageId` are no longer re-exported. Bind images as external textures with `ImageSource::external_texture` instead. The atlas is now only used for glyph caching. ([#2061][] by [@LaurenzV][])

### Fixed

- Bilinear and bicubic image sampling near the edges of an image now matches Vello CPU. ([#1963][] by [@LaurenzV][])
- The wgpu renderer returns `RenderError::MissingAtlasEntry` instead of panicking when a scene references an atlas entry that doesn't exist. ([#2034][] by [@LaurenzV][])
- The wgpu renderer returns `RenderError::ResourceTextureTooLarge` instead of panicking when a scene's alpha, paint, gradient or filter data doesn't fit into the supported texture dimensions. ([#2058][] by [@LaurenzV][])
- The WebGL renderer returns `RenderError::ResourceTextureTooLarge` instead of panicking when a scene's filter data doesn't fit into the supported texture dimensions. ([#2058][] by [@LaurenzV][])
- The WebGL renderer recovers after a scene's gradients don't fit into the gradient texture, instead of returning the same error for every following frame. ([#2058][] by [@LaurenzV][])
- A potential division by zero in `clip_color` for gray colors in the `Color` and `Luminosity` blend modes. ([#2000][] by [@zlstringham][])

## [0.3.0][] - 2026-10-02

This release has an [MSRV][] of 1.89.

**As part of this release, "Vello Hybrid" has been renamed into "Vello GPU"**.

### Added

- An `unminified` feature in `vello_gpu_shaders` for readable shader output. ([#1851][] by [@grebmeg][])
- Non-blocking WebGL initialization through `WebGlRenderer::begin` and `begin_with`. ([#1823][] by [@grebmeg][])
- `Scene::push_clip_rect` for non-isolated rectangular clipping. ([#1916][] by [@LaurenzV][])
- Support for `ImageSampler::alpha`. ([#1880][] by [@LaurenzV][])

### Changed

- Breaking change: Renamed the `vello_hybrid` crate to `vello_gpu`. `HybridGlyphRunBackend` is now `GpuGlyphRunBackend`. ([#1883][] by [@grebmeg][], [#1918][] by [@LaurenzV][])
- Breaking change: Updated `wgpu` to v30 and `fearless_simd` to v0.7.0. ([#1909][], [#1853][] by [@LaurenzV][])
- Breaking change: External textures now use `Scene::set_paint`, replacing `draw_texture_rects` and adding support for arbitrary shapes, extend modes, and transparency hints. ([#1812][], [#1813][], [#1824][] by [@LaurenzV][])
- Breaking change: Depth buffering is now optional, with caller-owned depth textures in wgpu and a `use_depth_buffer` argument in WebGL. ([#1808][], [#1810][] by [@grebmeg][])
- Breaking change: Rendering now accepts configurable target clears through `TargetInit` in wgpu and a clear color in WebGL. ([#1869][] by [@LaurenzV][])
- Breaking change: WebGL operations now return structured `WebGlError` results. ([#1892][] by [@LaurenzV][], [#1921][] by [@grebmeg][])
- Breaking change: `RenderSize`, `RenderTargetConfig`, atlas configuration, and related dimensions now use `u16`. ([#1826][], [#1891][] by [@LaurenzV][])
- Breaking change: Image atlases now use individual 2D textures, and `atlas_texture` takes an `AtlasId`. ([#1859][] by [@LaurenzV][])
- Breaking change: WebGL probes now support configurable features, depth-buffer testing, and per-cell statistics. ([#1900][], [#1901][], [#1908][] by [@LaurenzV][])
- Breaking change: Renamed `Scene::pop_clip_path` to `pop_clip`. ([#1942][] by [@LaurenzV][])
- Breaking change: `GlyphRunBuilder::fill_glyphs` and `stroke_glyphs` now return `Result<(), glifo::GlyphRenderError>`. ([#1944][] by [@LaurenzV][])
- Expanded shared type re-exports. ([#1881][] by [@LaurenzV][])
- WebGL context creation now requests `failIfMajorPerformanceCaveat`. ([#1806][] by [@LaurenzV][])
- Bitmap glyphs now consistently use bilinear sampling (`ImageQuality::Medium`) instead of switching to bicubic sampling when downscaled. ([#1970][] by [@LaurenzV][])

### Fixed

- Fully transparent draws are no longer skipped, fixing missing output from filters such as flood effects. ([#1966][] by [@AdrianEddy][], [@LaurenzV][])
- The `std` feature no longer implicitly enables `wgpu`. ([#1822][] by [@taj-p][])
- Safari 15 probe crashes and incorrect filter rendering. ([#1814][], [#1821][] by [@LaurenzV][])
- WebGL hangs on affected Intel GPUs. ([#1830][] by [@LaurenzV][])
- Incorrect layer rendering and probe failures on affected Apple Silicon/Chrome versions. ([#1864][] by [@LaurenzV][])
- Removed an artificial image-sampling offset. ([#1878][] by [@LaurenzV][])
- Gradient cache collisions between premultiplied and unpremultiplied alpha interpolation. ([#1932][] by [@LaurenzV][])
- Draws with non-invertible paint transforms are now skipped. ([#1949][] by [@grebmeg][])
- Resetting a scene now also resets the aliasing threshold. ([#1945][] by [@LaurenzV][])
- Incorrect placement of non-Apple `sbix` glyphs caused by the Apple Color Emoji workaround. ([#1936][] by [@LaurenzV][])
- Incorrect `sbix` glyph placement caused by sign errors in bearing offsets. ([#1939][] by [@LaurenzV][])

### Optimized

- Rectangle rendering. ([#1962][] by [@nicoburns][])
- WebGL strip rendering through indexed instanced draws and `WEBGL_provoking_vertex` support. ([#1805][], [#1827][] by [@LaurenzV][])
- Reduced embedded shader size through compaction and minification. ([#1831][] by [@LaurenzV][], [#1833][], [#1846][] by [@grebmeg][])
- Reduced WebGL state management overhead. ([#1874][], [#1879][], [#1911][] by [@LaurenzV][])
- Reduced wgpu strip-data uploads and strip-storage allocations. ([#1896][], [#1897][] by [@HigherOrderLogic][])
- Rectangle rendering under rectangular clips. ([#1926][] by [@LaurenzV][])

## [0.2.0][] - 2026-08-07

This release has an [MSRV][] of 1.88.

### Added

- Support for sampling from external textures through `Scene::draw_texture_rects` in the `webgl` backend, bringing it to parity with the `wgpu` backend. Textures are bound at render time through the new `WebGlTextureBindings`. ([#1792][] by [@grebmeg][])
- `ProbeResult::statistics`, `ProbeStatistics`, and `ProbeFeature` for diagnosing which renderer-probe features and pixels differ from the reference output. ([#1779][] by [@LaurenzV][])
- `PROBE_ELEMENTS` for inspecting the active features used by the WebGL compatibility probe. ([#1801][] by [@LaurenzV][])

### Changed

- Breaking change: `Renderer::new`, `Renderer::new_with`, `WebGlRenderer::new`, and `WebGlRenderer::new_with` now return the renderer and its associated `Resources` as a tuple. `Resources` can no longer be constructed directly and must only be used with the renderer instance that generated it. ([#1794][] by [@LaurenzV][])
- Breaking change: `Scene::new_with` now takes a `Level` instead of `RenderSettings`. ([#1794][] by [@LaurenzV][])
- Breaking change: `WebGlRenderer::render` and `WebGlRenderer::render_to_atlas` now take `WebGlTextureBindings`, providing the external textures referenced by the scene. Pass `&WebGlTextureBindings::new()` if the scene does not use any. ([#1792][] by [@grebmeg][])
- Breaking change: Image-atlas allocation errors now include allocation and free-space diagnostics, while intermediate-texture failures use the new `IntermediateTextureError` variants for oversized allocations and texture-count limits. ([#1778][] by [@grebmeg][])

### Fixed

- Image tints with zero opacity now make the image fully transparent. ([#1791][] by [@LaurenzV][])
- WebGL image-atlas allocation and growth on Mali-G52 GPUs, avoiding application-not-responding errors. ([#1800][] by [@grebmeg][])

### Optimized

- WebGL intermediate textures are destroyed before resized replacements are allocated, reducing peak texture memory while render targets grow. ([#1781][] by [@LaurenzV][])

## [0.1.0][] - 2026-07-29

This release has an [MSRV][] of 1.88.

### Added

- Inverse blurred rounded rectangles through the new `invert` parameter on `Scene::fill_blurred_rounded_rect`, enabling inset box shadows. ([#1715][] by [@nicoburns][])
- `Resources::new_with_config` for configuring the image and glyph atlas used by resources. ([#1750][] by [@grebmeg][])
- `FilterPrimitive::DropShadowOnly` for rendering a drop shadow without compositing the original input over it. ([#1763][] by [@LaurenzV][])
- `Scene::reset_and_resize`, allowing a scene to be reused after its target size changes. ([#1769][] by [@LaurenzV][])

### Changed

- Breaking change: `WebGlRenderer::probe` is now asynchronous. It returns a `WebGlPendingProbe`, which can be polled with `try_finish`, avoiding a synchronous GPU-to-CPU readback stall and providing specific WebGL error codes on failure. ([#1671][], [#1735][] by [@LaurenzV][])
- Breaking change: Vello Hybrid's core scene scheduling and rendering architecture has been rewritten, removing coarse rasterization. The rewrite improves layer performance, allows filter output beyond the root viewport, reduces memory use for filter-heavy scenes, and removes the need for scene constraints. ([#1759][] by [@LaurenzV][])
- Breaking change: `RenderSettings` now contains `MemorySettings`, with separate image-atlas and intermediate-layer configuration. `SceneConstraints` and `RenderError::SlotsExhausted` have been removed, and `LayersConfig` allows applications to limit and tune intermediate textures. ([#1759][] by [@LaurenzV][])
- WebGL APIs are now exported whenever the `webgl` feature is enabled, including on non-Wasm targets. ([#1682][] by [@jesses-canva][])
- Relaxed the minimum versions of `wasm-bindgen`-related dependencies. ([#1683][] by [@LaurenzV][])

### Fixed

- Opaque image rendering when blend modes or masks are active. ([#1697][] by [@LaurenzV][])
- Gaussian blur strength changing abruptly at decimation thresholds. ([#1720][] by [@grebmeg][])
- Fast rectangle rendering at the maximum `u16` coordinates. ([#1666][] by [@dipeshbabu][])
- WebGL renderer resources are now deleted when dropped instead of relying on garbage collection, allowing renderers to be recreated safely after context loss. ([#1674][] by [@LaurenzV][])
- WebGL probing after rendering filter layers no longer corrupts the renderer's atlas state. ([#1734][] by [@LaurenzV][])

### Optimized

- Image-atlas textures and intermediate filter/layer textures are allocated lazily, substantially reducing initial GPU memory use for scenes that do not use images, layers, or filters. ([#1747][], [#1757][], [#1759][] by [@grebmeg][], [@LaurenzV][])
- Clip-path intersection by skipping rows outside the paths' shared vertical extent and locating the first relevant strip with binary search. ([#1690][], [#1691][] by [@LaurenzV][])
- Gradient lookup-table generation. ([#1726][] by [@LaurenzV][])
- Rendering opaque `peniko::ImageData` by computing and retaining its transparency hint during conversion. ([#1760][] by [@tronical][])

## [0.0.9][] - 2026-05-30

This release has an [MSRV][] of 1.88.

### Fixed

- WebGL rendering on certain Adreno GPUs. ([#1619][], [#1620][], [#1659][] by [@LaurenzV][], [@grebmeg][])
- Rendering of glyphs with complex paints. ([#1668][] by [@LaurenzV][])
- Rendering of paths with high winding counts. ([#1673][] by [@b0nes164][])

## [0.0.8][] - 2026-05-15

This release has an [MSRV][] of 1.88.

### Added

- Support for sampling from external textures through `Scene::draw_texture_rects`. ([#1552][] by [@tomcur][])
  
  This method can sample many regions from a texture at once, allowing the texture to be used as an atlas.
  You bind the textures at render-time (as opposed to scene-construction time), allowing drawing of quickly-changing textures without interning them into the renderer.

  External textures are not yet supported by the `webgl` backend.

- Bicubic image sampling in the sparse shader path, improving high-quality image rendering. ([#1557][] by [@waywardmonkeys][])
- `WebGlRenderer::probe` behind the `probe` feature to sanity-check WebGL device compatibility by rendering a small reference scene and comparing the output. ([#1596][] by [@LaurenzV][])
- `render_decoration` on glyph run builders for rendering text decorations with skip-ink behavior. ([#1592][] by [@taj-p][])
- Support for rendering VARC glyphs in text paths. ([#1594][] by [@nicoburns][], [@oscargus][])
- Support for synthetic font emboldening in text glyph runs via `GlyphRunBuilder::font_embolden` and `glifo::FontEmbolden`. ([#1628][] by [@jrmoulton][])

### Changed

- Updated `wgpu` to v29. ([#1534][] by [@nicoburns][])
- Migrated text rendering to `glifo`; renderer resources are now managed through `Resources`, which must be passed to text, image upload, and render operations such as `Scene::glyph_run`, `Renderer::render`, and `Renderer::upload_image`. ([#1562][] by [@LaurenzV][])
- Renamed image transparency hint APIs from `may_have_opacities` and `*_opacity_hint` to `may_have_transparency` and `*_transparency_hint`. ([#1613][] by [@upsuper][])
- `Renderer::destroy_image` and `WebGlRenderer::destroy_image` now take `&mut Resources` instead of `&mut ImageCache`, allowing clients to destroy images through the public resource container. ([#1580][] by [@LaurenzV][])
- `TextureBindings` now owns `wgpu::TextureView`s, allowing bindings to be held across frames more easily.
  `insert` now takes a `TextureView` by value and `remove` returns the removed view if present. ([#1639][] by [@tomcur][])

### Removed

- Experimental `vello_api` integration and `api` module. ([#1602][] by [@waywardmonkeys][])
- Support for recordings.
  This decision was made due to a number of downsides that came with the implementation.
  See the corresponding PR and Zulip thread for more information. ([#1611][] by [@LaurenzV][])

### Fixed

- Rendering of rare degenerate radial gradients with undefined regions, which should render those regions transparent. ([#1529][] by [@LaurenzV][])
- Incorrect rendering of filter layers containing nested clip layers. ([#1541][] by [@LaurenzV][])
- Incorrect rendering when a background-clearing optimization ran after filter layers had been used. ([#1526][] by [@LaurenzV][])
- `SceneConstraints::default_blending_only()` now allows non-default blend modes inside nested layers, while still rejecting them on the root layer. ([#1554][] by [@LaurenzV][])
- Draw ordering for fast-path strips scheduled after nested layers when default blending constraints are enabled. ([#1555][] by [@LaurenzV][], [@taj-p][])
- Atlas configuration is now clamped to backend device limits, allowing `RenderSettings::default()` and oversized atlas settings to work on more devices. ([#1568][] by [@LaurenzV][])
- `wgpu` render targets are cleared before drawing, fixing stale pixels in transparent or untouched regions when rendering into reused offscreen targets. ([#1572][] by [@waywardmonkeys][])
- Bicubic image sampling now clamps sparse shader results correctly, avoiding invalid premultiplied color values. ([#1573][] by [@waywardmonkeys][])
- Stroked glyph rendering when scaled glyph runs absorb the transform into the font size, preserving the expected stroke width. ([#1576][] by [@LaurenzV][])
- COLR glyph rendering, including glyphs using non-default blend modes. ([#1584][] by [@LaurenzV][])
- `WebGlRenderer` construction no longer leaks framebuffer state, fixing a panic when creating a second WebGL renderer. ([#1603][] by [@LaurenzV][])
- Blur and filter shader compatibility on some mobile GPUs. ([#1601][], [#1612][] by [@LaurenzV][])
- Feature gating so `probe` no longer enables `std`, and `std` no longer implies `wgpu`, preserving WebGL-only configurations. ([#1614][] by [@LaurenzV][])

### Optimized

- Native WebGL rendering now avoids an intermediate framebuffer, improving performance especially for low-complexity scenes. ([#1546][] by [@LaurenzV][])
- Rectangle rendering, including large anti-aliased rectangles, clipped axis-aligned `fill_rect` calls, and blurred rounded rectangles. ([#1565][], [#1586][] by [@LaurenzV][], [#1610][] by [@waywardmonkeys][])
- Filter rendering by applying scissor rectangles to filter passes and intermediate layers. ([#1566][], [#1567][] by [@LaurenzV][])
- Rendering of opaque strips by adding a front-to-back opaque pass with depth testing to reduce overdraw. ([#1577][] by [@taj-p][])

## [0.0.7][] - 2026-03-24

This release has an [MSRV][] of 1.92.

### Added

- Initial support for filter effects. ([#1494][] by [@LaurenzV][])
- `render_to_atlas` and `write_to_atlas` APIs for glyph caching. ([#1458][] by [@grebmeg][])
- `push_blend_layer`, `push_opacity_layer` and `push_mask_layer` methods to `Scene`. ([#1420][] by [@grebmeg][])
- Scene constraints for conditionally achieving better rendering performance. ([#1476][] by [@taj-p][])
- Support for image tinting. ([#1460][] by [@grebmeg][])

### Changed

- Updated `wgpu` to v28. ([#1492][] by [@xStrom][])
- Made text rendering an optional feature. ([#1455][] by [@LaurenzV][])

### Fixed

- Rendering artifacts sometimes present along the seam in sweep gradients by improving numerical robustness around the seam. ([#1352][] by [@tomcur][])
- Incorrect handling of scenes with many complex paints. ([#1467][] by [@taj-p][])

### Optimized

- Rendering axis-aligned rectangles. ([#1482][] by [@LaurenzV][])
- Rendering of opaque full-tile images. ([#1461][] by [@grebmeg][])
- Layer blending for src-over compositing. ([#1436][] by [@LaurenzV][])
- Coarse rasterization and scheduling of scenes without layers. ([#1454][] by [@LaurenzV][])
- Scenes with many changing gradients. ([#1496][] by [@LaurenzV][])

## [0.0.6][] - 2026-01-15

This release has an [MSRV][] of 1.88.

### Changed

- Breaking change: Updated Peniko to [v0.6.0](https://github.com/linebender/peniko/releases/tag/v0.6.0). ([#1349][] by [@DJMcNab][])
  - This also updates Kurbo to [v0.13.0](https://github.com/linebender/kurbo/releases/tag/v0.13.0).
- Upgraded Skrifa to v0.40.0. ([#1353][] by [@waywardmonkeys][])
- Upgraded Hashbrown to v0.16.1. ([#1354][] by [@waywardmonkeys][])

See also the [vello_cpu 0.0.6](../vello_cpu/CHANGELOG.md#006---2026-01-15) and [vello_common 0.0.6](../vello_common/CHANGELOG.md#006---2026-01-15) releases.

## [0.0.5][] - 2026-01-08

This release has an [MSRV][] of 1.88.

### Added

- The `Scene` now contains a `push_clip_path` and `pop_clip_path` method for performing non-isolated clipping. ([#1203][] by [@LaurenzV])

See also the [vello_cpu 0.0.5](../vello_cpu/CHANGELOG.md#005---2026-01-08) and [vello_common 0.0.5](../vello_common/CHANGELOG.md#005---2026-01-08) releases.

## [0.0.4][] - 2025-10-17

This release has an [MSRV][] of 1.86.

This is the initial release. No changelog was kept for this release.

See also the [vello_cpu 0.0.4](../vello_cpu/CHANGELOG.md#004---2025-10-17) and [vello_common 0.0.4](../vello_common/CHANGELOG.md#004---2025-10-17) releases.

[@DJMcNab]: https://github.com/DJMcNab
[@AdrianEddy]: https://github.com/AdrianEddy
[@b0nes164]: https://github.com/b0nes164
[@dipeshbabu]: https://github.com/dipeshbabu
[@grebmeg]: https://github.com/grebmeg
[@HigherOrderLogic]: https://github.com/HigherOrderLogic
[@jesses-canva]: https://github.com/jesses-canva
[@jrmoulton]: https://github.com/jrmoulton
[@LaurenzV]: https://github.com/LaurenzV
[@nicoburns]: https://github.com/nicoburns
[@oscargus]: https://github.com/oscargus
[@taj-p]: https://github.com/taj-p
[@theashraf]: https://github.com/theashraf
[@tomcur]: https://github.com/tomcur
[@tronical]: https://github.com/tronical
[@upsuper]: https://github.com/upsuper
[@waywardmonkeys]: https://github.com/waywardmonkeys
[@xStrom]: https://github.com/xStrom
[@YevheniiKotyrlo]: https://github.com/YevheniiKotyrlo
[@zlstringham]: https://github.com/zlstringham

[#1203]: https://github.com/linebender/vello/pull/1203
[#1349]: https://github.com/linebender/vello/pull/1349
[#1352]: https://github.com/linebender/vello/pull/1352
[#1353]: https://github.com/linebender/vello/pull/1353
[#1354]: https://github.com/linebender/vello/pull/1354
[#1420]: https://github.com/linebender/vello/pull/1420
[#1436]: https://github.com/linebender/vello/pull/1436
[#1454]: https://github.com/linebender/vello/pull/1454
[#1455]: https://github.com/linebender/vello/pull/1455
[#1458]: https://github.com/linebender/vello/pull/1458
[#1460]: https://github.com/linebender/vello/pull/1460
[#1461]: https://github.com/linebender/vello/pull/1461
[#1467]: https://github.com/linebender/vello/pull/1467
[#1476]: https://github.com/linebender/vello/pull/1476
[#1482]: https://github.com/linebender/vello/pull/1482
[#1492]: https://github.com/linebender/vello/pull/1492
[#1494]: https://github.com/linebender/vello/pull/1494
[#1496]: https://github.com/linebender/vello/pull/1496
[#1526]: https://github.com/linebender/vello/pull/1526
[#1529]: https://github.com/linebender/vello/pull/1529
[#1534]: https://github.com/linebender/vello/pull/1534
[#1541]: https://github.com/linebender/vello/pull/1541
[#1546]: https://github.com/linebender/vello/pull/1546
[#1554]: https://github.com/linebender/vello/pull/1554
[#1555]: https://github.com/linebender/vello/pull/1555
[#1552]: https://github.com/linebender/vello/pull/1552
[#1557]: https://github.com/linebender/vello/pull/1557
[#1562]: https://github.com/linebender/vello/pull/1562
[#1565]: https://github.com/linebender/vello/pull/1565
[#1566]: https://github.com/linebender/vello/pull/1566
[#1567]: https://github.com/linebender/vello/pull/1567
[#1568]: https://github.com/linebender/vello/pull/1568
[#1572]: https://github.com/linebender/vello/pull/1572
[#1573]: https://github.com/linebender/vello/pull/1573
[#1576]: https://github.com/linebender/vello/pull/1576
[#1577]: https://github.com/linebender/vello/pull/1577
[#1580]: https://github.com/linebender/vello/pull/1580
[#1584]: https://github.com/linebender/vello/pull/1584
[#1586]: https://github.com/linebender/vello/pull/1586
[#1592]: https://github.com/linebender/vello/pull/1592
[#1594]: https://github.com/linebender/vello/pull/1594
[#1596]: https://github.com/linebender/vello/pull/1596
[#1601]: https://github.com/linebender/vello/pull/1601
[#1602]: https://github.com/linebender/vello/pull/1602
[#1603]: https://github.com/linebender/vello/pull/1603
[#1610]: https://github.com/linebender/vello/pull/1610
[#1611]: https://github.com/linebender/vello/pull/1611
[#1612]: https://github.com/linebender/vello/pull/1612
[#1613]: https://github.com/linebender/vello/pull/1613
[#1614]: https://github.com/linebender/vello/pull/1614
[#1619]: https://github.com/linebender/vello/pull/1619
[#1620]: https://github.com/linebender/vello/pull/1620
[#1628]: https://github.com/linebender/vello/pull/1628
[#1639]: https://github.com/linebender/vello/pull/1639
[#1659]: https://github.com/linebender/vello/pull/1659
[#1668]: https://github.com/linebender/vello/pull/1668
[#1666]: https://github.com/linebender/vello/pull/1666
[#1671]: https://github.com/linebender/vello/pull/1671
[#1673]: https://github.com/linebender/vello/pull/1673
[#1674]: https://github.com/linebender/vello/pull/1674
[#1682]: https://github.com/linebender/vello/pull/1682
[#1683]: https://github.com/linebender/vello/pull/1683
[#1690]: https://github.com/linebender/vello/pull/1690
[#1691]: https://github.com/linebender/vello/pull/1691
[#1697]: https://github.com/linebender/vello/pull/1697
[#1715]: https://github.com/linebender/vello/pull/1715
[#1718]: https://github.com/linebender/vello/pull/1718
[#1720]: https://github.com/linebender/vello/pull/1720
[#1726]: https://github.com/linebender/vello/pull/1726
[#1734]: https://github.com/linebender/vello/pull/1734
[#1735]: https://github.com/linebender/vello/pull/1735
[#1747]: https://github.com/linebender/vello/pull/1747
[#1750]: https://github.com/linebender/vello/pull/1750
[#1757]: https://github.com/linebender/vello/pull/1757
[#1759]: https://github.com/linebender/vello/pull/1759
[#1760]: https://github.com/linebender/vello/pull/1760
[#1763]: https://github.com/linebender/vello/pull/1763
[#1769]: https://github.com/linebender/vello/pull/1769
[#1778]: https://github.com/linebender/vello/pull/1778
[#1779]: https://github.com/linebender/vello/pull/1779
[#1781]: https://github.com/linebender/vello/pull/1781
[#1788]: https://github.com/linebender/vello/pull/1788
[#1791]: https://github.com/linebender/vello/pull/1791
[#1792]: https://github.com/linebender/vello/pull/1792
[#1794]: https://github.com/linebender/vello/pull/1794
[#1800]: https://github.com/linebender/vello/pull/1800
[#1801]: https://github.com/linebender/vello/pull/1801
[#1805]: https://github.com/linebender/vello/pull/1805
[#1806]: https://github.com/linebender/vello/pull/1806
[#1808]: https://github.com/linebender/vello/pull/1808
[#1810]: https://github.com/linebender/vello/pull/1810
[#1812]: https://github.com/linebender/vello/pull/1812
[#1813]: https://github.com/linebender/vello/pull/1813
[#1814]: https://github.com/linebender/vello/pull/1814
[#1821]: https://github.com/linebender/vello/pull/1821
[#1822]: https://github.com/linebender/vello/pull/1822
[#1823]: https://github.com/linebender/vello/pull/1823
[#1824]: https://github.com/linebender/vello/pull/1824
[#1826]: https://github.com/linebender/vello/pull/1826
[#1827]: https://github.com/linebender/vello/pull/1827
[#1830]: https://github.com/linebender/vello/pull/1830
[#1831]: https://github.com/linebender/vello/pull/1831
[#1833]: https://github.com/linebender/vello/pull/1833
[#1846]: https://github.com/linebender/vello/pull/1846
[#1851]: https://github.com/linebender/vello/pull/1851
[#1853]: https://github.com/linebender/vello/pull/1853
[#1859]: https://github.com/linebender/vello/pull/1859
[#1864]: https://github.com/linebender/vello/pull/1864
[#1869]: https://github.com/linebender/vello/pull/1869
[#1874]: https://github.com/linebender/vello/pull/1874
[#1878]: https://github.com/linebender/vello/pull/1878
[#1879]: https://github.com/linebender/vello/pull/1879
[#1880]: https://github.com/linebender/vello/pull/1880
[#1881]: https://github.com/linebender/vello/pull/1881
[#1883]: https://github.com/linebender/vello/pull/1883
[#1891]: https://github.com/linebender/vello/pull/1891
[#1892]: https://github.com/linebender/vello/pull/1892
[#1896]: https://github.com/linebender/vello/pull/1896
[#1897]: https://github.com/linebender/vello/pull/1897
[#1900]: https://github.com/linebender/vello/pull/1900
[#1901]: https://github.com/linebender/vello/pull/1901
[#1908]: https://github.com/linebender/vello/pull/1908
[#1909]: https://github.com/linebender/vello/pull/1909
[#1911]: https://github.com/linebender/vello/pull/1911
[#1915]: https://github.com/linebender/vello/pull/1915
[#1916]: https://github.com/linebender/vello/pull/1916
[#1918]: https://github.com/linebender/vello/pull/1918
[#1921]: https://github.com/linebender/vello/pull/1921
[#1926]: https://github.com/linebender/vello/pull/1926
[#1932]: https://github.com/linebender/vello/pull/1932
[#1936]: https://github.com/linebender/vello/pull/1936
[#1939]: https://github.com/linebender/vello/pull/1939
[#1942]: https://github.com/linebender/vello/pull/1942
[#1944]: https://github.com/linebender/vello/pull/1944
[#1945]: https://github.com/linebender/vello/pull/1945
[#1949]: https://github.com/linebender/vello/pull/1949
[#1962]: https://github.com/linebender/vello/pull/1962
[#1963]: https://github.com/linebender/vello/pull/1963
[#1964]: https://github.com/linebender/vello/pull/1964
[#1966]: https://github.com/linebender/vello/pull/1966
[#1970]: https://github.com/linebender/vello/pull/1970
[#1978]: https://github.com/linebender/vello/pull/1978
[#1981]: https://github.com/linebender/vello/pull/1981
[#1984]: https://github.com/linebender/vello/pull/1984
[#1994]: https://github.com/linebender/vello/pull/1994
[#1995]: https://github.com/linebender/vello/pull/1995
[#1997]: https://github.com/linebender/vello/pull/1997
[#2000]: https://github.com/linebender/vello/pull/2000
[#2003]: https://github.com/linebender/vello/pull/2003
[#2008]: https://github.com/linebender/vello/pull/2008
[#2014]: https://github.com/linebender/vello/pull/2014
[#2024]: https://github.com/linebender/vello/pull/2024
[#2027]: https://github.com/linebender/vello/pull/2027
[#2029]: https://github.com/linebender/vello/pull/2029
[#2031]: https://github.com/linebender/vello/pull/2031
[#2034]: https://github.com/linebender/vello/pull/2034
[#2042]: https://github.com/linebender/vello/pull/2042
[#2051]: https://github.com/linebender/vello/pull/2051
[#2058]: https://github.com/linebender/vello/pull/2058
[#2061]: https://github.com/linebender/vello/pull/2061
[#2062]: https://github.com/linebender/vello/pull/2062
[#2070]: https://github.com/linebender/vello/pull/2070
[#2078]: https://github.com/linebender/vello/pull/2078
[#2082]: https://github.com/linebender/vello/pull/2082
[#2083]: https://github.com/linebender/vello/pull/2083
[#2086]: https://github.com/linebender/vello/pull/2086
[#2092]: https://github.com/linebender/vello/pull/2092
[#2102]: https://github.com/linebender/vello/pull/2102
[#2108]: https://github.com/linebender/vello/pull/2108
[#2113]: https://github.com/linebender/vello/pull/2113
[#2121]: https://github.com/linebender/vello/pull/2121
[#2150]: https://github.com/linebender/vello/pull/2150
[#2154]: https://github.com/linebender/vello/pull/2154
[#2156]: https://github.com/linebender/vello/pull/2156
[#2158]: https://github.com/linebender/vello/pull/2158

[Unreleased]: https://github.com/linebender/vello/compare/sparse-strips-v0.5.0...HEAD
[0.5.0]: https://github.com/linebender/vello/compare/sparse-strips-v0.4.0...sparse-strips-v0.5.0
[0.4.0]: https://github.com/linebender/vello/compare/sparse-strips-v0.3.0...sparse-strips-v0.4.0
[0.3.0]: https://github.com/linebender/vello/compare/sparse-strips-v0.2.0...sparse-strips-v0.3.0
[0.2.0]: https://github.com/linebender/vello/compare/sparse-strips-v0.1.0...sparse-strips-v0.2.0
[0.1.0]: https://github.com/linebender/vello/compare/sparse-strips-v0.0.9...sparse-strips-v0.1.0
[0.0.9]: https://github.com/linebender/vello/compare/sparse-strips-v0.0.8...sparse-strips-v0.0.9
[0.0.8]: https://github.com/linebender/vello/compare/sparse-strips-v0.0.7...sparse-strips-v0.0.8
[0.0.7]: https://github.com/linebender/vello/compare/sparse-strips-v0.0.6...sparse-strips-v0.0.7
[0.0.6]: https://github.com/linebender/vello/compare/sparse-strips-v0.0.5...sparse-strips-v0.0.6
[0.0.5]: https://github.com/linebender/vello/compare/sparse-strips-v0.0.4...sparse-strips-v0.0.5
[0.0.4]: https://github.com/linebender/vello/compare/ca6b1e4c7f5b0d95953c3b524f5d3952d5669c5a...sparse-strips-v0.0.4

[MSRV]: README.md#minimum-supported-rust-version-msrv
