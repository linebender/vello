<!-- Instructions

This changelog follows the patterns described here: <https://keepachangelog.com/en/>.

Subheadings to categorize changes are `added, changed, deprecated, removed, fixed, security`.

-->

# Changelog

## [Unreleased]

This release has an [MSRV][] of 1.89.

### Added

- `Paint`, `PaintRef`, `BrushRef`, `ImageBrush`, `ImageBrushRef`, `BlurredRoundedRect` and the `draw` module with `FillDraw`, `StrokeDraw`, `BlurredRoundedRectDraw`, `Clip`, `Layer`, `DrawShape` and `MaskRef`, which describe drawing operations for the stateless scene APIs. Draws borrow their paint as a `PaintRef`, so gradients and images are not cloned. ([#2121][] by [@LaurenzV][])
- `MaskRef::with_offset`, which places a mask at an offset, so that it can cover only part of the target, and `OwnedMask`, the owned counterpart of `MaskRef`. `Mask::data` returns the values of a mask. ([#2068][] by [@yhay81][])
- `blurred_rounded_rect::painted_rect`, the area a blurred rounded rectangle is painted in. ([#2062][] by [@YevheniiKotyrlo][])
- `CoverageTransfer`, a curve applied to the coverage of a fill before it is clipped, set with `FillDraw::with_coverage_transfer`. ([#2165][] by [@AdrianEddy][])

### Changed

- `Pixmap::from_parts` no longer panics when the capacity of `data` is not a multiple of 4. ([#2133][] by [@LaurenzV][])
- Breaking change: `ClipState::push_root_viewport` takes the source padding of the filter layer instead of its source shift, and replaces the active clip with its bounds expanded by that padding. `ViewportState::push_root_viewport` and `ViewportState::pop_root_viewport` are replaced by `ViewportState::push_layer`, which also generates the layer's clip, and `ViewportState::pop_layer`. `ClipState::pop_root_viewport` no longer takes a strip generator. ([#2113][] by [@LaurenzV][])
- Breaking change: `paint::Paint` has been renamed to `PaintHandle`. ([#2121][] by [@LaurenzV][])
- Breaking change: `paint::PaintType` has been renamed to `Brush`. ([#2121][] by [@LaurenzV][])
- Breaking change: `Brush::Image` holds an `ImageBrush`, which carries the tint of the image. ([#2121][] by [@LaurenzV][])
- Breaking change: `BlurredRoundedRectangle` has been replaced by `BlurredRoundedRect`, whose `encode_into` takes whether to invert the coverage. ([#2121][] by [@LaurenzV][])
- Breaking change: The `transforms` and `render_state` modules have been removed. `ViewportState::root_transform` returns the shift that filter layers apply to their contents. ([#2121][] by [@LaurenzV][])
- Breaking change: `probe::ProbeRenderer` no longer keeps drawing state. `fill` takes a `FillDraw` and replaces `fill_path` and `fill_rect`, `fill_blurred_rounded_rect` takes a `BlurredRoundedRectDraw`, `push_layer` takes a `Layer` and replaces `push_filter_layer`, and the state setters have been removed. ([#2121][] by [@LaurenzV][])
- Breaking change: `record::LayerProps::mask` is an `OwnedMask` instead of a `Mask`. ([#2068][] by [@yhay81][])
- Breaking change: `EncodedBlurredRoundedRectangle::std_dev_inv` is renamed to `recip_erf_scale`, which is `1 / (std_dev * √2)`. ([#2062][] by [@YevheniiKotyrlo][])
- Breaking change: `StripGenerator::generate_filled_path` takes a `CoverageTransfer`; pass `CoverageTransfer::IDENTITY` to keep the previous behavior. ([#2165][] by [@AdrianEddy][])

### Fixed

- Drop shadows no longer fade out at the edge of the viewport they point towards. ([#2150][] by [@LaurenzV][])
- Blurred rounded rectangles are blurred with a standard deviation of `std_dev` instead of `std_dev / √2`. ([#2062][] by [@YevheniiKotyrlo][])

## [0.5.0][] - 2026-12-07

This release has an [MSRV][] of 1.89.

### Added

- `ResetOptions`, the options for `vello_cpu::RenderContext::reset_with` and `vello_gpu::Scene::reset_with`. ([#2083][] by [@LaurenzV][])
- `PreparedFilter::chain`, which replaces `PreparedFilter::new`. ([#2092][] by [@LaurenzV][])
- `AtlasPacking` and `Atlas::with_packing` to choose between guillotine and shelf ([etagere](https://github.com/nical/etagere)) rectangle packing. ([#2107][] by [@grebmeg][])

### Changed

- `FilterGraph::add` and `FilterGraph::set_output` panic unless the graph stays a linear chain. ([#2091][] by [@LaurenzV][])
- Breaking change: `FilterGraph::primitives` and `FilterGraph::output` are private; use the accessor methods of the same name. ([#2091][] by [@LaurenzV][])
- Breaking change: `ProbeFeature::Filter` is renamed to `ProbeFeature::GaussianBlur`. ([#2103][] by [@LaurenzV][])
- `MultiAtlasManager`, and therefore `ImageCache` and the glyph cache, uses shelf packing. Allocation cost no longer grows with fragmentation, which removes the slowdown when many glyphs are cached and evicted. Heights are rounded up to shelf sizes, so large images pack less densely, and each atlas holds fewer than 64k live allocations. ([#2107][] by [@grebmeg][])
- Breaking change: `multi_atlas::AllocId` is an opaque Vello type instead of a re-export of `guillotiere::AllocId`. ([#2107][] by [@grebmeg][])
- Filter layers are clipped to the area that can still reach the visible part of the scene, so zoomed-in content with large blurs no longer allocates and filters its whole off-screen extent. ([#2094][] by [@LaurenzV][])

### Removed

- Breaking change: `PreparedFilter::new`. ([#2092][] by [@LaurenzV][])

### Fixed

- A `FilterGraph` with several primitives sums their expansions instead of taking their union, so a chain of primitives no longer underestimates how far its output and source extend. ([#2087][] by [@LaurenzV][])
- A path with a cubic that is almost straight in places is no longer dropped (flattening could put a `NaN` point in the straight segment). ([#2104][] by [@taj-p][])

## [0.4.0][] - 2026-11-11

This release has an [MSRV][] of 1.89.

### Added

- `FilterPrimitive::GaussianBlur` blurs each axis by its own standard deviation (`std_deviation_x`, `std_deviation_y`), like SVG's `stdDeviation="x y"`; a blur along one axis only decimates and convolves that axis alone. `FilterPrimitive::gaussian_blur` builds a blur with the same deviation on both axes. ([#1997][] by [@theashraf][])
- `RectU16::visible_scene_bounds` for the part of a scene that is visible in a target when the scene is placed at an offset. ([#2028][] by [@LaurenzV][])

### Changed

- Breaking change: `FilterPrimitive::GaussianBlur`'s `std_deviation` is now `std_deviation_x` and `std_deviation_y`, `filter::gaussian_blur::GaussianBlur` carries a decimation plan and kernel per axis, and `DecimationSizer` scales the axes independently through `downscale_axes` and `upscale_axes`. ([#1997][] by [@theashraf][])
- A blur under a non-uniform scale or skew is scaled per axis instead of by the average scale factor, so its device-space extent follows the transform. ([#1997][] by [@theashraf][])
- Breaking change: `ImageSource::OpaqueId`, `ImageSource::opaque_id`, and `ImageSource::opaque_id_with_transparency_hint` have been replaced by the hidden `ImageSource::Atlas`, which is only used internally for glyph caching. `ImageResolver` is now hidden as well, and `NoOpImageResolver` has been removed. Use `ImageSource::Pixmap` or `ImageSource::external_texture` instead. ([#2061][] by [@LaurenzV][])
- Breaking change: The re-exported `fearless_simd` has been updated to 1.0. ([#1987][] by [@LaurenzV][])
- Breaking change: `RadialKind::Focal` holds a precomputed `FocalKind`, scale and bias instead of the full `FocalData`. ([#2003][] by [@LaurenzV][])
- Drawing line-heavy content under a small clip is faster. ([#1954][] by [@AdrianEddy][])

### Fixed

- Cubics flattened far from the origin now match the same curve flattened near it. ([#2039][] by [@josefguenther][])

## [0.3.0][] - 2026-10-02

This release has an [MSRV][] of 1.89.

### Added

- `TargetInit<C>` for configuring target clears or compositing over existing contents. ([#1866][] by [@LaurenzV][])
- Public `pixmap::premultiply_rgba8` and `unpremultiply_rgba8` helpers. ([#1930][] by [@LaurenzV][])
- `ImageSource::external_texture` for external GPU texture paints. ([#1824][] by [@LaurenzV][])
- Support for `ImageSampler::alpha`. ([#1880][] by [@LaurenzV][])
- Rectangular clip support in `ClipContext`, `ClipState`, and `ViewportState`. ([#1916][], [#1926][] by [@LaurenzV][])

### Changed

- Breaking change: Unified pixmap construction in `Pixmap::from_parts`, which now accepts `Vec<u8>` and `PixelMetadata`. ([#1834][] by [@LaurenzV][])
- Breaking change: Replaced `Pixmap::take` and `take_unpremultiplied` with `take_rgba8` and `try_take_rgb8`, adding RGB output support. ([#1855][] by [@LaurenzV][])
- Breaking change: Atlas sizes, allocation dimensions, and image-cache offsets now use `u16`; the `OffsetU32`, `SizeU32`, and `RectU32` geometry types have been removed. ([#1826][] by [@LaurenzV][])
- Breaking change: Updated `fearless_simd` to v0.7.0 and adapted the SIMD utility APIs. ([#1853][] by [@LaurenzV][])
- Breaking change: `ClipContext`, `ClipState`, and `ViewportState` rename `push_clip` to `push_clip_path`, and their clip accessors now return `ClipRef` instead of `PathDataRef`. ([#1916][], [#1926][] by [@LaurenzV][])
- Breaking change: Probe APIs now support configurable features, depth-buffer testing, and per-cell statistics. ([#1901][], [#1908][] by [@LaurenzV][])
- Breaking change: `EncodeExt::encode_into` now returns `Option<Paint>`. ([#1949][] by [@grebmeg][])

### Removed

- Breaking change: `EncodedExternalTexture`. ([#1824][] by [@LaurenzV][])
- Breaking change: `ImageCache::allocate_excluding` and `MultiAtlasManager::try_allocate_excluding`. ([#1825][] by [@LaurenzV][])

### Fixed

- Gradient cache collisions between premultiplied and unpremultiplied alpha interpolation. ([#1932][] by [@LaurenzV][])
- Color conversions on big-endian targets. ([#1845][] by [@LaurenzV][])

### Optimized

- Rectangle rendering. ([#1962][] by [@nicoburns][])
- Pixmap premultiplication and unpremultiplication. ([#1834][], [#1839][] by [@LaurenzV][])
- Rectangular clip intersections. ([#1926][] by [@LaurenzV][])

## [0.2.0][] - 2026-08-07

This release has an [MSRV][] of 1.88.

### Added

- `ProbeResult::statistics`, `ProbeStatistics`, and `ProbeFeature` for diagnosing which renderer-probe features and pixels differ from the reference output. ([#1779][] by [@LaurenzV][])
- `PROBE_ELEMENTS` for inspecting the active features used by the shared probe scene. ([#1801][] by [@LaurenzV][])

### Changed

- Breaking change: `AtlasError` variants now report configured limits and allocation sizes, with the new `AtlasSpaceDiagnostics` and `AtlasLayerDiagnostics` types providing per-layer free-space, utilization, and fragmentation details. ([#1778][] by [@grebmeg][])

## [0.1.0][] - 2026-07-29

This release has an [MSRV][] of 1.88.

### Added

- `FilterPrimitive::DropShadowOnly` for rendering a drop shadow without compositing the original input over it. ([#1763][] by [@LaurenzV][])
- Support for inverse blurred rounded rectangles, enabling inset box shadows in the renderer crates. ([#1715][] by [@nicoburns][])

### Changed

- Breaking change: Filter bounds now distinguish the output expansion from the source expansion required to compute a filter. The `bounds_expansion` APIs have been replaced by `filter_expansion` and `source_expansion`. ([#1701][] by [@LaurenzV][])
- Breaking change: Filter padding now uses the new `PaddingU16` type, `RectU16::intersect` no longer produces inverted rectangles, and `strip_bbox` now returns `Option<RectU16>`. ([#1751][] by [@LaurenzV][])

### Removed

- Breaking change: The old coarse rasterizer and render graph, including the public `coarse` and `render_graph` modules. The rewritten CPU and hybrid renderers no longer use them. ([#1762][] by [@LaurenzV][])

### Fixed

- Opaque image rendering when blend modes or masks are active. ([#1697][] by [@LaurenzV][])
- Gaussian blur strength changing abruptly at decimation thresholds. ([#1720][] by [@grebmeg][])
- Fast rectangle rendering at the maximum `u16` coordinates. ([#1666][] by [@dipeshbabu][])

### Optimized

- Clip-path intersection by skipping rows outside the paths' shared vertical extent and locating the first relevant strip with binary search. ([#1690][], [#1691][] by [@LaurenzV][])
- Gradient lookup-table generation. ([#1726][] by [@LaurenzV][])
- x86 rendering, including blending and high-quality image sampling, through improved SIMD code generation. ([#1688][] by [@LaurenzV][])
- Rendering opaque `peniko::ImageData` by computing and retaining its transparency hint during conversion. ([#1760][] by [@tronical][])
- Filter processing for drop shadows by tightening their source and output bounds. ([#1768][] by [@LaurenzV][])

## [0.0.9][] - 2026-05-30

This release has an [MSRV][] of 1.88.

### Fixed

- Rendering of paths with high winding counts. ([#1673][] by [@b0nes164][])

### Optimized

- Tiling of line segments fully contained in the viewport. ([#1635][] by [@LaurenzV][])

## [0.0.8][] - 2026-05-15

This release has an [MSRV][] of 1.88.

### Added

- `TextureId`, a handle for user-provided textures resolved at render-time, and `EncodedExternalTexture` for encoding draws that sample from them. ([#1552][] by [@tomcur][])
- `RectU16`, a shared axis-aligned rectangle type for `u16` coordinate bounding boxes. ([#1559][] by [@tomcur][])

### Changed

- `WideTilesBbox` now uses `RectU16` internally, its `bbox` field is private, and `WideTilesBbox::new` now takes four `u16` coordinates instead of a `[u16; 4]`. ([#1559][] by [@tomcur][])
- Renamed image transparency hint APIs from `may_have_opacities` and `*_opacity_hint` to `may_have_transparency` and `*_transparency_hint`. ([#1613][] by [@upsuper][])
- Gradient LUTs no longer reserve an extra transparent entry for undefined radial-gradient regions; `EncodedGradient` now tracks whether those regions are possible. ([#1529][] by [@LaurenzV][])

### Removed

- Public `glyph` and `colr` modules and the `text` feature; sparse-strips text rendering now lives in `glifo` and the renderer crates. ([#1562][] by [@LaurenzV][])
- Support for recordings, including the shared recording API.
  This decision was made due to a number of downsides that came with the implementation.
  See the corresponding PR and Zulip thread for more information. ([#1611][] by [@LaurenzV][])

### Fixed

- Handling of zero-area rectangles in the rectangle fast path, avoiding out-of-viewport strips and downstream assertions. ([#1537][] by [@LaurenzV][])
- Invalid gradients with NaN or out-of-range final stop offsets now fall back to the first color instead of passing validation. ([#1531][] by [@LaurenzV][])
- Implicit subpaths that continue after `ClosePath` without an explicit `MoveTo`. ([#1544][] by [@tomcur][])
- Negative-sized rectangles during strip generation. ([#1589][] by [@LaurenzV][])

### Optimized

- Rendering performance for paths with line segments fully or partly left of the viewport by culling invisible left-of-viewport line work while preserving winding contributions. ([#1368][] by [@b0nes164][])
- Performance of clipped drawing by culling geometry outside the clip bounding box during flattening. ([#1519][] by [@tomcur][])
- Flattening and tiling performance through codegen improvements in the sparse strip pipeline. ([#1600][], [#1616][], [#1634][] by [@LaurenzV][])

## [0.0.7][] - 2026-03-24

This release has an [MSRV][] of 1.92.

### Added

- Support for image tinting. ([#1460][] by [@grebmeg][])
- `RenderState` abstraction. ([#1486][] by [@LaurenzV][])
- Helpers for rendering filters. ([#1446][] by [@LaurenzV][])
- `ImageCache` and `MultiAtlasManager`. ([#1457][] by [@grebmeg][])

### Changed

- Replaced custom blend mode representation with peniko `Mix` for filter effects. ([#1410][] by [@LaurenzV][])

### Removed

- Process Row Incremental Macro and Perfect Bit. ([#1384][] by [@b0nes164][])
- `tolerance` parameter from the flattening method. ([#1399][] by [@LaurenzV][])
- Command annotation logic. ([#1438][] by [@LaurenzV][])

### Fixed

- Double-scaling of non-hinted COLR glyphs. ([#1370][] by [@conor-93][])
- Handling of `pop_clip` commands and properly resetting wide tiles. ([#1443][] by [@LaurenzV][], [#1447][] by [@tomcur][])
- Layer ranges not being updated when a wide tile is reset with a background color. ([#1478][] by [@LaurenzV][])

### Optimized

- Bézier flattening performance by catching more Béziers whose chords are immediately within rendering tolerance. ([#1216][] by [@tomcur][])
- Flattening and tiling performance by culling out-of-viewport Béziers before flattening. ([#1341][] by [@tomcur][])
- Rendering performance of scenes including blend layers by ensuring no commands are generated for wide tiles without layer content. ([#1403][] by [@tomcur][])
- Scenes including blend layers by only allocating layer scratch buffers for a wide tile upon draw commands being performed in that wide tile. ([#1414][] by [@tomcur][])
- Analytic anti-aliasing. ([#1426][], [#1442][] by [@tomcur][])
- Filter application to layers. ([#1444][] by [@LaurenzV][])
- Rendering pixel-aligned rectangles. ([#1453][] by [@grebmeg][])
- Coarse rasterization and scheduling of scenes without layers. ([#1454][] by [@LaurenzV][])
- Resetting wide tiles. ([#1484][] by [@LaurenzV][])

## [0.0.6][] - 2026-01-15

This release has an [MSRV][] of 1.88.

### Changed

- Breaking change: Updated Peniko to [v0.6.0](https://github.com/linebender/peniko/releases/tag/v0.6.0). ([#1349][] by [@DJMcNab][])
  - This also updates Kurbo to [v0.13.0](https://github.com/linebender/kurbo/releases/tag/v0.13.0).
- Upgraded Skrifa to v0.40.0. ([#1353][] by [@waywardmonkeys][])
- Upgraded Hashbrown to v0.16.1. ([#1354][] by [@waywardmonkeys][])

### Optimized

- Alpha blending for fully opaque image fills. ([#1329][] by [@grebmeg][])

See also the [vello_hybrid 0.0.6](../vello_gpu/CHANGELOG.md#006---2026-01-15) and [vello_cpu 0.0.6](../vello_cpu/CHANGELOG.md#006---2026-01-15) releases.

## [0.0.5][] - 2026-01-08

This release has an [MSRV][] of 1.88.

### Added

- A new module `clip` allowing for the possibility to intersect two strips to create a new strip representing their intersection. ([#1203][] by [@LaurenzV])
- An `extend` method to `StripStorage` to extend its alphas/strips from another `StripStorage`. ([#1203][] by [@LaurenzV])
- A new trait for approximate integer division by 255. ([#1203][] by [@LaurenzV])
- A `from_parts` method for masks. ([#1237][] by [@LaurenzV])
- Initial support for image filters. ([#1286][] by [@grebmeg])

### Changed

- `WideTile::generate` now takes an additional `BlendMode` as a parameter. ([#1159][] by [@LaurenzV])
- `CmdFill` and `CmdAlphaFill` now store a `BlendMode` instead of `Option<BlendMode>`. ([#1159][] by [@LaurenzV])
- `Strip` now implements `PartialEq` and `Eq`. ([#1203][] by [@LaurenzV])
- `Strip` now has a `is_sentinel` method. ([#1203][] by [@LaurenzV])
- `StripStorage` now implements `PartialEq` and `Eq`. ([#1203][] by [@LaurenzV])
- The `generate_filled_path` method of `StripGenerator` now takes an optional clip path as input. ([#1203][] by [@LaurenzV])
- The `generate` method of `Wide` now takes an optional mask as an additional argument. ([#1237][] by [@LaurenzV])
- `CmdFill` and `CmdAlphaFill` now store an optional mask. ([#1237][] by [@LaurenzV])
- Various changes to the logic for computing tile intersections and representation of tiles. ([#1293][], [#1317][], [#1318][] by [@b0nes164])
- Support for computing data necessary to implement multi-sampled anti-aliasing. ([#1319][], by [@b0nes164])

### Optimized

- Gradient rendering. ([#1301][] by [@valadaptive])
- Numerous performance and memory-efficiency improvements. ([#1325][] by [@LaurenzV], [#1327][] by [@grebmeg], [#1336][] by [@tomcur], [#1338][] by [@taj-p])

See also the [vello_hybrid 0.0.5](../vello_gpu/CHANGELOG.md#005---2026-01-08) and [vello_cpu 0.0.5](../vello_cpu/CHANGELOG.md#005---2026-01-08) releases.

## [0.0.4][] - 2025-10-17

This release has an [MSRV][] of 1.86.

No changelog was kept for this release.

See also the [vello_hybrid 0.0.4](../vello_gpu/CHANGELOG.md#004---2025-10-17) and [vello_cpu 0.0.4](../vello_cpu/CHANGELOG.md#004---2025-10-17) releases.

## [0.0.3][] - 2025-10-04

This release has an [MSRV][] of 1.86.

No changelog was kept for this release.

See also the [vello_cpu 0.0.3](../vello_cpu/CHANGELOG.md#003---2025-10-04) release.

## [0.0.2][] - 2025-09-22

This release has an [MSRV][] of 1.85.

No changelog was kept for this release.

See also the [vello_cpu 0.0.2](../vello_cpu/CHANGELOG.md#002---2025-09-22) release.

## [0.0.1][] - 2025-05-10

This release has an [MSRV][] of 1.85.

This is the initial release. No changelog was kept for this release.

See also the [vello_cpu 0.0.1](../vello_cpu/CHANGELOG.md#001---2025-05-10) release.

[@AdrianEddy]: https://github.com/AdrianEddy
[@b0nes164]: https://github.com/b0nes164
[@conor-93]: https://github.com/conor-93
[@dipeshbabu]: https://github.com/dipeshbabu
[@DJMcNab]: https://github.com/DJMcNab
[@grebmeg]: https://github.com/grebmeg
[@josefguenther]: https://github.com/josefguenther
[@LaurenzV]: https://github.com/LaurenzV
[@nicoburns]: https://github.com/nicoburns
[@taj-p]: https://github.com/taj-p
[@theashraf]: https://github.com/theashraf
[@tomcur]: https://github.com/tomcur
[@tronical]: https://github.com/tronical
[@upsuper]: https://github.com/upsuper
[@valadaptive]: https://github.com/valadaptive
[@waywardmonkeys]: https://github.com/waywardmonkeys
[@YevheniiKotyrlo]: https://github.com/YevheniiKotyrlo
[@yhay81]: https://github.com/yhay81

[#1159]: https://github.com/linebender/vello/pull/1159
[#1203]: https://github.com/linebender/vello/pull/1203
[#1216]: https://github.com/linebender/vello/pull/1216
[#1237]: https://github.com/linebender/vello/pull/1237
[#1286]: https://github.com/linebender/vello/pull/1286
[#1293]: https://github.com/linebender/vello/pull/1293
[#1301]: https://github.com/linebender/vello/pull/1301
[#1317]: https://github.com/linebender/vello/pull/1317
[#1318]: https://github.com/linebender/vello/pull/1318
[#1319]: https://github.com/linebender/vello/pull/1319
[#1325]: https://github.com/linebender/vello/pull/1325
[#1327]: https://github.com/linebender/vello/pull/1327
[#1329]: https://github.com/linebender/vello/pull/1329
[#1336]: https://github.com/linebender/vello/pull/1327
[#1338]: https://github.com/linebender/vello/pull/1327
[#1341]: https://github.com/linebender/vello/pull/1341
[#1349]: https://github.com/linebender/vello/pull/1349
[#1353]: https://github.com/linebender/vello/pull/1353
[#1354]: https://github.com/linebender/vello/pull/1354
[#1368]: https://github.com/linebender/vello/pull/1368
[#1399]: https://github.com/linebender/vello/pull/1399
[#1403]: https://github.com/linebender/vello/pull/1403
[#1414]: https://github.com/linebender/vello/pull/1414
[#1370]: https://github.com/linebender/vello/pull/1370
[#1384]: https://github.com/linebender/vello/pull/1384
[#1410]: https://github.com/linebender/vello/pull/1410
[#1426]: https://github.com/linebender/vello/pull/1426
[#1438]: https://github.com/linebender/vello/pull/1438
[#1442]: https://github.com/linebender/vello/pull/1442
[#1443]: https://github.com/linebender/vello/pull/1443
[#1444]: https://github.com/linebender/vello/pull/1444
[#1446]: https://github.com/linebender/vello/pull/1446
[#1447]: https://github.com/linebender/vello/pull/1447
[#1453]: https://github.com/linebender/vello/pull/1453
[#1454]: https://github.com/linebender/vello/pull/1454
[#1457]: https://github.com/linebender/vello/pull/1457
[#1460]: https://github.com/linebender/vello/pull/1460
[#1478]: https://github.com/linebender/vello/pull/1478
[#1484]: https://github.com/linebender/vello/pull/1484
[#1486]: https://github.com/linebender/vello/pull/1486
[#1519]: https://github.com/linebender/vello/pull/1519
[#1529]: https://github.com/linebender/vello/pull/1529
[#1531]: https://github.com/linebender/vello/pull/1531
[#1537]: https://github.com/linebender/vello/pull/1537
[#1544]: https://github.com/linebender/vello/pull/1544
[#1552]: https://github.com/linebender/vello/pull/1552
[#1559]: https://github.com/linebender/vello/pull/1559
[#1562]: https://github.com/linebender/vello/pull/1562
[#1589]: https://github.com/linebender/vello/pull/1589
[#1600]: https://github.com/linebender/vello/pull/1600
[#1611]: https://github.com/linebender/vello/pull/1611
[#1613]: https://github.com/linebender/vello/pull/1613
[#1616]: https://github.com/linebender/vello/pull/1616
[#1634]: https://github.com/linebender/vello/pull/1634
[#1635]: https://github.com/linebender/vello/pull/1635
[#1666]: https://github.com/linebender/vello/pull/1666
[#1673]: https://github.com/linebender/vello/pull/1673
[#1688]: https://github.com/linebender/vello/pull/1688
[#1690]: https://github.com/linebender/vello/pull/1690
[#1691]: https://github.com/linebender/vello/pull/1691
[#1697]: https://github.com/linebender/vello/pull/1697
[#1701]: https://github.com/linebender/vello/pull/1701
[#1715]: https://github.com/linebender/vello/pull/1715
[#1720]: https://github.com/linebender/vello/pull/1720
[#1726]: https://github.com/linebender/vello/pull/1726
[#1751]: https://github.com/linebender/vello/pull/1751
[#1760]: https://github.com/linebender/vello/pull/1760
[#1762]: https://github.com/linebender/vello/pull/1762
[#1763]: https://github.com/linebender/vello/pull/1763
[#1768]: https://github.com/linebender/vello/pull/1768
[#1778]: https://github.com/linebender/vello/pull/1778
[#1779]: https://github.com/linebender/vello/pull/1779
[#1801]: https://github.com/linebender/vello/pull/1801
[#1824]: https://github.com/linebender/vello/pull/1824
[#1825]: https://github.com/linebender/vello/pull/1825
[#1826]: https://github.com/linebender/vello/pull/1826
[#1834]: https://github.com/linebender/vello/pull/1834
[#1839]: https://github.com/linebender/vello/pull/1839
[#1845]: https://github.com/linebender/vello/pull/1845
[#1853]: https://github.com/linebender/vello/pull/1853
[#1855]: https://github.com/linebender/vello/pull/1855
[#1866]: https://github.com/linebender/vello/pull/1866
[#1880]: https://github.com/linebender/vello/pull/1880
[#1901]: https://github.com/linebender/vello/pull/1901
[#1908]: https://github.com/linebender/vello/pull/1908
[#1916]: https://github.com/linebender/vello/pull/1916
[#1926]: https://github.com/linebender/vello/pull/1926
[#1930]: https://github.com/linebender/vello/pull/1930
[#1932]: https://github.com/linebender/vello/pull/1932
[#1949]: https://github.com/linebender/vello/pull/1949
[#1954]: https://github.com/linebender/vello/pull/1954
[#1962]: https://github.com/linebender/vello/pull/1962
[#1987]: https://github.com/linebender/vello/pull/1987
[#1997]: https://github.com/linebender/vello/pull/1997
[#2003]: https://github.com/linebender/vello/pull/2003
[#2028]: https://github.com/linebender/vello/pull/2028
[#2039]: https://github.com/linebender/vello/pull/2039
[#2061]: https://github.com/linebender/vello/pull/2061
[#2062]: https://github.com/linebender/vello/pull/2062
[#2068]: https://github.com/linebender/vello/pull/2068
[#2083]: https://github.com/linebender/vello/pull/2083
[#2087]: https://github.com/linebender/vello/pull/2087
[#2091]: https://github.com/linebender/vello/pull/2091
[#2092]: https://github.com/linebender/vello/pull/2092
[#2094]: https://github.com/linebender/vello/pull/2094
[#2103]: https://github.com/linebender/vello/pull/2103
[#2104]: https://github.com/linebender/vello/pull/2104
[#2107]: https://github.com/linebender/vello/pull/2107
[#2113]: https://github.com/linebender/vello/pull/2113
[#2121]: https://github.com/linebender/vello/pull/2121
[#2133]: https://github.com/linebender/vello/pull/2133
[#2150]: https://github.com/linebender/vello/pull/2150
[#2165]: https://github.com/linebender/vello/pull/2165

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
[0.0.5]: https://github.com/linebender/vello/compare/sparse-stips-v0.0.4...sparse-strips-v0.0.5
[0.0.4]: https://github.com/linebender/vello/compare/sparse-stips-v0.0.3...sparse-strips-v0.0.4
[0.0.3]: https://github.com/linebender/vello/compare/sparse-stips-v0.0.2...sparse-strips-v0.0.3
[0.0.2]: https://github.com/linebender/vello/compare/sparse-strips-v0.0.1...sparse-stips-v0.0.2
[0.0.1]: https://github.com/linebender/vello/compare/ca6b1e4c7f5b0d95953c3b524f5d3952d5669c5a...sparse-strips-v0.0.1

[MSRV]: README.md#minimum-supported-rust-version-msrv
