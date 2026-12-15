<!-- Instructions

This changelog follows the patterns described here: <https://keepachangelog.com/en/>.

Subheadings to categorize changes are `added, changed, deprecated, removed, fixed, security`.

-->

# Changelog

## [Unreleased]

This release has an [MSRV][] of 1.89.

### Added

- `Renderer::reset_image_atlas` lets the image atlas shrink after a burst of large images, and `Renderer::release_buffer_pool` drops the pooled intermediate buffers, both without rebuilding the pipelines. ([#2176][] by [@ahpxex][])

### Fixed

- Blurred rounded rectangles are blurred with a standard deviation of `std_dev` instead of `std_dev / √2`. `Scene::draw_blurred_rounded_rect` paints up to `3 * std_dev` beyond the rectangle and treats a negative or NaN `std_dev` as zero. ([#2062][] by [@YevheniiKotyrlo][])
- `Scene::draw_blurred_rounded_rect` and `draw_blurred_rounded_rect_in` drawing a rectangle with a negative width or height differently from its normalized form. ([#2063][] by [@YevheniiKotyrlo][])

## [0.12.1][] - 2026-12-07

This release has an [MSRV][] of 1.89.

### Changed

- Glyph cache lookups hash keys with foldhash instead of SipHash, reducing CPU time per frame for scenes with a lot of text. ([#2124][] by [@waywardmonkeys][])
- Updated to `skrifa` 0.50. ([#2127][] by [@LaurenzV][])

### Fixed

- Prefix-sum lookups no longer index workgroup arrays with an underflowed index in the discarded arm of a `select`, which caused a device loss on Mali GPUs for any scene containing a path. ([#1817][] by [@lexoliu][])
- Images rendering as transparent on every frame after a frame with no image, gradient or glyph content. ([#2090][] by [@waywardmonkeys][])
- Strokes whose outer edge lies on the top of the target no longer fill a run of tiles in the top tile row on some GPUs. `PathEncoder` now stores an encoded point in the stroke cap marker of a subpath that starts with a line or quad, so `vello_encoding` and `vello_shaders` must be updated together. ([#2123][] by [@waywardmonkeys][])
- Glyphs with grayscale or monochrome bitmaps, such as Calibri's and Cambria's, are drawn from their outlines instead of being dropped. ([#2122][] by [@waywardmonkeys][])
- Debug layers failing wgpu validation when drawn into the target that `util::RenderSurface` creates. ([#2115][] by [@waywardmonkeys][])
- Rendering with `use_cpu` failing with `UnavailableBufferUsed` when the `debug_layers` feature is enabled, and debug layers not drawing with `use_cpu`. ([#2116][], [#2117][] by [@waywardmonkeys][])

## [0.12.0][] - 2026-11-11

This release has an [MSRV][] of 1.89.

### Changed

- Updated to `skrifa` 0.49. ([#1996][] by [@nicoburns][])
- Breaking change: `Scene::draw_blurred_rounded_rect_in` now has an `invert` parameter for painting the inverse (`1 - alpha`) of the blur coverage, enabling inset box shadows. Use `false` to preserve the previous behavior. `vello_encoding::Encoding::encode_blurred_rounded_rect` has the same new parameter. ([#1718][] by [@nicoburns][])

### Fixed

- A GPU hang on DX12 with FXC when rendering scenes with many paths. ([#1992][] by [@kong109][])
- A potential division by zero in `clip_color` for gray colors in the `Color` and `Luminosity` blend modes. ([#2000][] by [@zlstringham][])

## [0.11.0][] - 2026-10-02

This release has an [MSRV][] of 1.89.

### Added

- `vello_encoding` is now re-exported from the `low_level` module. ([#1847][] by [@ChrisJr404][])

### Changed

- Breaking change: Updated `wgpu` and `naga` to v30. ([#1909][] by [@LaurenzV][])

### Fixed

- Incorrect placement of non-Apple `sbix` glyphs caused by the Apple Color Emoji workaround. ([#1936][] by [@LaurenzV][])
- Incorrect `sbix` glyph placement caused by sign errors in bearing offsets. ([#1939][] by [@LaurenzV][])

## [0.10.0][] - 2026-08-14

This release has an [MSRV][] of 1.88.

### Added

- Support for gradient interpolation in the unpremultiplied alpha space. ([#1268][] by [@sagudev][])

### Changed

- Updated Skrifa to v0.44.0. ([#1774][] by [@LaurenzV][])

### Fixed

- Rendering scenes whose binning requires more than 256 bins. ([#1700][] by [@b0nes164][])
- Image textures are now explicitly destroyed when freed, releasing their GPU resources promptly. ([#1777][] by [@timon-schelling][])

## [0.9.0][] - 2026-05-15

This release has an [MSRV][] of 1.88.

### Added

- Breaking change in `vello_encoding`: `GlyphRun` now has a `font_embolden` field. Use `FontEmbolden::default()` to preserve the previous behavior. `vello` now re-exports `FontEmbolden` and exposes `DrawGlyphs::font_embolden` for synthetic font emboldening. ([#1628][] by [@jrmoulton][])
- Breaking change in `vello_encoding`: `GlyphRun` now has a `brush_transform` field. Use `None` to preserve the previous behavior. `vello` now exposes `DrawGlyphs::brush_transform` for transforming gradient and image brush contents independently from glyph geometry. ([#1632][] by [@waywardmonkeys][])

### Changed

- Breaking change: `wgpu` has been updated to v29. ([#1534][] by [@nicoburns][])
- Updated `peniko` to v0.6.1, which also updates `kurbo` to v0.13.1 and `color` to v0.3.3. ([#1643][] by [@waywardmonkeys][])
- Updated `skrifa` to v0.42, adding support for VARC glyphs. ([#1594][] by [@nicoburns][] and [@oscargus][])
- `ImageQuality::High` now uses bicubic image sampling. ([#1557][] by [@waywardmonkeys][])
- Image atlas residency is now preserved across renders, avoiding repeated atlas rebuilds and uploads for images that are already resident. ([#1558][] by [@waywardmonkeys][])

### Fixed

- Blurry image rendering due to incorrect half-pixel offset. ([#1606][] by [@Keavon][] and [@xStrom][])
- Inactive `clip_leaf` shader lanes no longer perform invalid shared-memory reads, fixing black frames for some clip-layer scenes on Android/Vulkan. ([#1637][] by [@gugutu][])
- Override image atlas entries are now marked dirty when override textures are inserted, removed, or explicitly refreshed with `Renderer::mark_override_image_dirty`. ([#1638][] by [@waywardmonkeys][] and [@raphlinus][])

## [0.8.0][] - 2026-03-20

This release has an [MSRV][] of 1.92.

### Changed

- Breaking change: `wgpu` has been updated to v28. ([#1492][] by [@xStrom][])

## [0.7.0][] - 2026-01-13

This release has an [MSRV][] of 1.88.

### Changed

- Breaking change: wgpu has been updated to wgpu 27. ([#1280][] by [@theoparis][])  
  This has been chosen to match the version used by the upcoming Bevy 0.18.
  (Note that we do not guarantee that our latest release will always match Bevy's wgpu version.)
- Breaking change: Allow setting `Scene` layer clip shape drawing style, adding even-odd filled path clipping and stroked path clipping to the various scene layer methods (`Scene::{push_layer, push_luminance_mask_layer, push_clip_layer}`). ([#1332][] by [@waywardmonkeys][], [#1342][] by [@tomcur][])  
  When pushing a layer, you should use `Fill::NonZero` as the clip draw style to achieve the same behavior as previous versions.
- Breaking change: Updated Peniko to [v0.6.0](https://github.com/linebender/peniko/releases/tag/v0.6.0). ([#1349][] by [@DJMcNab][])
  - This also updates Kurbo to [v0.13.0](https://github.com/linebender/kurbo/releases/tag/v0.13.0).

### Fixed

- Bitmap emoji displayed at an incorrect position when scaled. ([#1273][] by [@ArthurCose][])
- Miter joins for path segments with near-parallel endpoint tangents no longer cause rendering artifacts. ([#1323][] by [@Cupnfish][] and [@tomcur][])

## [0.6.0][] - 2025-10-03

This release has an [MSRV][] of 1.86.

### Added

- `register_texture`, a helper for using `wgpu` textures in a Vello `Renderer`. ([#1161][] by [@DJMcNab][])
- `push_luminance_mask_layer`, content within which is used as a luminance mask. ([#1183][] by [@DJMcNab][])  
   This is a breaking change to Vello Encoding.
- `push_clip_layer`, which replaces the previous `push_layer` using `Mix::Clip`, and has fewer footguns. ([#1192][] by [@DJMcNab][])  
  This is not a breaking change, as `Mix::Clip` is still supported (although it is deprecated).
- Support for BGRA format images (as input). ([#1173][] by [@sagudev][])

### Changed

- Breaking change: wgpu has been updated to wgpu 26. ([#1096][] by [@waywardmonkeys][])  
  This has been chosen to match the version used by Bevy 0.17.
  (Note that we do not guarantee that our latest release will always match Bevy's wgpu version.)
- Breaking change: Put `wgpu`'s default features behind a `wgpu_default` feature flag. ([#1229][] by [@StT191][])  
  If you're using Vello with default features enabled, then no change is needed.
- Breaking change: Updated Peniko to [v0.5.0](https://github.com/linebender/peniko/releases/tag/v0.5.0). ([#1224][] by [@DJMcNab][])  
  This brings several important changes which allow Vello to be used in more use cases:
  - Breaking change: Gradients must have their alpha interpolation space specified. For this, you should use `InterpolationAlphaSpace::Premultiplied`, unless you are implementing a specification which indicates otherwise.
    Currently, only `InterpolationAlphaSpace::Premultiplied` is supported.
  - Breaking change: `Gradient` kinds now have a corresponding struct. For example, `GradientKind::Linear {...}` is now `LinearGradientPosition {...}.into()`.
    This makes it possible to pass individual gradient kinds between functions.
  - `GradientKind::Sweep`'s defined semantics now match those which Vello previously implemented.
  - Breaking change: `Image` has been renamed to `ImageBrush`, consisting of an `ImageData` and an `ImageSampler`.
    The equivalent to the old `Image::new($data, $format, $width, $height)` is `ImageBrush::new(ImageData { data: $data, format: $format, width: $width, height: $height, alpha_type: ImageAlphaType::Alpha })`
    (or `ImageData { ... }.into()` if you don't need to set sampler parameters).
  - Breaking change: `vello::peniko::Font` is now called `vello::peniko::FontData`.
    This type is also now provided by [Linebender Resource Handle](https://crates.io/crates/linebender_resource_handle).
- We now treat Vello's shaders as trusted for memory safety purposes. ([#1093][] by [@sagudev][])  
  If you're using Vello in a security critical environment with user-controlled content, you should audit these shaders yourself, or open an issue to request that these bounds checks are re-enabled.

### Linebender Resource Handle

The `vello::peniko::Font` type used in Vello used to be provided by the Peniko crate, and this was used as vocabulary types for font resources between crates.
However, this means that when Peniko made semver-incompatible releases, crates which used this type could no longer (easily) interoperate.
To resolve this, `vello::peniko::FontData` (which is the same type but renamed) is now a re-export from a new crate called [Linebender Resource Handle](https://crates.io/crates/linebender_resource_handle).
These types have identical API as in previous releases, but will now be the same type across Peniko versions.

### Fixed

- Examples crashing when window is resized to zero. ([#1182][] by [@xStrom][])
- Correct flattening tolerance calculation from 2D affine transforms. ([#1187][] by [@tomcur][])
- Zero-width strokes were previously treated as fills. ([#785][] by [@DJMcNab][])
- Vello no longer writes to the console, instead outputting to `log`. ([#1017][] by [@DJMcNab][])

## [0.5.1][] - 2025-08-22

This release has an [MSRV][] of 1.85.

### Changed

- Upgrade `skrifa` to `0.35.0` ([#1169][] by [@nicoburns][])

## [0.5.0][] - 2025-05-08

This release has an [MSRV][] of 1.85.

### Added

- Breaking: Support for pipeline caches. ([#524][] by [@DJMcNab][])
- Implement `Default` for `RendererOptions`. ([#524][] by [@DJMcNab][])

```diff
 RendererOptions {
     // ...
+    ..Default::default()
 }
```

### Removed

- Breaking: `Renderer::render_to_surface` has been removed. ([#803][] by [@DJMcNab][])  
  This API was not fit for purpose, as it assumed that you would only ever use a single window.
  The new recommended way to use Vello to render to a surface is to use `Renderer::render_to_texture` to render to an
  intermediate texture, then blit from that to the surface yourself.
  We suggest using the [`TextureBlitter`](https://docs.rs/wgpu/latest/wgpu/util/struct.TextureBlitter.html) utility from `wgpu`.
  For users of the `util` module, it has been updated to create a suitable blit pipeline and intermediate texture for each surface.

```diff
+let target_view = /* cached: device.create_texture(/* size of surface*/).create_view(...) */;
- device.render_to_surface(..., &surface_texture, ...);
+ device.render_to_texture(..., &target_view, ...);
+let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
+    label: Some("Surface Blit"),
+});
+blitter.copy(
+    &device,
+    &mut encoder,
+    &target_view,
+    &surface_texture.create_view(&wgpu::TextureViewDescriptor::default()),
+);
+queue.submit([encoder.finish()]);
```

### Changed

- Breaking: wgpu has been updated to wgpu 24. ([#791][] by [@songhuaixu][])
  This has been chosen to match the version used by Bevy 0.16.
  (Note that we do not guarantee that our latest release will always match Bevy's wgpu version)
- Breaking: `override_image` has been updated to remove its use of `Arc`, as `wgpu::Texture`s are now internally reference counted. ([#802][] by [@DJMcNab][])

## [0.4.1][] - 2025-03-10

This release has an [MSRV][] of 1.82.

### Fixed

- Incorrect COLR Emoji Rendering ([#841][] by [@dfrg][])

## [0.4.0][] - 2025-01-20

This release has an [MSRV][] of 1.82.

### Highlights

As part of an initiative to improve color handling across the ecosystem (and especially within Linebender crates), Vello is now using the new [`color`] crate.
This is the first step towards providing richer color functionality, better handling of color interpolation, and more.

This release intentionally uses `wgpu` 23.0.1 rather than 24.0.0 so that it can match the version used in Bevy 0.15.

### Changed

- Breaking: Updated `wgpu` to 23.0.1 ([#735][], [#743][] by [@waywardmonkeys])
- Breaking: Updated to new `peniko` and `color` is now used for all colors ([#742][] by [@waywardmonkeys])
- Breaking: As part of the update to `color`, the byte order of `vello_encoding::DrawColor` is changed ([#758][] by [@waywardmonkeys][], [#796][] by [@tomcur][]).
- Breaking: The `full` feature is no longer present as the full pipeline is now always built ([#754][] by [@waywardmonkeys])
- The `r8` permutation of the shaders is no longer available ([#756][] by [@waywardmonkeys])
- Breaking: The `buffer_labels` feature is no longer present as the labels are always configured ([#757][] by [@waywardmonkeys])
- Breaking: Use a type alias for `i16` rather than `skrifa::NormalizedCoord` in the public API ([#747][] by [@nicoburns][])

### Fixed

- Offset in image rendering, and sampling outside correct atlas area ([#722][] by [@dfrg])
- Inference conflict when using Kurbo's `schemars` feature ([#733][] by [@ratmice][])
- Detection of PNG format bitmap fonts, primarily for Apple systems ([#740][] by [@LaurenzV])
- Support image extend modes, nearest-neighbor sampling and alpha ([#766][] by [@dfrg])
- Correct vertical offset for Apple Color Emoji ([#792][] by [@dfrg])

## [0.3.0][] - 2024-10-04

This release has an [MSRV][] of 1.75.

### Highlights

- Support for most Emoji ([#615][], [#641][] by [@DJMcNab])
- [GPU Friendly Stroke Expansion][stroke-expansion], which documents key parts of how Vello works, was released (by [@raphlinus], [@armansito])
- Blurred rounded rectangles are now supported, which can be used for box shadows ([#665][] by [@msiglreith][])
- Vello is no longer considered experimental 🎉 ([#691][] by [@waywardmonkeys])
  Note that Vello is still an alpha, but we believe that the direction has been proven.

### Added

- Access to the `Adapter` from the utils `DeviceHandle` ([#634][] by [@cfagot][])
- Support for compositing existing `wgpu::Texture`s into a Vello scene ([#636][], [#655][] by [@DJMcNab], [@TrueDoctor][])
- Utilities for constructing an `AaSupport` from a set of `AaConfig`s ([#654][] by [@simbleau][])
- An example which uses sdl2 ([#671][] by [@TheNachoBIT][])
- The underlying `Encoding` for a scene can now be modified, circumventing guardrails for advanced use-cases ([#701][] by [@timtom-dev][])

### Changed

- Breaking: Updated `wgpu` to 22.1.0 ([#635][] by [@waywardmonkeys])
- Clipping more than four layers deep is now supported ([#657][] by [@DJMcNab])
- Significantly improved automated testing ([#610][], [#643][] by [@DJMcNab])
- Preliminary debug layers for Vello's internal development ([#416][] by [@armansito])
- Examples now use the [`run_app`][] API from Winit ([#626][], [#628][] by [@yutannihilation][])
- Labels on GPU objects are now prefixed with `vello.` ([#677][] by [@waywardmonkeys])
- The async render implementations are deprecated and unstable; you should use the non-async versions as they enable greater throughput ([#706][] by [@DJMcNab])

### Fixed

- Example code in the repository README ([#627][] by [@kmoon2437][])
- A possible crash on iOS working around an invariant undocumented by Apple ([#639][] by [@DJMcNab][])
- Large number of clips now work ([#659][] by [@raphlinus])
- Empty clips now no longer cause artifacts ([#651][] by [@raphlinus])
- A potential panic in the presence of a weaker than default allocator ([#675][] by [@timtom-dev][])
- Watertightness breaks causing artifacts with some rounded rectangles ([#695][] by [@raphlinus])

### Removed

- Breaking: `Pipelines` API from `vello_shaders` ([#612][] by [@DJMcNab])
- The `wgpu_profiler` profiler feature is no longer stable ([#694][] by [@DJMcNab])
- Breaking: Moved the `Recording` abstraction into a `low_level` module, as almost all users should prefer the higher-level `Renderer` ([#711][] by [@DJMcNab])

## [0.2.1][] - 2024-07-16

This release has an [MSRV][] of 1.75.

### Fixed

- Crash when there is no scene contents ([#630][]by [@DJMcNab])

### Changed

- Updated `wgpu` to 0.20.1. ([#631][]by [@waywardmonkeys])
- Document the MSRV of releases in the changelog ([#619][] by [@DJMcNab])

## [0.2.0] - 2024-06-08

This release has an [MSRV][] of 1.75.

### Added

- Euler spiral based stroke expansion. ([#496][] by [@raphlinus])
- Sweep gradients. ([#435][] by [@dfrg])
- Bump allocation estimation. ([#436][], [#454][], [#522][] by [@armansito])
- Impl `From<Encoding>` for `Scene`. ([#538][] by [@waywardmonkeys])
- Glyph hinting support. ([#544][] by [@dfrg])
- Better glyph caching. ([#555][] by [@dfrg])
- `vello_shaders` crate to load and preprocess WGSL. ([#563][] by [@armansito])
- Coverage-mask specialization. ([#540][] by [@armansito])
- Support for the `#enable` post-process directive. ([#550][] by [@armansito])

### Changed

- Better error types. ([#516][] by [@DasLixou])
- `RenderContext::new()` no longer returns a `Result`. ([#547][] by [@waywardmonkeys])
- Updated `wgpu` to 0.20. ([#560][] by [@waywardmonkeys])

### Removed

- `force_rw_storage` feature. ([#540][] by [@armansito])

### Fixed

- 64k draw object limit. ([#526][] by [@raphlinus])
- Increased robustness of cubic params. ([#521][] by [@raphlinus])
- Increased robustness of GPU shaders. ([#537][] by [@raphlinus])
- `draw_leaf` uniformity. ([#535][] by [@raphlinus])
- Bug in join estimates in `vello_encoding`. ([#573][] by [@armansito])
- Incorrect use of numerical operators on atomics in binning. ([#539][] by [@armansito])
- `path_reduced_scan` buffer size. ([#551][] by [@armansito])
- Handling of upstream pipeline failure. ([#553][] by [@armansito])
- Very slow shader compilation. ([#575][] by [@DJMcNab], [@waywardmonkeys])
- Full system hang on Apple systems. ([#589][] by [@raphlinus])

## [0.1.0] - 2024-03-04

- Initial release

[@raphlinus]: https://github.com/raphlinus
[@ahpxex]: https://github.com/ahpxex
[@ArthurCose]: https://github.com/ArthurCose
[@armansito]: https://github.com/armansito
[@b0nes164]: https://github.com/b0nes164
[@cfagot]: https://github.com/cfagot
[@ChrisJr404]: https://github.com/ChrisJr404
[@Cupnfish]: https://github.com/Cupnfish
[@DasLixou]: https://github.com/DasLixou
[@dfrg]: https://github.com/drfg
[@DJMcNab]: https://github.com/DJMcNab
[@gugutu]: https://github.com/gugutu
[@jrmoulton]: https://github.com/jrmoulton
[@Keavon]: https://github.com/Keavon
[@kmoon2437]: https://github.com/kmoon2437
[@kong109]: https://github.com/kong109
[@LaurenzV]: https://github.com/LaurenzV
[@lexoliu]: https://github.com/lexoliu
[@msiglreith]: https://github.com/msiglreith
[@nicoburns]: https://github.com/nicoburns
[@oscargus]: https://github.com/oscargus
[@ratmice]: https://github.com/ratmice
[@sagudev]: https://github.com/sagudev
[@simbleau]: https://github.com/simbleau
[@timon-schelling]: https://github.com/timon-schelling
[@songhuaixu]: https://github.com/songhuaixu
[@StT191]: https://github.com/StT191
[@TheNachoBIT]: https://github.com/TheNachoB
[@theoparis]: https://github.com/theoparis
[@timtom-dev]: https://github.com/timtom-dev
[@tomcur]: https://github.com/tomcur
[@TrueDoctor]: https://github.com/TrueDoctor
[@waywardmonkeys]: https://github.com/waywardmonkeys
[@xStrom]: https://github.com/xStrom
[@YevheniiKotyrlo]: https://github.com/YevheniiKotyrlo
[@yutannihilation]: https://github.com/yutannihilation
[@zlstringham]: https://github.com/zlstringham

[#416]: https://github.com/linebender/vello/pull/416
[#435]: https://github.com/linebender/vello/pull/435
[#436]: https://github.com/linebender/vello/pull/436
[#454]: https://github.com/linebender/vello/pull/454
[#496]: https://github.com/linebender/vello/pull/496
[#516]: https://github.com/linebender/vello/pull/516
[#521]: https://github.com/linebender/vello/pull/521
[#522]: https://github.com/linebender/vello/pull/522
[#524]: https://github.com/linebender/vello/pull/524
[#526]: https://github.com/linebender/vello/pull/526
[#535]: https://github.com/linebender/vello/pull/535
[#537]: https://github.com/linebender/vello/pull/537
[#538]: https://github.com/linebender/vello/pull/538
[#539]: https://github.com/linebender/vello/pull/539
[#540]: https://github.com/linebender/vello/pull/540
[#544]: https://github.com/linebender/vello/pull/544
[#547]: https://github.com/linebender/vello/pull/547
[#550]: https://github.com/linebender/vello/pull/550
[#551]: https://github.com/linebender/vello/pull/551
[#553]: https://github.com/linebender/vello/pull/553
[#555]: https://github.com/linebender/vello/pull/555
[#560]: https://github.com/linebender/vello/pull/560
[#563]: https://github.com/linebender/vello/pull/563
[#573]: https://github.com/linebender/vello/pull/573
[#575]: https://github.com/linebender/vello/pull/575
[#589]: https://github.com/linebender/vello/pull/589
[#610]: https://github.com/linebender/vello/pull/610
[#612]: https://github.com/linebender/vello/pull/612
[#615]: https://github.com/linebender/vello/pull/615
[#619]: https://github.com/linebender/vello/pull/619
[#626]: https://github.com/linebender/vello/pull/626
[#627]: https://github.com/linebender/vello/pull/627
[#628]: https://github.com/linebender/vello/pull/628
[#630]: https://github.com/linebender/vello/pull/630
[#631]: https://github.com/linebender/vello/pull/631
[#634]: https://github.com/linebender/vello/pull/634
[#635]: https://github.com/linebender/vello/pull/635
[#636]: https://github.com/linebender/vello/pull/636
[#639]: https://github.com/linebender/vello/pull/639
[#641]: https://github.com/linebender/vello/pull/641
[#643]: https://github.com/linebender/vello/pull/643
[#651]: https://github.com/linebender/vello/pull/651
[#654]: https://github.com/linebender/vello/pull/654
[#655]: https://github.com/linebender/vello/pull/655
[#657]: https://github.com/linebender/vello/pull/657
[#659]: https://github.com/linebender/vello/pull/659
[#665]: https://github.com/linebender/vello/pull/665
[#671]: https://github.com/linebender/vello/pull/671
[#675]: https://github.com/linebender/vello/pull/675
[#677]: https://github.com/linebender/vello/pull/677
[#691]: https://github.com/linebender/vello/pull/691
[#694]: https://github.com/linebender/vello/pull/694
[#695]: https://github.com/linebender/vello/pull/695
[#701]: https://github.com/linebender/vello/pull/701
[#706]: https://github.com/linebender/vello/pull/706
[#711]: https://github.com/linebender/vello/pull/711
[#722]: https://github.com/linebender/vello/pull/722
[#733]: https://github.com/linebender/vello/pull/733
[#735]: https://github.com/linebender/vello/pull/735
[#740]: https://github.com/linebender/vello/pull/740
[#742]: https://github.com/linebender/vello/pull/742
[#743]: https://github.com/linebender/vello/pull/743
[#747]: https://github.com/linebender/vello/pull/747
[#754]: https://github.com/linebender/vello/pull/754
[#756]: https://github.com/linebender/vello/pull/756
[#757]: https://github.com/linebender/vello/pull/757
[#758]: https://github.com/linebender/vello/pull/758
[#766]: https://github.com/linebender/vello/pull/766
[#785]: https://github.com/linebender/vello/pull/785
[#791]: https://github.com/linebender/vello/pull/791
[#792]: https://github.com/linebender/vello/pull/792
[#796]: https://github.com/linebender/vello/pull/796
[#802]: https://github.com/linebender/vello/pull/802
[#803]: https://github.com/linebender/vello/pull/803
[#841]: https://github.com/linebender/vello/pull/841
[#1017]: https://github.com/linebender/vello/pull/1017
[#1093]: https://github.com/linebender/vello/pull/1093
[#1096]: https://github.com/linebender/vello/pull/1096
[#1161]: https://github.com/linebender/vello/pull/1161
[#1169]: https://github.com/linebender/vello/pull/1169
[#1173]: https://github.com/linebender/vello/pull/1173
[#1182]: https://github.com/linebender/vello/pull/1182
[#1183]: https://github.com/linebender/vello/pull/1183
[#1187]: https://github.com/linebender/vello/pull/1187
[#1192]: https://github.com/linebender/vello/pull/1192
[#1224]: https://github.com/linebender/vello/pull/1224
[#1229]: https://github.com/linebender/vello/pull/1229
[#1268]: https://github.com/linebender/vello/pull/1268
[#1273]: https://github.com/linebender/vello/pull/1273
[#1280]: https://github.com/linebender/vello/pull/1280
[#1323]: https://github.com/linebender/vello/pull/1323
[#1332]: https://github.com/linebender/vello/pull/1332
[#1342]: https://github.com/linebender/vello/pull/1342
[#1349]: https://github.com/linebender/vello/pull/1349
[#1492]: https://github.com/linebender/vello/pull/1492
[#1534]: https://github.com/linebender/vello/pull/1534
[#1557]: https://github.com/linebender/vello/pull/1557
[#1558]: https://github.com/linebender/vello/pull/1558
[#1594]: https://github.com/linebender/vello/pull/1594
[#1606]: https://github.com/linebender/vello/pull/1606
[#1628]: https://github.com/linebender/vello/pull/1628
[#1632]: https://github.com/linebender/vello/pull/1632
[#1637]: https://github.com/linebender/vello/pull/1637
[#1638]: https://github.com/linebender/vello/pull/1638
[#1643]: https://github.com/linebender/vello/pull/1643
[#1700]: https://github.com/linebender/vello/pull/1700
[#1718]: https://github.com/linebender/vello/pull/1718
[#1774]: https://github.com/linebender/vello/pull/1774
[#1777]: https://github.com/linebender/vello/pull/1777
[#1817]: https://github.com/linebender/vello/pull/1817
[#1847]: https://github.com/linebender/vello/pull/1847
[#1909]: https://github.com/linebender/vello/pull/1909
[#1936]: https://github.com/linebender/vello/pull/1936
[#1939]: https://github.com/linebender/vello/pull/1939
[#1992]: https://github.com/linebender/vello/pull/1992
[#1996]: https://github.com/linebender/vello/pull/1996
[#2000]: https://github.com/linebender/vello/pull/2000
[#2062]: https://github.com/linebender/vello/pull/2062
[#2063]: https://github.com/linebender/vello/pull/2063
[#2090]: https://github.com/linebender/vello/pull/2090
[#2115]: https://github.com/linebender/vello/pull/2115
[#2116]: https://github.com/linebender/vello/pull/2116
[#2117]: https://github.com/linebender/vello/pull/2117
[#2122]: https://github.com/linebender/vello/pull/2122
[#2123]: https://github.com/linebender/vello/pull/2123
[#2124]: https://github.com/linebender/vello/pull/2124
[#2127]: https://github.com/linebender/vello/pull/2127
[#2176]: https://github.com/linebender/vello/pull/2176

[Unreleased]: https://github.com/linebender/vello/compare/v0.12.1...HEAD
[0.12.1]: https://github.com/linebender/vello/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/linebender/vello/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/linebender/vello/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/linebender/vello/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/linebender/vello/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/linebender/vello/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/linebender/vello/compare/v0.6.0...v0.7.0
<!-- Note that this still comparing against 0.5.0, because 0.5.1 is a cherry-picked patch -->
[0.6.0]: https://github.com/linebender/vello/compare/v0.5.0...v0.6.0
[0.5.1]: https://github.com/linebender/vello/compare/v0.5.0...v0.5.1
<!-- Note that this still comparing against 0.4.0, because 0.4.1 is a cherry-picked patch -->
[0.5.0]: https://github.com/linebender/vello/compare/v0.4.0...v0.5.0
[0.4.1]: https://github.com/linebender/vello/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/linebender/vello/compare/v0.3.0...v0.4.0
<!-- Note that this still comparing against 0.2.0, because 0.2.1 is a cherry-picked patch -->
[0.3.0]: https://github.com/linebender/vello/compare/v0.2.0...v0.3.0
[0.2.1]: https://github.com/linebender/vello/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/linebender/vello/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/linebender/vello/releases/tag/v0.1.0

[MSRV]: ../README.md#minimum-supported-rust-version-msrv
[`run_app`]: https://docs.rs/winit/latest/winit/event_loop/struct.EventLoop.html#method.run_app
[stroke-expansion]: https://linebender.org/gpu-stroke-expansion-paper/
[`color`]: https://docs.rs/color/
