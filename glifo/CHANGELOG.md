<!-- Instructions

This changelog follows the patterns described here: <https://keepachangelog.com/en/>.

Subheadings to categorize changes are `added, changed, deprecated, removed, fixed, security`.

-->

# Changelog

## [Unreleased]

This release has an [MSRV][] of 1.89.

### Added

- `BitmapGlyphProvider`, set with `GlyphRunBuilder::bitmap_provider`, which supplies the decoded images of PNG bitmap glyphs. Hosts can use it to draw such glyphs without the `png` feature, for example with a platform image decoder, or to reuse images they have already decoded. Glifo asks it before decoding a PNG itself, and it can answer with `BitmapGlyphImage::Pending` to have the glyph drawn again once the image is ready.
- `GlyphAtlas::mark_used`, which renderers call for every cached glyph that a scene they render draws, so that rendering a scene keeps its glyphs cached. ([#2156][] by [@AdrianEddy][])
- `GlyphAtlas::evict_unused`, which renderers call to make room for an image that doesn't fit into the atlas, by evicting the glyphs that recent frames didn't use. ([#2157][] by [@AdrianEddy][])

### Changed

- Breaking change: `GlyphSkipReason` is now `#[non_exhaustive]`, and has a `BitmapPending` variant for PNG bitmap glyphs whose image the `BitmapGlyphProvider` is still preparing.
- Breaking change: `GlyphRunBuilder::stroke_glyphs`, `GlyphRunBackend::stroke_glyphs` and `GlyphRunRenderer::stroke_glyphs` take the stroke to use. `GlyphRunRenderer::stroke_adjustment` has been removed, since `stroke_glyphs` now applies it itself. ([#2121][] by [@LaurenzV][])
- Breaking change: `DrawSink` and `GlyphRenderer` no longer keep drawing state. `DrawSink::fill` takes a `FillDraw` and replaces `set_transform`, `set_paint`, `set_paint_transform`, `fill_path` and `fill_rect`. `push_clip_layer` and `push_clip` take a `Clip` and a transform, `push_clip` replaces `push_clip_path` and `push_clip_rect`, and `pop_clip_path` has been renamed to `pop_clip`. `GlyphRenderer::stroke` takes a `StrokeDraw` and replaces `stroke_path`, and the state methods of `GlyphRenderer` have been removed. ([#2121][] by [@LaurenzV][])
- Breaking change: `GlyphRunBuilder::new` takes the paint of the run as a `PaintRef` instead of its paint transform. `AtlasPaint` has been removed, `AtlasCommand` records the paint and transform of each command, and `AtlasCommand::PopClipPath` has been renamed to `PopClip`. ([#2121][] by [@LaurenzV][])
- `GlyphAtlas::insert` and `insert_entry` assert in debug builds that the glyph isn't cached yet. ([#2156][] by [@AdrianEddy][])
- Bitmap glyphs that atlas caching draws as pixmaps instead of from the glyph atlas, such as rotated, skewed, mirrored and large ones, keep their decoded images while runs draw them, within an 8 MiB budget, so they are no longer decoded (or requested from the `BitmapGlyphProvider`) on every draw. ([#2159][] by [@AdrianEddy][])

### Fixed

- PNG bitmap glyphs being decoded on every draw, even when they were already in the glyph atlas.
- Skip-ink decorations ignoring each glyph's `y` position, so they cut gaps for glyphs raised above the line and drew through glyphs lowered into it.
- Bitmap glyphs from strikes that share their horizontal ppem but not their vertical one being cached under one key, so that one strike was drawn with the other's image. ([#2159][] by [@AdrianEddy][])

## [0.6.0][] - 2026-12-07

This release has an [MSRV][] of 1.89.

### Added

- `HintCacheConfig`, which sets how many hinting instances a `HintCache` keeps. Set it with `HintCache::with_config` or `GlyphPrepCache::with_hint_cache_config`, and read it with `HintCache::config` or `GlyphPrepCache::hint_cache_config`. The default stays at 16; raise it when a frame draws more combinations of font, size, and variation setting, or every hinted run rebuilds its hinting data. ([#2102][] by [@grebmeg][])

### Changed

- Breaking change: Updated to `skrifa` 0.50, which is exposed through `ColorGlyph::skrifa_glyph`. ([#2127][] by [@LaurenzV][])

### Removed

- Breaking change: `GlyphCaches`, which nothing could use outside Glifo. Renderers keep a `GlyphPrepCache` and a `GlyphAtlas` themselves. ([#2102][] by [@grebmeg][])

## [0.5.0][] - 2026-11-11

This release has an [MSRV][] of 1.89.

### Changed

- Breaking change: Updated to `skrifa` 0.49, which is exposed through `ColorGlyph::skrifa_glyph`. ([#1996][] by [@nicoburns][])

### Fixed

- Synthetic emboldening of unhinted glyphs being scaled down to almost nothing. `FontEmbolden` amounts are now in pixels at the run's font size and scale with the run transform. ([#2049][] by [@nicoburns][])
- COLR glyphs without a `ClipBox`, which includes all COLRv0 glyphs, coming out lighter along the edges of their bounds. ([#2050][] by [@ump45nose][])
- Placement of `sbix` bitmap glyphs. ([#1996][] by [@nicoburns][])

## [0.4.0][] - 2026-10-02

This release has an [MSRV][] of 1.89.

### Changed

- Breaking change: Glyph filling and stroking methods now return `Result<(), GlyphRenderError>`. ([#1944][] by [@LaurenzV][])
- Breaking change: `GlyphAtlas::replay_pending_atlas_commands` now accepts a fallible callback. ([#1890][] by [@LaurenzV][])
- Bitmap glyphs now consistently use bilinear sampling (`ImageQuality::Medium`) instead of switching to bicubic sampling when downscaled. ([#1970][] by [@LaurenzV][])

### Removed

- Breaking change: `renderer::quality_for_scale`. ([#1970][] by [@LaurenzV][])

### Fixed

- Incorrect placement of non-Apple `sbix` glyphs caused by the Apple Color Emoji workaround. ([#1936][] by [@LaurenzV][])
- Incorrect `sbix` glyph placement caused by sign errors in bearing offsets. ([#1939][] by [@LaurenzV][])

## [0.3.0][] - 2026-08-07

This release has an [MSRV][] of 1.88.

### Changed

- Breaking change: Updated `vello_common` to v0.2.0.

## [0.2.0][] - 2026-07-29

This release has an [MSRV][] of 1.88.

### Changed

- Updated Skrifa to v0.44.0. ([#1774][] by [@LaurenzV][])

## [0.1.1][] - 2026-05-30

This release has an [MSRV][] of 1.88.

### Fixed

- Ignored paint transform when rendering glyphs. ([#1668][] by [@LaurenzV][])

### Optimized
- Caching behavior of glyph outlines. ([#1629][] by [@LaurenzV][])
- Performance of rendering COLR glyphs. ([#1672][] by [@LaurenzV][])

## [0.1.0][] - 2026-05-15

This release has an [MSRV][] of 1.88.

The first release of Glifo!

Glifo moved to the Vello repo in [#1539][] and was prepared for release by [@conor-93][], [@grebmeg][], [@jrmoulton][], [@LaurenzV][], [@nicoburns][], [@oscargus][], [@taj-p][], and [@xStrom][].

[@AdrianEddy]: https://github.com/AdrianEddy
[@conor-93]: https://github.com/conor-93
[@grebmeg]: https://github.com/grebmeg
[@jrmoulton]: https://github.com/jrmoulton
[@LaurenzV]: https://github.com/LaurenzV
[@nicoburns]: https://github.com/nicoburns
[@oscargus]: https://github.com/oscargus
[@taj-p]: https://github.com/taj-p
[@ump45nose]: https://github.com/ump45nose
[@xStrom]: https://github.com/xStrom

[#1539]: https://github.com/linebender/vello/pull/1539
[#1629]: https://github.com/linebender/vello/pull/1629
[#1668]: https://github.com/linebender/vello/pull/1668
[#1672]: https://github.com/linebender/vello/pull/1672
[#1774]: https://github.com/linebender/vello/pull/1774
[#1890]: https://github.com/linebender/vello/pull/1890
[#1936]: https://github.com/linebender/vello/pull/1936
[#1939]: https://github.com/linebender/vello/pull/1939
[#1944]: https://github.com/linebender/vello/pull/1944
[#1970]: https://github.com/linebender/vello/pull/1970
[#1996]: https://github.com/linebender/vello/pull/1996
[#2049]: https://github.com/linebender/vello/pull/2049
[#2050]: https://github.com/linebender/vello/pull/2050
[#2102]: https://github.com/linebender/vello/pull/2102
[#2121]: https://github.com/linebender/vello/pull/2121
[#2127]: https://github.com/linebender/vello/pull/2127
[#2156]: https://github.com/linebender/vello/pull/2156
[#2157]: https://github.com/linebender/vello/pull/2157
[#2159]: https://github.com/linebender/vello/pull/2159

[Unreleased]: https://github.com/linebender/vello/compare/glifo-v0.6.0...HEAD
[0.6.0]: https://github.com/linebender/vello/compare/glifo-v0.5.0...glifo-v0.6.0
[0.5.0]: https://github.com/linebender/vello/compare/glifo-v0.4.0...glifo-v0.5.0
[0.4.0]: https://github.com/linebender/vello/compare/glifo-v0.3.0...glifo-v0.4.0
[0.3.0]: https://github.com/linebender/vello/compare/glifo-v0.2.0...glifo-v0.3.0
[0.2.0]: https://github.com/linebender/vello/compare/glifo-v0.1.1...glifo-v0.2.0
[0.1.1]: https://github.com/linebender/vello/compare/glifo-v0.1.0...glifo-v0.1.1
[0.1.0]: https://github.com/linebender/vello/compare/246912ae692cff7719cd95026107cc1aa077f205...glifo-v0.1.0

[MSRV]: README.md#minimum-supported-rust-version-msrv
