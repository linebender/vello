#!/usr/bin/env python3
# Copyright 2026 the Vello Authors
# SPDX-License-Identifier: Apache-2.0 OR MIT
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "fonttools==4.65.0",
# ]
# ///

"""Generate the EBDT test font.

Its glyphs have `glyf` outlines and also a monochrome bitmap in an `EBDT` strike,
as Calibri's and Cambria's do. The bitmaps are a solid box, unlike the outlines,
so it's clear which one was drawn.

- `A`: the bitmap's rows are byte-aligned (image format 1), as in Calibri.
- `B`: the bitmap's rows are bit-aligned (image format 2).
"""

import io
from pathlib import Path

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parent
FONT_PATH = ROOT / "ebdt.ttf"

UPEM = 1024
# The size of each cell of the outlines' 5x7 patterns, in font units.
CELL = 128

PATTERNS = {
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 10001 11110 10001 10001 11110",
}
# The strike's size, and the bitmaps' size in pixels.
PPEM = 16
BITMAP_WIDTH = 10
BITMAP_HEIGHT = 12
# The image format of each glyph's bitmap.
IMAGE_FORMATS = {"A": 1, "B": 2}


def outline(char):
    pen = TTGlyphPen(None)
    for y, row in enumerate(PATTERNS[char].split()):
        for x, v in enumerate(row):
            if v != "1":
                continue
            x0, y0 = x * CELL, (6 - y) * CELL
            pen.moveTo((x0, y0))
            pen.lineTo((x0, y0 + CELL))
            pen.lineTo((x0 + CELL, y0 + CELL))
            pen.lineTo((x0 + CELL, y0))
            pen.closePath()
    return pen.glyph()


def line_metrics(direction):
    values = dict(
        ascender=PPEM,
        descender=0,
        widthMax=BITMAP_WIDTH,
        caretSlopeNumerator=0,
        caretSlopeDenominator=0,
        caretOffset=0,
        minOriginSB=0,
        minAdvanceSB=0,
        maxBeforeBL=BITMAP_HEIGHT,
        minAfterBL=0,
        pad1=0,
        pad2=0,
    )
    fields = "".join(f'<{k} value="{v}"/>' for k, v in values.items())
    return f'<sbitLineMetrics direction="{direction}">{fields}</sbitLineMetrics>'


def bitmap_tables(glyph_ids):
    """TTX for EBLC and EBDT tables with one strike holding a solid box for each glyph."""
    first, last = min(glyph_ids.values()), max(glyph_ids.values())
    index_subtables = "".join(
        f'<eblc_index_sub_table_1 imageFormat="{IMAGE_FORMATS[name]}" '
        f'firstGlyphIndex="{gid}" lastGlyphIndex="{gid}">'
        f'<glyphLoc id="{gid}" name="{name}"/>'
        "</eblc_index_sub_table_1>"
        for name, gid in glyph_ids.items()
    )
    eblc = (
        '<EBLC><header version="2.0"/><strike index="0"><bitmapSizeTable>'
        + line_metrics("hori")
        + line_metrics("vert")
        + f'<colorRef value="0"/><startGlyphIndex value="{first}"/>'
        f'<endGlyphIndex value="{last}"/><ppemX value="{PPEM}"/>'
        f'<ppemY value="{PPEM}"/><bitDepth value="1"/><flags value="1"/>'
        "</bitmapSizeTable>"
        + index_subtables
        + "</strike></EBLC>"
    )
    metrics = (
        f'<SmallGlyphMetrics><height value="{BITMAP_HEIGHT}"/>'
        f'<width value="{BITMAP_WIDTH}"/><BearingX value="0"/>'
        f'<BearingY value="{BITMAP_HEIGHT}"/><Advance value="{BITMAP_WIDTH + 1}"/>'
        "</SmallGlyphMetrics>"
    )
    rows = "".join(f'<row value="{"1" * BITMAP_WIDTH}"/>' for _ in range(BITMAP_HEIGHT))
    glyphs = "".join(
        f'<ebdt_bitmap_format_{IMAGE_FORMATS[name]} name="{name}">'
        + metrics
        + f'<bitwiseimagedata bitDepth="1" width="{BITMAP_WIDTH}" height="{BITMAP_HEIGHT}">'
        + rows
        + "</bitwiseimagedata>"
        f"</ebdt_bitmap_format_{IMAGE_FORMATS[name]}>"
        for name in glyph_ids
    )
    ebdt = (
        '<EBDT><header version="2.0"/><strikedata index="0">'
        + glyphs
        + "</strikedata></EBDT>"
    )
    return f'<?xml version="1.0" encoding="UTF-8"?><ttFont>{eblc}{ebdt}</ttFont>'


def main():
    names = [".notdef", "space", *PATTERNS]
    fb = FontBuilder(UPEM, isTTF=True)
    fb.setupGlyphOrder(names)
    fb.setupCharacterMap({32: "space", **{ord(c): c for c in PATTERNS}})
    glyphs = {".notdef": TTGlyphPen(None).glyph(), "space": TTGlyphPen(None).glyph()}
    glyphs.update({c: outline(c) for c in PATTERNS})
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics(
        {".notdef": (UPEM, 0), "space": (UPEM, 0), **{c: (6 * CELL, 0) for c in PATTERNS}}
    )
    fb.setupHorizontalHeader(ascent=UPEM, descent=-256)
    fb.setupNameTable(
        dict(
            copyright="Copyright 2026 the Vello Authors",
            licenseDescription="Licensed under Apache-2.0 OR MIT, at your option.",
            familyName="EBDT Test",
            styleName="Regular",
        )
    )
    fb.setupOS2()
    fb.setupPost()
    fb.font.importXML(io.StringIO(bitmap_tables({c: names.index(c) for c in PATTERNS})))
    fb.save(FONT_PATH)

    # Check that the bitmaps survive a round trip.
    font = TTFont(FONT_PATH)
    for name, image_format in IMAGE_FORMATS.items():
        glyph = font["EBDT"].strikeData[0][name]
        assert type(glyph).__name__ == f"ebdt_bitmap_format_{image_format}", glyph


if __name__ == "__main__":
    main()
