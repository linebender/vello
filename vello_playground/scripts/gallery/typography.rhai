// A poster: text sized and aligned with `measure_text`, filled with gradients,
// outlined with strokes, and clipped. Text uses the bundled Roboto.

let paper = Color::from_rgb8(248, 244, 236);
let ink = Color::from_rgb8(24, 22, 30);
let roboto = Font::default();
ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), paper));

let margin = 40.0;

// Small caps-style label, letter by letter for extra spacing.
let label = "VELLO  PLAYGROUND";
let letters = ctx.glyph_run(&roboto, css::TOMATO, Affine::IDENTITY).font_size(13.0);
let mut x = margin;
for ch in label.chars() {
    let s = ch.to_string();
    letters.fill_text(s, (x, 56.0));
    x += measure_text(s, 13.0) + 3.0;
}

// The headline is sized to fill the width, leaving room below for the rest.
let headline = "Vectors";
let size = ((width - 2.0 * margin) / measure_text(headline, 100.0) * 100.0).min((height - 230.0) / 1.75);
let baseline = 56.0 + size * 0.9;
let fill = Gradient::new_linear((margin, 0.0), (margin + measure_text(headline, size), 0.0))
    .with_stops([Color::from_rgb8(255, 122, 89), Color::from_rgb8(198, 92, 255), Color::from_rgb8(79, 140, 255)]);
ctx.glyph_run(&roboto, &fill, Affine::IDENTITY).font_size(size).fill_text(headline, (margin, baseline));

// The same word, outlined and offset, behind a band that reveals it.
let band = Rect::new(0.0, baseline + 16.0, width, baseline + 16.0 + size * 0.82);
ctx.fill(FillDraw::new(&band, ink));
ctx.push_layer(Layer::default().with_clip(&band), Affine::IDENTITY);
let drift = (time * 0.5).sin() * 40.0;
ctx.glyph_run(&roboto, paper, Affine::IDENTITY)
    .font_size(size)
    .stroke_text(&Stroke::new(1.5), headline, (margin + drift, band.y1 - size * 0.12));
ctx.pop_layer();

// Body text, right-aligned line by line.
let lines = ["Paths, gradients, images and text,", "rendered by Vello on the CPU,", "in your browser."];
let size = 16.0;
let body = ctx.glyph_run(&roboto, ink, Affine::IDENTITY).font_size(size);
let mut y = band.y1 + 40.0;
for line in lines {
    body.fill_text(line, (width - margin - measure_text(line, size), y));
    y += size * 1.5;
}

// A rotated stamp in the corner.
let stamp_transform = Affine::translate((margin + 60.0, band.y1 + 58.0)) * Affine::rotate(-0.25);
let ring = Circle::new((0.0, 0.0), 44.0);
ctx.stroke(StrokeDraw::new(&ring, &Stroke::new(2.0), css::TOMATO).with_transform(stamp_transform));
let stamp = "2D";
ctx.glyph_run(&roboto, css::TOMATO, stamp_transform)
    .font_size(30.0)
    .fill_text(stamp, (-measure_text(stamp, 30.0) / 2.0, 11.0));
