// Welcome to the Vello Playground!
//
// Scenes are written in Rhai, a scripting language with Rust syntax, and are
// drawn with Vello's API. The preview updates as you type; press Ctrl+Enter
// (Cmd+Enter on macOS) to run the script manually.
//
// Every frame, the script runs from the top with these values in scope:
//   ctx            the render context: ctx.fill(FillDraw::new(&shape, paint))
//   width, height  the canvas size in logical pixels
//   time, frame    seconds and frames since the scene started
//   mouse          the pointer position, as a Point
//
// The Docs button opens a reference of everything you can draw.

let background = Gradient::new_linear((0.0, 0.0), (0.0, height))
    .with_stops([Color::from_rgb8(20, 20, 36), Color::from_rgb8(48, 28, 70)]);
ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), &background));

let center = Point::new(width / 2.0, height / 2.0);
let radius = width.min(height) * 0.32;

// A slowly turning ring of circles, each with its own hue.
let count = 12;
for i in 0..count {
    let angle = i as f64 / count as f64 * TAU + time * 0.4;
    let p = center + Vec2::from_angle(angle) * radius;
    let color = Color::hsl(i as f64 * 30.0, 0.75, 0.62);
    ctx.fill(FillDraw::new(&Circle::new(p, radius * 0.16), color));
}

// A translucent card with an outline.
let card = RoundedRect::new(
    center.x - 110.0,
    center.y - 36.0,
    center.x + 110.0,
    center.y + 36.0,
    18.0,
);
ctx.fill(FillDraw::new(&card, css::WHITE.with_alpha(0.08)));
ctx.stroke(StrokeDraw::new(&card, &Stroke::new(1.5), css::WHITE.with_alpha(0.5)));

// Text uses a bundled copy of Roboto.
let label = "Hello, Vello!";
let size = 30.0;
let origin = (center.x - measure_text(label, size) / 2.0, center.y + 10.0);
ctx.glyph_run(&Font::default(), css::WHITE, Affine::IDENTITY)
    .font_size(size)
    .fill_text(label, origin);
