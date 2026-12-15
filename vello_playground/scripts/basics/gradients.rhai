// Linear, radial and sweep gradients (rows), each with the three extend
// modes (columns). Stops are either colors, which are spaced evenly, or
// [offset, color] pairs.

ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), Color::from_rgb8(22, 22, 28)));

let stops = [css::CRIMSON, css::GOLD, css::DEEP_SKY_BLUE];
let extends = [Extend::Pad, Extend::Repeat, Extend::Reflect];
let names = ["Pad", "Repeat", "Reflect"];
let labels = ctx.glyph_run(&Font::default(), css::LIGHT_GRAY, Affine::IDENTITY).font_size(15.0);

let gap = 18.0;
let cell = ((width - 4.0 * gap) / 3.0).min((height - 60.0 - 4.0 * gap) / 3.0).max(30.0);
let x0 = (width - 3.0 * cell - 2.0 * gap) / 2.0;
let y0 = (height - 3.0 * cell - 2.0 * gap) / 2.0 + 14.0;

for col in 0..3 {
    let x = x0 + col as f64 * (cell + gap);
    labels.fill_text(names[col], (x, y0 - 10.0));

    for row in 0..3 {
        let y = y0 + row as f64 * (cell + gap);
        let c = Point::new(x + cell / 2.0, y + cell / 2.0);
        let wave = (time + col as f64).sin() * cell * 0.05;
        let gradient = if row == 0 {
            Gradient::new_linear((c.x - cell * 0.15 + wave, c.y), (c.x + cell * 0.15 + wave, c.y))
        } else if row == 1 {
            Gradient::new_radial(c, cell * 0.18 + wave)
        } else {
            Gradient::new_sweep(c, time, time + PI / 2.0)
        };
        let paint = gradient.with_stops(stops).with_extend(extends[col]);
        ctx.fill(FillDraw::new(&RoundedRect::new(x, y, x + cell, y + cell, 12.0), &paint));
    }
}

// Explicit stop offsets, and transparent stops.
let bar = Rect::new(x0, y0 + 3.0 * cell + 2.0 * gap + 12.0, x0 + 3.0 * cell + 2.0 * gap, y0 + 3.0 * cell + 2.0 * gap + 24.0);
let fade = Gradient::new_linear((bar.x0, 0.0), (bar.x1, 0.0))
    .with_stops([[0.0, css::WHITE.with_alpha(0.0)], [0.8, css::WHITE], [1.0, css::HOT_PINK]]);
ctx.fill(FillDraw::new(&bar.to_rounded_rect(6.0), &fade));
