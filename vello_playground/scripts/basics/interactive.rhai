// Move the pointer over the canvas, and press a button. `mouse` is the
// pointer position and `mouse_down` whether a button is pressed. `noise(x, y)`
// is smooth value noise, and `rand(seed)` a repeatable random number.

ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), Color::from_rgb8(10, 12, 20)));

let spacing = 22.0;
let columns = (width / spacing).ceil().to_int();
let rows = (height / spacing).ceil().to_int();
let reach = if mouse_down { 220.0 } else { 140.0 };

let hair = Stroke::new(2.0).with_caps(Cap::Round);
for row in 0..rows {
    for col in 0..columns {
        let p = Point::new((col as f64 + 0.5) * spacing, (row as f64 + 0.5) * spacing);
        let angle = noise(p.x * 0.006, p.y * 0.006 + time * 0.15) * TAU * 2.0;
        let near = (1.0 - p.distance(mouse) / reach).max(0.0);
        let length = spacing * (0.3 + 0.7 * near);
        let d = Vec2::from_angle(angle) * (length / 2.0);
        let color = Color::hsla(200.0 + 120.0 * near, 0.8, 0.45 + 0.3 * near, 0.35 + 0.65 * near);
        ctx.stroke(StrokeDraw::new(&Line::new(p - d, p + d), &hair, color));
    }
}

// Sparkles at random but repeatable positions.
for i in 0..40 {
    let x = rand(i) * width;
    let y = rand(i + 1000) * height;
    let twinkle = 0.5 + 0.5 * (time * 3.0 + rand(i + 2000) * TAU).sin();
    ctx.fill(FillDraw::new(&Circle::new((x, y), 1.5), css::WHITE.with_alpha(twinkle)));
}

let cursor = Circle::new(mouse, if mouse_down { 14.0 } else { 8.0 });
ctx.stroke(StrokeDraw::new(&cursor, &Stroke::new(2.0), css::WHITE.with_alpha(0.9)));
