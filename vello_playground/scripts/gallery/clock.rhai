// An analog clock that starts at 10:08:30 and runs in real time. Everything is
// drawn around the origin, then placed with one transform.

let seconds = 10.0 * 3600.0 + 8.0 * 60.0 + 30.0 + time;
let radius = width.min(height) * 0.42;
let ink = Color::from_rgb8(30, 32, 40);

let backdrop = Gradient::new_radial((width / 2.0, height / 2.0), width.max(height))
    .with_stops([Color::from_rgb8(40, 44, 58), Color::from_rgb8(14, 15, 20)]);
ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), &backdrop));

let face = Affine::translate((width / 2.0, height / 2.0)) * Affine::scale(radius / 100.0);

// The face, with a soft shadow under it.
let shadow = BlurredRoundedRect::new(Rect::new(-100.0, -96.0, 100.0, 104.0), 100.0, 8.0, css::BLACK.with_alpha(0.5));
ctx.fill_blurred_rounded_rect(BlurredRoundedRectDraw::new(shadow).with_transform(face));
let dial = Gradient::new_linear((0.0, -100.0), (0.0, 100.0))
    .with_stops([Color::from_rgb8(250, 248, 242), Color::from_rgb8(222, 218, 208)]);
ctx.fill(FillDraw::new(&Circle::new((0.0, 0.0), 100.0), &dial).with_transform(face));
ctx.stroke(StrokeDraw::new(&Circle::new((0.0, 0.0), 98.0), &Stroke::new(4.0), ink).with_transform(face));

// Minute marks, thicker for the hours.
for i in 0..60 {
    let d = Vec2::from_angle(i as f64 * TAU / 60.0);
    let hour = i % 5 == 0;
    let mark = Stroke::new(if hour { 3.0 } else { 1.0 });
    let inner = if hour { 80.0 } else { 86.0 };
    let line = Line::new((d * inner).to_point(), (d * 90.0).to_point());
    ctx.stroke(StrokeDraw::new(&line, &mark, ink).with_transform(face));
}
let numerals = ctx.glyph_run(&Font::default(), ink, face).font_size(15.0);
for hour in 1..=12 {
    let d = Vec2::from_angle(hour as f64 * TAU / 12.0 - PI / 2.0);
    let label = format!("{}", hour);
    let p = d * 66.0;
    numerals.fill_text(label, (p.x - measure_text(label, 15.0) / 2.0, p.y + 5.5));
}

// A hand points up at zero, and turns clockwise.
fn hand(ctx, face, turns, length, tail, width, color) {
    let a = turns * TAU - PI / 2.0;
    let d = Vec2::from_angle(a);
    let line = Line::new((d * -tail).to_point(), (d * length).to_point());
    let stroke = Stroke::new(width).with_caps(Cap::Round);
    ctx.stroke(StrokeDraw::new(&line, &stroke, color).with_transform(face));
}
hand(ctx, face, seconds / 43200.0, 50.0, 10.0, 6.0, ink);
hand(ctx, face, seconds / 3600.0 % 1.0, 74.0, 12.0, 4.0, ink);
// The second hand ticks once a second, with a small bounce.
let tick = seconds.floor() + smoothstep(0.0, 0.15, seconds.fract());
hand(ctx, face, tick / 60.0 % 1.0, 82.0, 18.0, 1.5, css::CRIMSON);
ctx.fill(FillDraw::new(&Circle::new((0.0, 0.0), 4.0), css::CRIMSON).with_transform(face));
