// Dashboard gauges: arcs with tick marks, a gradient track and a needle. The
// readings drift with smooth noise.

fn gauge(ctx, center, radius, value, label, unit, colors) {
    let start = PI * 0.75;
    let sweep = PI * 1.5;

    // The track, then the filled part on top of it.
    let track = Stroke::new(radius * 0.14).with_caps(Cap::Round);
    let arc = Arc::new(center, (radius, radius), start, sweep, 0.0);
    ctx.stroke(StrokeDraw::new(&arc, &track, css::WHITE.with_alpha(0.08)));
    // Sweep gradient angles run from 0 to TAU, so the gradient is turned to start a little
    // before the arc, leaving room for the round cap.
    let lead = 0.2;
    let fill = Paint::new(Gradient::new_sweep(center, lead, lead + sweep).with_stops(colors))
        .with_transform(Affine::rotate_about(start - lead, center));
    let filled = Arc::new(center, (radius, radius), start, sweep * value, 0.0);
    ctx.stroke(StrokeDraw::new(&filled, &track, &fill));

    // Tick marks every tenth, longer every half.
    for i in 0..=10 {
        let a = start + sweep * i as f64 / 10.0;
        let d = Vec2::from_angle(a);
        let long = i % 5 == 0;
        let r0 = radius * if long { 0.68 } else { 0.74 };
        let tick = Stroke::new(if long { 2.5 } else { 1.5 }).with_caps(Cap::Round);
        let line = Line::new(center + d * r0, center + d * (radius * 0.8));
        ctx.stroke(StrokeDraw::new(&line, &tick, css::WHITE.with_alpha(if long { 0.7 } else { 0.35 })));
    }

    // The needle is a thin triangle around a hub.
    let a = start + sweep * value;
    let d = Vec2::from_angle(a);
    let n = Vec2::new(-d.y, d.x) * (radius * 0.04);
    let mut needle = BezPath::new();
    needle.move_to(center + d * (radius * 0.72));
    needle.line_to(center + n);
    needle.line_to(center - n);
    needle.close_path();
    ctx.fill(FillDraw::new(&needle, css::WHITE));
    ctx.fill(FillDraw::new(&Circle::new(center, radius * 0.07), css::WHITE));

    let text = format!("{}{}", (value * 100.0).round() as i64, unit);
    let size = radius * 0.28;
    ctx.glyph_run(&Font::default(), css::WHITE, Affine::IDENTITY)
        .font_size(size)
        .fill_text(text, (center.x - measure_text(text, size) / 2.0, center.y + radius * 0.5));
    let size = radius * 0.13;
    ctx.glyph_run(&Font::default(), css::WHITE.with_alpha(0.5), Affine::IDENTITY)
        .font_size(size)
        .fill_text(label, (center.x - measure_text(label, size) / 2.0, center.y + radius * 0.74));
}

ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), Color::from_rgb8(16, 18, 24)));

ctx.glyph_run(&Font::default(), css::WHITE, Affine::IDENTITY)
    .font_size(22.0)
    .fill_text("Server health", (32.0, 44.0));
ctx.glyph_run(&Font::default(), css::WHITE.with_alpha(0.5), Affine::IDENTITY)
    .font_size(13.0)
    .fill_text("eu-west-1 · live", (32.0, 66.0));

let radius = (width / 7.5).min(height * 0.3);
let y = height / 2.0 + 20.0;
let readings = [
    ["CPU", "%", [css::LIME_GREEN, css::GOLD, css::TOMATO]],
    ["Memory", "%", [css::DEEP_SKY_BLUE, css::MEDIUM_PURPLE]],
    ["Battery", "%", [css::TOMATO, css::GOLD, css::SPRING_GREEN]],
];
for (i, reading) in readings.iter().enumerate() {
    let x = width * (i as f64 + 0.5) / 3.0;
    let value = noise(i as f64 * 10.0, time * 0.3).clamp(0.02, 0.98);
    gauge(ctx, Point::new(x, y), radius, value, reading[0], reading[1], reading[2]);
}
