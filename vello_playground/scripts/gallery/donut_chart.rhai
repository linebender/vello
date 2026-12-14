// A donut chart with a legend. Slices are annular `CircleSegment`s; point at
// one to move it out and show its share in the middle.

let labels = ["Rust", "WGSL", "TypeScript", "Python", "Other"];
let shares = [48.0, 21.0, 14.0, 10.0, 7.0];
let colors = [
    Color::from_rgb8(255, 122, 89),
    Color::from_rgb8(198, 92, 255),
    Color::from_rgb8(79, 140, 255),
    Color::from_rgb8(72, 220, 170),
    Color::from_rgb8(120, 128, 150),
];

ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), Color::from_rgb8(18, 18, 26)));

let radius = (height * 0.36).min(width * 0.25);
let center = Point::new(width * 0.36, height / 2.0);
let inner = radius * 0.6;
let total = shares.reduce(|sum, x| sum + x, 0.0);

// The slices sweep in clockwise from the top when the scene starts.
let reveal = smoothstep(0.0, 1.0, time / 1.2);
let mut angle = -PI / 2.0;
let mut selected = -1;
let pointer_angle = (mouse.y - center.y).atan2(mouse.x - center.x);
let pointer_distance = center.distance(mouse);
for (i, share) in shares.iter().enumerate() {
    let sweep = share / total * TAU * reveal;
    // Angles from atan2 are in -PI..PI, so compare in the same range.
    let middle = angle + sweep / 2.0;
    let delta = (pointer_angle - middle + PI).rem_euclid(TAU) - PI;
    let hovered = pointer_distance > inner && pointer_distance < radius + 12.0 && delta.abs() < sweep / 2.0;
    let offset = if hovered { Vec2::from_angle(middle) * 10.0 } else { Vec2::ZERO };
    if hovered {
        selected = i;
    }

    let slice = CircleSegment::new(center + offset, radius, inner, angle + 0.01, sweep - 0.02);
    ctx.fill(FillDraw::new(&slice, colors[i]));
    angle += sweep;
}

// The selected slice, or the number of commits, in the middle.
let value = if selected >= 0 {
    format!("{}%", shares[selected] as i64)
} else {
    format!("{}", (1284.0 * reveal).round() as i64)
};
let caption = if selected >= 0 { labels[selected] } else { "commits" };
let roboto = Font::default();
let dim = css::WHITE.with_alpha(0.5);
ctx.glyph_run(&roboto, css::WHITE, Affine::IDENTITY)
    .font_size(32.0)
    .fill_text(value, (center.x - measure_text(value, 32.0) / 2.0, center.y + 6.0));
ctx.glyph_run(&roboto, dim, Affine::IDENTITY)
    .font_size(13.0)
    .fill_text(caption, (center.x - measure_text(caption, 13.0) / 2.0, center.y + 28.0));

// The legend.
let x = width * 0.68;
let mut y = height / 2.0 - labels.len() as f64 * 32.0 / 2.0 + 16.0;
let names = ctx.glyph_run(&roboto, css::WHITE, Affine::IDENTITY).font_size(15.0);
let percentages = ctx.glyph_run(&roboto, dim, Affine::IDENTITY).font_size(15.0);
for (i, label) in labels.iter().enumerate() {
    ctx.fill(FillDraw::new(&RoundedRect::new(x, y - 12.0, x + 14.0, y + 2.0, 4.0), colors[i]));
    names.fill_text(label, (x + 24.0, y));
    percentages.fill_text(format!("{}%", shares[i] as i64), (x + 130.0, y));
    y += 32.0;
}
