// An audio visualizer: bars around a circle and a waveform, driven by noise
// standing in for audio levels. Mirrored halves keep it symmetric.

let backdrop = Gradient::new_radial((width / 2.0, height / 2.0), width.max(height) * 0.6)
    .with_stops([Color::from_rgb8(30, 18, 48), Color::from_rgb8(8, 8, 14)]);
ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), &backdrop));

let center = Point::new(width / 2.0, height / 2.0);
let radius = width.min(height) * 0.22;
let bars = 48;

// A pulse on every "beat", twice a second.
let beat = (1.0 - (time * 2.0).fract()).powi(3);

let bar = Stroke::new(radius * 0.06).with_caps(Cap::Round);
for i in 0..bars {
    // Bars mirror around the vertical axis, so each level is used twice.
    let k = if i < bars / 2 { i } else { bars - 1 - i };
    let level = noise(k as f64 * 0.35, time * 1.5).powf(1.5) * (0.6 + 0.4 * beat);
    let angle = (i as f64 + 0.5) / bars as f64 * TAU - PI / 2.0;
    let d = Vec2::from_angle(angle);
    let inner = center + d * (radius * 1.08);
    let outer = center + d * (radius * (1.12 + 0.9 * level));
    let color = Color::hsl(280.0 + 80.0 * level, 0.9, 0.55 + 0.25 * level);
    ctx.stroke(StrokeDraw::new(&Line::new(inner, outer), &bar, color));
}

// The disc in the middle swells with the beat.
let disc = Circle::new(center, radius * (0.96 + 0.06 * beat));
let r = disc.radius;
let glow = Gradient::new_linear((center.x - r, center.y - r), (center.x + r, center.y + r))
    .with_stops([Color::from_rgb8(255, 92, 170), Color::from_rgb8(120, 80, 255)]);
ctx.fill(FillDraw::new(&disc, &glow));

// A waveform across the disc, clipped to it.
ctx.push_layer(Layer::default().with_clip(&disc), Affine::IDENTITY);
let mut wave = BezPath::new();
let steps = 80;
for s in 0..=steps {
    let t = s as f64 / steps as f64;
    let x = center.x - r + 2.0 * r * t;
    let envelope = (t * PI).sin();
    let y = center.y + envelope * r * 0.35 * (noise(t * 6.0, time * 3.0) - 0.5) * 2.0;
    if s == 0 {
        wave.move_to((x, y));
    } else {
        wave.line_to((x, y));
    }
}
let line = Stroke::new(3.0).with_join(Join::Round);
ctx.stroke(StrokeDraw::new(&wave, &line, css::WHITE.with_alpha(0.9)));
ctx.pop_layer();
