// Paths: build a BezPath point by point, parse SVG path data, and compare
// the two fill rules on a self-intersecting star.

ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), Color::from_rgb8(16, 24, 32)));

// A star polygon that visits every second point, so it crosses itself.
fn star(center: Point, radius: f64, points: i64) -> BezPath {
    let mut path = BezPath::new();
    for i in 0..points {
        let angle = (i * 2) as f64 / points as f64 * TAU - PI / 2.0;
        let p = center + Vec2::from_angle(angle) * radius;
        if i == 0 {
            path.move_to(p);
        } else {
            path.line_to(p);
        }
    }
    path.close_path();
    path
}

let r = (width / 8.0).min(height / 4.0);
let y = height * 0.35;

ctx.fill(FillDraw::new(&star(Point::new(width * 0.25, y), r, 5), css::GOLD));
ctx.fill(
    FillDraw::new(&star(Point::new(width * 0.5, y), r, 5), css::GOLD).with_fill_rule(Fill::EvenOdd),
);

let labels = ctx.glyph_run(&Font::default(), css::LIGHT_GRAY, Affine::IDENTITY).font_size(14.0);
labels.fill_text("Fill::NonZero", (width * 0.25 - 45.0, y + r + 28.0));
labels.fill_text("Fill::EvenOdd", (width * 0.5 - 45.0, y + r + 28.0));

// SVG path data, as found in the `d` attribute of an SVG <path>.
let heart = BezPath::from_svg(
    "M 0 -30 C -20 -60 -60 -30 -60 0 C -60 30 -20 50 0 70 C 20 50 60 30 60 0 C 60 -30 20 -60 0 -30 Z",
);
let beat = 1.0 + 0.08 * (time * 6.0).sin().max(0.0);
let placement = Affine::translate((width * 0.75, y)) * Affine::scale(r / 60.0 * beat);
ctx.fill(FillDraw::new(&heart, css::CRIMSON).with_transform(placement));

// A cubic Bézier, with its control polygon.
let p0 = Point::new(width * 0.15, height * 0.82);
let p1 = Point::new(width * 0.35, height * (0.7 - 0.12 * time.sin()));
let p2 = Point::new(width * 0.65, height * (0.82 + 0.1 * time.cos()));
let p3 = Point::new(width * 0.85, height * 0.72);
let mut polygon = BezPath::new();
polygon.move_to(p0);
polygon.line_to(p1);
polygon.line_to(p2);
polygon.line_to(p3);
let dashed = Stroke::new(1.0).with_dashes(0.0, [4.0, 4.0]);
ctx.stroke(StrokeDraw::new(&polygon, &dashed, css::SLATE_GRAY));
let curve = Stroke::new(4.0).with_caps(Cap::Round);
ctx.stroke(StrokeDraw::new(&CubicBez::new(p0, p1, p2, p3), &curve, css::DEEP_SKY_BLUE));
for p in [p0, p1, p2, p3] {
    ctx.fill(FillDraw::new(&Circle::new(p, 5.0), css::WHITE));
}
