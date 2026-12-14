// A stylized map: land and water from noise, roads as strokes, a park, a
// dashed route that animates along its length, and pins with drop shadows.

let water = Color::from_rgb8(164, 208, 236);
let land = Color::from_rgb8(240, 236, 226);
ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), water));

// The coastline: a closed path whose edge wobbles with noise.
let mut coast = BezPath::new();
coast.move_to((-10.0, -10.0));
let steps = 40;
for i in 0..=steps {
    let y = height * i as f64 / steps as f64;
    let x = width * (0.72 + 0.1 * (noise(y * 0.008, 3.0) - 0.5) * 2.0);
    coast.line_to((x, y));
}
coast.line_to((-10.0, height + 10.0));
coast.close_path();
ctx.fill(FillDraw::new(&coast, land));

// A park and a lake.
let park = RoundedRect::new(width * 0.08, height * 0.1, width * 0.3, height * 0.42, 28.0);
ctx.fill(FillDraw::new(&park, Color::from_rgb8(196, 226, 178)));
let lake = Ellipse::new((width * 0.19, height * 0.28), (width * 0.06, height * 0.07), 0.3);
ctx.fill(FillDraw::new(&lake, water));

// Roads: a wide casing stroke under a narrower fill stroke.
let roads = [
    CubicBez::new(
        (0.0, height * 0.6),
        (width * 0.3, height * 0.5),
        (width * 0.45, height * 0.75),
        (width * 0.8, height * 0.62),
    ),
    Line::new((width * 0.42, 0.0), (width * 0.36, height)),
    Line::new((0.0, height * 0.85), (width * 0.7, height * 0.9)),
];
let casing = Stroke::new(14.0).with_caps(Cap::Round);
for road in roads {
    ctx.stroke(StrokeDraw::new(&road, &casing, Color::from_rgb8(214, 206, 190)));
}
let surface = Stroke::new(10.0).with_caps(Cap::Round);
for road in roads {
    ctx.stroke(StrokeDraw::new(&road, &surface, css::WHITE));
}

// The route, dashed, with the dashes marching from start to finish.
let start = Point::new(width * 0.2, height * 0.62);
let end = Point::new(width * 0.62, height * 0.2);
let mut route = BezPath::new();
route.move_to(start);
route.curve_to((width * 0.4, height * 0.75), (width * 0.3, height * 0.25), end);
let dashes = Stroke::new(5.0).with_caps(Cap::Round).with_dashes(-time * 30.0, [12.0, 10.0]);
ctx.stroke(StrokeDraw::new(&route, &dashes, Color::from_rgb8(66, 112, 255)));

// A map pin: a circle with a point, as one path, with a drop shadow.
fn pin(ctx, tip, color, label) {
    let mut shape = BezPath::new();
    shape.move_to(tip);
    shape.curve_to(tip + Vec2::new(-6.0, -12.0), tip + Vec2::new(-16.0, -20.0), tip + Vec2::new(-16.0, -32.0));
    shape.curve_to(tip + Vec2::new(-16.0, -42.0), tip + Vec2::new(-8.0, -48.0), tip + Vec2::new(0.0, -48.0));
    shape.curve_to(tip + Vec2::new(8.0, -48.0), tip + Vec2::new(16.0, -42.0), tip + Vec2::new(16.0, -32.0));
    shape.curve_to(tip + Vec2::new(16.0, -20.0), tip + Vec2::new(6.0, -12.0), tip);
    shape.close_path();
    let shadow = Filter::drop_shadow(0.0, 3.0, 3.0, css::BLACK.with_alpha(0.35));
    ctx.push_layer(Layer::default().with_filter(shadow), Affine::IDENTITY);
    ctx.fill(FillDraw::new(&shape, color));
    ctx.fill(FillDraw::new(&Circle::new(tip + Vec2::new(0.0, -32.0), 6.0), css::WHITE));
    ctx.pop_layer();

    let w = measure_text(label, 13.0) + 16.0;
    let tag = Rect::new(tip.x + 20.0, tip.y - 44.0, tip.x + 20.0 + w, tip.y - 20.0);
    ctx.fill(FillDraw::new(&tag.to_rounded_rect(12.0), css::WHITE));
    ctx.glyph_run(&Font::default(), Color::from_rgb8(40, 42, 56), Affine::IDENTITY)
        .font_size(13.0)
        .fill_text(label, (tag.x0 + 8.0, tag.y1 - 7.5));
}
pin(ctx, start, Color::from_rgb8(66, 112, 255), "Home");
// The destination pin bounces gently.
let bounce = (time * 3.0).sin().abs() * 6.0;
pin(ctx, end - Vec2::new(0.0, bounce), css::TOMATO, "Café · 12 min");
