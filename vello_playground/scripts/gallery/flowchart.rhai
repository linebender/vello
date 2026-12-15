// A node graph, like a shader or audio editor: rounded boxes with ports, and
// Bézier wires with dots flowing along them. Point at a node to highlight it
// and its wires.

let nodes = [
    #{ title: "Image", detail: "photo.png", x: 0.06, y: 0.18, color: Color::from_rgb8(72, 200, 255) },
    #{ title: "Noise", detail: "scale 0.02", x: 0.06, y: 0.62, color: Color::from_rgb8(72, 220, 170) },
    #{ title: "Blend", detail: "multiply", x: 0.40, y: 0.38, color: Color::from_rgb8(198, 92, 255) },
    #{ title: "Blur", detail: "radius 6", x: 0.40, y: 0.78, color: Color::from_rgb8(255, 196, 92) },
    #{ title: "Output", detail: "720 × 480", x: 0.72, y: 0.52, color: Color::from_rgb8(255, 122, 89) },
];
let wires = [[0, 2], [1, 2], [1, 3], [2, 4], [3, 4]];
let node_size = Vec2::new(150.0, 64.0);

let background = Color::from_rgb8(22, 24, 30);
ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), background));

// A dotted grid in the background.
let dot = css::WHITE.with_alpha(0.07);
for gx in (0..(width as i64)).step_by(24) {
    for gy in (0..(height as i64)).step_by(24) {
        ctx.fill(FillDraw::new(&Rect::new(gx as f64, gy as f64, gx as f64 + 2.0, gy as f64 + 2.0), dot));
    }
}

// The point at `t` in 0..1 along a cubic Bézier curve.
fn cubic_point(p0, p1, p2, p3, t) {
    let u = 1.0 - t;
    let v = p0.to_vec2() * (u * u * u) + p1.to_vec2() * (3.0 * u * u * t)
        + p2.to_vec2() * (3.0 * u * t * t) + p3.to_vec2() * (t * t * t);
    v.to_point()
}

fn node_rect(node, width, height, size) {
    Rect::from_origin_size((node.x * width, node.y * height - size.y / 2.0), (size.x, size.y))
}

let mut hovered = -1;
for (i, node) in nodes.iter().enumerate() {
    if node_rect(node, width, height, node_size).contains(mouse) {
        hovered = i;
    }
}

// Wires go from the right side of one node to the left side of another, as a
// cubic Bézier with horizontal tangents at both ends.
for wire in wires {
    let a = node_rect(nodes[wire[0]], width, height, node_size);
    let b = node_rect(nodes[wire[1]], width, height, node_size);
    let p0 = Point::new(a.x1, a.center().y);
    let p3 = Point::new(b.x0, b.center().y);
    let reach = (p3.x - p0.x).abs() * 0.5 + 30.0;
    let p1 = p0 + Vec2::new(reach, 0.0);
    let p2 = p3 - Vec2::new(reach, 0.0);
    let lit = hovered == wire[0] || hovered == wire[1];
    let color = nodes[wire[0]].color.with_alpha(if lit { 1.0 } else { 0.55 });
    let stroke = Stroke::new(if lit { 3.5 } else { 2.5 });
    ctx.stroke(StrokeDraw::new(&CubicBez::new(p0, p1, p2, p3), &stroke, color));
    // Dots flowing along the wire, placed by evaluating the curve.
    for k in 0..3 {
        let t = (time * 0.4 + k as f64 / 3.0).fract();
        ctx.fill(FillDraw::new(&Circle::new(cubic_point(p0, p1, p2, p3, t), 3.5), color));
    }
}

for (i, node) in nodes.iter().enumerate() {
    let r = node_rect(node, width, height, node_size);
    let lit = i == hovered;
    let shadow = BlurredRoundedRect::new(r + Vec2::new(0.0, 6.0), 12.0, 8.0, css::BLACK.with_alpha(0.4));
    ctx.fill_blurred_rounded_rect(BlurredRoundedRectDraw::new(shadow));
    let card = r.to_rounded_rect(12.0);
    ctx.fill(FillDraw::new(&card, if lit { Color::from_rgb8(52, 56, 70) } else { Color::from_rgb8(40, 43, 54) }));
    // The header strip, clipped to the node's rounded corners.
    ctx.push_layer(Layer::default().with_clip(&card), Affine::IDENTITY);
    let header = Rect::new(r.x0, r.y0, r.x1, r.y0 + 26.0);
    ctx.fill(FillDraw::new(&header, node.color.with_alpha(if lit { 0.5 } else { 0.3 })));
    ctx.pop_layer();
    let outline = Stroke::new(if lit { 2.0 } else { 1.0 });
    ctx.stroke(StrokeDraw::new(&card, &outline, if lit { node.color } else { css::WHITE.with_alpha(0.12) }));

    ctx.glyph_run(&Font::default(), css::WHITE, Affine::IDENTITY)
        .font_size(13.0)
        .fill_text(node.title, (r.x0 + 12.0, r.y0 + 18.0));
    ctx.glyph_run(&Font::default(), css::WHITE.with_alpha(0.45), Affine::IDENTITY)
        .font_size(12.0)
        .fill_text(node.detail, (r.x0 + 12.0, r.y1 - 13.0));

    // Ports on both sides.
    for p in [Point::new(r.x0, r.center().y), Point::new(r.x1, r.center().y)] {
        ctx.fill(FillDraw::new(&Circle::new(p, 6.0), background));
        ctx.fill(FillDraw::new(&Circle::new(p, 4.0), node.color));
    }
}
