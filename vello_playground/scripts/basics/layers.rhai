// Clips, layers and blending. Every `push_layer` needs a matching
// `pop_layer()`; drawing in between happens inside the layer.

ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), Color::from_rgb8(250, 248, 244)));

let r = (width / 8.0).min(height / 3.5);
let y = height / 2.0;
let left = Point::new(width / 6.0, y);
let middle = Point::new(width / 2.0, y);
let right = Point::new(width * 5.0 / 6.0, y);

// 1. A layer clipped to a circle, holding rotating stripes.
ctx.push_layer(Layer::default().with_clip(&Circle::new(left, r)), Affine::IDENTITY);
let spin = Affine::rotate_about(time * 0.5, left);
for i in -10..10 {
    let color = if i % 2 == 0 { css::TEAL } else { css::GOLD };
    let x = left.x + i as f64 * r * 0.2;
    let stripe = Rect::new(x, y - 2.0 * r, x + r * 0.2, y + 2.0 * r);
    ctx.fill(FillDraw::new(&stripe, color).with_transform(spin));
}
ctx.pop_layer();

// 2. A layer with an opacity: the circles are composited together first, so
// where they overlap is no darker than elsewhere.
ctx.push_layer(Layer::default().with_opacity(0.5 + 0.4 * time.sin()), Affine::IDENTITY);
for i in 0..3 {
    let offset = Vec2::from_angle(i as f64 * TAU / 3.0 - PI / 2.0) * r * 0.45;
    ctx.fill(FillDraw::new(&Circle::new(middle + offset, r * 0.6), css::INDIGO));
}
ctx.pop_layer();

// 3. Layers with a blend mode: with Mix::Multiply, overlapping cyan, magenta
// and yellow circles mix like ink.
let inks = [css::CYAN, css::MAGENTA, css::YELLOW];
for i in 0..3 {
    let offset = Vec2::from_angle(i as f64 * TAU / 3.0 - PI / 2.0 + time * 0.3) * r * 0.45;
    ctx.push_layer(Layer::default().with_blend_mode(Mix::Multiply), Affine::IDENTITY);
    ctx.fill(FillDraw::new(&Circle::new(right + offset, r * 0.6), inks[i]));
    ctx.pop_layer();
}

let labels = ctx.glyph_run(&Font::default(), css::DIM_GRAY, Affine::IDENTITY).font_size(14.0);
labels.fill_text("with_clip", (left.x - 30.0, y + r + 30.0));
labels.fill_text("with_opacity", (middle.x - 40.0, y + r + 30.0));
labels.fill_text("with_blend_mode", (right.x - 54.0, y + r + 30.0));
