// Filters. A `Layer` with a filter applies it to everything drawn until the
// matching `pop_layer()`. `fill_blurred_rounded_rect` is a fast special case
// for soft shadows.

ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), Color::from_rgb8(236, 239, 244)));

let w = (width / 4.0).min(220.0);
let h = w * 0.7;
let y = height / 2.0 - h / 2.0;

// 1. A card with a soft shadow.
let x = width / 6.0 - w / 2.0;
let card = Rect::new(x, y, x + w, y + h);
let shadow = BlurredRoundedRect::new(card + Vec2::new(0.0, 8.0), 16.0, 12.0, css::BLACK.with_alpha(0.35));
ctx.fill_blurred_rounded_rect(BlurredRoundedRectDraw::new(shadow));
ctx.fill(FillDraw::new(&card.to_rounded_rect(16.0), css::WHITE));

// 2. A drop shadow that follows any shape.
let center = Point::new(width / 2.0, height / 2.0);
let shadowed = Layer::default().with_filter(Filter::drop_shadow(6.0, 10.0, 6.0, css::BLACK.with_alpha(0.5)));
ctx.push_layer(shadowed, Affine::IDENTITY);
let square = RoundedRect::from_rect(Rect::from_center_size(center, (h, h)), 20.0);
ctx.fill(FillDraw::new(&square, css::CORAL).with_transform(Affine::rotate_about(time * 0.4, center)));
ctx.pop_layer();

// 3. A Gaussian blur whose strength pulses with time.
let c = Point::new(width * 5.0 / 6.0, height / 2.0);
ctx.push_layer(Layer::default().with_filter(Filter::blur(6.0 + 6.0 * time.sin())), Affine::IDENTITY);
ctx.fill(FillDraw::new(&Circle::new(c, h * 0.45), css::ROYAL_BLUE));
ctx.glyph_run(&Font::default(), css::WHITE, Affine::IDENTITY)
    .font_size(24.0)
    .fill_text("blur", (c.x - 22.0, c.y + 8.0));
ctx.pop_layer();
