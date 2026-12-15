// User interface components: a card with a shadow, buttons, a toggle, a
// slider, checkboxes and a progress bar. Point at the buttons to hover them,
// and press to toggle the switch.

let accent = Color::from_rgb8(108, 92, 255);
let ink = Color::from_rgb8(28, 30, 40);
let muted = Color::from_rgb8(120, 124, 140);

fn label(ctx: &mut RenderContext, text: &str, at: Point, size: f64, color: Color) {
    ctx.glyph_run(&Font::default(), color, Affine::IDENTITY).font_size(size).fill_text(text, at);
}

ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), Color::from_rgb8(232, 234, 241)));

// A card, with a soft shadow drawn as a blurred rounded rectangle.
let card = Rect::from_center_size((width / 2.0, height / 2.0), (420.0, 360.0));
let shadow = BlurredRoundedRect::new(
    card.inflate(0.0, 2.0) + Vec2::new(0.0, 10.0),
    20.0,
    18.0,
    Color::from_rgb8(30, 34, 60).with_alpha(0.18),
);
ctx.fill_blurred_rounded_rect(BlurredRoundedRectDraw::new(shadow));
ctx.fill(FillDraw::new(&card.to_rounded_rect(20.0), css::WHITE));

let x = card.x0 + 32.0;
let mut y = card.y0 + 52.0;

// An avatar: the bundled photo, stretched over 80x60 and clipped to a circle.
let avatar = Circle::new((x + 24.0, y - 8.0), 24.0);
let photo = Image::new(0);
let placement = Affine::translate((x - 16.0, y - 32.0))
    * Affine::scale_non_uniform(80.0 / photo.width, 60.0 / photo.height);
ctx.push_layer(Layer::default().with_clip(&avatar), Affine::IDENTITY);
ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, photo.width, photo.height), &photo).with_transform(placement));
ctx.pop_layer();
label(ctx, "Ferris the Crab", (x + 64.0, y - 12.0), 18.0, ink);
label(ctx, "Rendering engineer", (x + 64.0, y + 8.0), 13.0, muted);

// Two buttons that react to the pointer.
y += 48.0;
fn button(ctx, rect, text, primary, mouse) {
    let hovered = rect.contains(mouse);
    let shape = rect.to_rounded_rect(10.0);
    let color = if primary {
        let top = if hovered { Color::from_rgb8(132, 118, 255) } else { Color::from_rgb8(118, 102, 255) };
        let fill = Gradient::new_linear((0.0, rect.y0), (0.0, rect.y1))
            .with_stops([top, Color::from_rgb8(88, 70, 235)]);
        ctx.fill(FillDraw::new(&shape, &fill));
        css::WHITE
    } else {
        ctx.fill(FillDraw::new(&shape, if hovered { Color::from_rgb8(240, 241, 247) } else { css::WHITE }));
        ctx.stroke(StrokeDraw::new(&shape, &Stroke::new(1.0), Color::from_rgb8(210, 212, 222)));
        Color::from_rgb8(28, 30, 40)
    };
    let w = measure_text(text, 15.0);
    label(ctx, text, (rect.center().x - w / 2.0, rect.center().y + 5.0), 15.0, color);
}
button(ctx, Rect::new(x, y, x + 170.0, y + 44.0), "Follow", true, mouse);
button(ctx, Rect::new(x + 186.0, y, x + 356.0, y + 44.0), "Message", false, mouse);

// A toggle switch, on while a button is pressed.
y += 80.0;
let on = mouse_down;
label(ctx, "Notifications", (x, y + 6.0), 15.0, ink);
let track = RoundedRect::new(x + 304.0, y - 12.0, x + 356.0, y + 16.0, 14.0);
ctx.fill(FillDraw::new(&track, if on { accent } else { Color::from_rgb8(205, 208, 220) }));
ctx.fill(FillDraw::new(&Circle::new((if on { x + 342.0 } else { x + 318.0 }, y + 2.0), 11.0), css::WHITE));

// A slider that follows the time.
y += 52.0;
label(ctx, "Volume", (x, y + 6.0), 15.0, ink);
let value = 0.5 + 0.35 * (time * 0.8).sin();
let left = x + 120.0;
let right = x + 356.0;
let knob = lerp(left, right, value);
let groove = Stroke::new(6.0).with_caps(Cap::Round);
ctx.stroke(StrokeDraw::new(&Line::new((left, y + 2.0), (right, y + 2.0)), &groove, Color::from_rgb8(225, 227, 236)));
ctx.stroke(StrokeDraw::new(&Line::new((left, y + 2.0), (knob, y + 2.0)), &groove, accent));
let lifted = Layer::default().with_filter(Filter::drop_shadow(0.0, 2.0, 3.0, css::BLACK.with_alpha(0.25)));
ctx.push_layer(lifted, Affine::IDENTITY);
ctx.fill(FillDraw::new(&Circle::new((knob, y + 2.0), 11.0), css::WHITE));
ctx.pop_layer();

// Checkboxes.
y += 48.0;
let options = ["Weekly digest", "Mentions"];
for (i, option) in options.iter().enumerate() {
    let bx = x + i as f64 * 180.0;
    let checked = i == 0;
    let box_shape = RoundedRect::new(bx, y - 10.0, bx + 20.0, y + 10.0, 5.0);
    if checked {
        ctx.fill(FillDraw::new(&box_shape, accent));
        let mut tick = BezPath::new();
        tick.move_to((bx + 5.0, y));
        tick.line_to((bx + 9.0, y + 4.0));
        tick.line_to((bx + 15.5, y - 4.0));
        let pen = Stroke::new(2.5).with_caps(Cap::Round).with_join(Join::Round);
        ctx.stroke(StrokeDraw::new(&tick, &pen, css::WHITE));
    } else {
        ctx.stroke(StrokeDraw::new(&box_shape, &Stroke::new(1.5), Color::from_rgb8(190, 194, 208)));
    }
    label(ctx, option, (bx + 30.0, y + 5.0), 15.0, ink);
}

// A progress bar that fills and starts over.
y += 44.0;
let progress = (time / 4.0).fract();
let bar = Rect::new(x, y, x + 356.0, y + 8.0);
ctx.fill(FillDraw::new(&bar.to_rounded_rect(4.0), Color::from_rgb8(225, 227, 236)));
let fill = Gradient::new_linear((bar.x0, 0.0), (bar.x1, 0.0))
    .with_stops([Color::from_rgb8(72, 200, 255), accent]);
let done = Rect::new(bar.x0, bar.y0, lerp(bar.x0, bar.x1, progress), bar.y1);
ctx.fill(FillDraw::new(&done.to_rounded_rect(4.0), &fill));
