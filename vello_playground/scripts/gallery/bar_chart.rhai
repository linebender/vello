// A bar chart with gridlines and labels. The bars grow in when the scene
// starts; point at a bar to highlight it and show its value.

let labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"];
let values = [42.0, 58.0, 35.0, 71.0, 64.0, 88.0, 76.0, 93.0];
let max_value = 100.0;
let background = Color::from_rgb8(17, 20, 28);

fn label(ctx: &mut RenderContext, text: &str, at: Point, size: f64, color: Color) {
    ctx.glyph_run(&Font::default(), color, Affine::IDENTITY).font_size(size).fill_text(text, at);
}

ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), background));

// The plot area, inside margins for the title and the axis labels.
let plot = Rect::new(64.0, 84.0, width - 32.0, height - 44.0);

label(ctx, "Monthly active users", (plot.x0, 40.0), 22.0, css::WHITE);
label(ctx, "Thousands, 2026", (plot.x0, 62.0), 13.0, css::WHITE.with_alpha(0.5));

// Horizontal gridlines, labelled on the left.
let hairline = Stroke::new(1.0);
for i in 0..=4 {
    let value = max_value * i as f64 / 4.0;
    let y = plot.y1 - plot.height() * i as f64 / 4.0;
    let line = Line::new((plot.x0, y), (plot.x1, y));
    ctx.stroke(StrokeDraw::new(&line, &hairline, css::WHITE.with_alpha(if i == 0 { 0.35 } else { 0.08 })));
    let text = format!("{}", value as i64);
    label(ctx, text, (plot.x0 - 12.0 - measure_text(text, 12.0), y + 4.0), 12.0, css::WHITE.with_alpha(0.5));
}

let slot = plot.width() / values.len() as f64;
for (i, value) in values.iter().enumerate() {
    let x = plot.x0 + slot * i as f64;
    // Each bar starts growing a little after the one before it.
    let grow = smoothstep(0.0, 1.0, (time - i as f64 * 0.08) / 0.8);
    let top = plot.y1 - plot.height() * value / max_value * grow;
    let bar = Rect::new(x + slot * 0.2, top, x + slot * 0.8, plot.y1);
    let hovered = mouse.x >= x && mouse.x < x + slot && mouse.y > plot.y0 && mouse.y < plot.y1;

    let colors = if hovered {
        [Color::from_rgb8(255, 206, 110), Color::from_rgb8(255, 140, 66)]
    } else {
        [Color::from_rgb8(124, 156, 255), Color::from_rgb8(90, 92, 230)]
    };
    let fill = Gradient::new_linear((0.0, bar.y0), (0.0, bar.y1)).with_stops(colors);
    ctx.fill(FillDraw::new(&bar.to_rounded_rect((6.0, 6.0, 0.0, 0.0)), &fill));

    let month = labels[i];
    let at = (x + (slot - measure_text(month, 13.0)) / 2.0, plot.y1 + 22.0);
    label(ctx, month, at, 13.0, css::WHITE.with_alpha(if hovered { 1.0 } else { 0.6 }));

    if hovered {
        let text = format!("{}k", value as i64);
        let w = measure_text(text, 14.0) + 16.0;
        let tip = Rect::new(bar.center().x - w / 2.0, top - 34.0, bar.center().x + w / 2.0, top - 8.0);
        ctx.fill(FillDraw::new(&tip.to_rounded_rect(6.0), css::WHITE));
        label(ctx, text, (tip.x0 + 8.0, tip.y1 - 8.0), 14.0, background);
    }
}
