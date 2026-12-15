// Strokes: widths, caps, joins and dash patterns. The thin dark line shows
// the path that each thick stroke follows.

ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), Color::from_rgb8(245, 243, 238)));

fn zigzag(x: f64, y: f64, w: f64) -> BezPath {
    let mut path = BezPath::new();
    path.move_to((x, y + 40.0));
    path.line_to((x + w * 0.3, y));
    path.line_to((x + w * 0.6, y + 40.0));
    path.line_to((x + w, y));
    path
}

let caps = [Cap::Butt, Cap::Square, Cap::Round];
let joins = [Join::Miter, Join::Bevel, Join::Round];
let colors = [css::TOMATO, css::MEDIUM_SEA_GREEN, css::ROYAL_BLUE];
let ink = css::BLACK.with_alpha(0.6);
let labels = ctx.glyph_run(&Font::default(), ink, Affine::IDENTITY).font_size(14.0);
// Leave room on the right for the labels.
let w = (width - 300.0).clamp(120.0, 360.0);
let x = (width - w - 200.0) / 2.0;
let top = (height - 330.0) / 2.0;

for i in 0..3 {
    let y = top + i as f64 * 80.0;
    let path = zigzag(x, y, w);
    let thick = Stroke::new(18.0).with_caps(caps[i]).with_join(joins[i]);
    ctx.stroke(StrokeDraw::new(&path, &thick, colors[i]));
    ctx.stroke(StrokeDraw::new(&path, &Stroke::new(1.0), ink));
    labels.fill_text(format!("{:?} + {:?}", caps[i], joins[i]), (x + w + 24.0, y + 26.0));
}

// Dashes; the offset moves with time, so the dashes march around the circle.
let dashed = Stroke::new(6.0)
    .with_caps(Cap::Round)
    .with_dashes(-time * 40.0, [24.0, 12.0, 2.0, 12.0]);
let circle = Circle::new((x + w / 2.0, top + 290.0), 40.0);
ctx.stroke(StrokeDraw::new(&circle, &dashed, css::DARK_ORCHID));
