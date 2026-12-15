// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

// The API reference shown in the docs drawer. Every snippet is a complete script that runs on
// its own, so that inserting it into an empty editor draws something.

export const DOCS = [
  {
    title: 'The basics',
    text: `The script runs from the top for every frame, and draws with <code>ctx</code>, Vello's
      render context. The context keeps no drawing state: each call takes everything it draws
      with, such as a <code>FillDraw</code> of a shape and a paint. These variables are always
      defined: <code>width</code> and <code>height</code> (the canvas size in logical pixels),
      <code>time</code> (seconds since the start), <code>frame</code> (the frame number),
      <code>mouse</code> (the pointer position, a <code>Point</code>),
      <code>mouse_down</code>, and <code>state</code> (a map that keeps values from one frame to
      the next, until the code changes or time restarts).`,
    code: `ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), css::MIDNIGHT_BLUE));

let r = 40.0 + 10.0 * (time * 3.0).sin();
ctx.fill(FillDraw::new(&Circle::new(mouse, r), css::GOLD));`,
  },
  {
    title: 'Shapes',
    text: `<code>FillDraw::new</code> and <code>StrokeDraw::new</code> take any shape. Angles are
      in radians; <code>PI</code> and <code>TAU</code> are defined.`,
    code: `ctx.fill(FillDraw::new(&Circle::new((80.0, 80.0), 50.0), css::TOMATO));
ctx.fill(FillDraw::new(&RoundedRect::new(150.0, 30.0, 300.0, 130.0, 16.0), css::TOMATO));
ctx.fill(FillDraw::new(&Ellipse::new((390.0, 80.0), (60.0, 35.0), PI / 6.0), css::TOMATO));
ctx.fill(FillDraw::new(&CircleSegment::new((80.0, 220.0), 50.0, 25.0, 0.0, PI * 1.5), css::TOMATO));
ctx.fill(FillDraw::new(&Rect::from_origin_size((150.0, 180.0), (150.0, 80.0)), css::TOMATO));
let stroke = Stroke::new(4.0);
ctx.stroke(StrokeDraw::new(&Line::new((330.0, 180.0), (450.0, 260.0)), &stroke, css::TOMATO));
ctx.stroke(StrokeDraw::new(&Arc::new((390.0, 220.0), 40.0, 0.0, PI), &stroke, css::TOMATO));`,
  },
  {
    title: 'Paths',
    text: `Build a <code>BezPath</code> point by point, or parse SVG path data.
      <code>with_fill_rule</code> picks <code>Fill::NonZero</code>, the default, or
      <code>Fill::EvenOdd</code>.`,
    code: `let mut path = BezPath::new();
path.move_to((40.0, 200.0));
path.line_to((100.0, 60.0));
path.quad_to((160.0, 0.0), (220.0, 60.0));
path.curve_to((260.0, 120.0), (300.0, 20.0), (340.0, 200.0));
path.close_path();
ctx.fill(FillDraw::new(&path, css::MEDIUM_SEA_GREEN));

let star = BezPath::from_svg("M 440 60 L 475 170 L 380 100 L 500 100 L 405 170 Z");
ctx.fill(FillDraw::new(&star, css::ORANGE).with_fill_rule(Fill::EvenOdd));`,
  },
  {
    title: 'Colors',
    text: `Every <a href="https://developer.mozilla.org/docs/Web/CSS/named-color" target="_blank"
      rel="noopener">CSS color</a> is a constant such as <code>css::REBECCA_PURPLE</code>.
      Paints also accept CSS color strings.`,
    code: `let colors = [
    css::REBECCA_PURPLE,
    Color::from_rgb8(255, 128, 0),
    Color::from_rgba8(255, 128, 0, 128),
    Color::new([0.2, 0.4, 1.0, 1.0]),
    Color::parse("#2ec4b6"),
    Color::hsl(330.0, 0.8, 0.6), // hue in degrees; saturation and lightness in 0..1
    Color::oklch(0.7, 0.15, 140.0),
    css::GOLD.with_alpha(0.5).lerp(css::RED, 0.3),
];
for (i, color) in colors.iter().enumerate() {
    ctx.fill(FillDraw::new(&Circle::new((50.0 + i as f64 * 60.0, 60.0), 25.0), color));
}
ctx.fill(FillDraw::new(&Rect::new(25.0, 110.0, 505.0, 140.0), "steelblue"));`,
  },
  {
    title: 'Gradients',
    text: `Stops are a list of colors spaced evenly, or of <code>[offset, color]</code> pairs.
      <code>with_extend</code> picks what happens outside the gradient:
      <code>Extend::Pad</code>, <code>Repeat</code> or <code>Reflect</code>.`,
    code: `let linear = Gradient::new_linear((0.0, 0.0), (200.0, 0.0))
    .with_stops([css::RED, css::GOLD, css::DODGER_BLUE]);
ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, 200.0, 120.0), &linear));

let radial = Gradient::new_radial((320.0, 60.0), 30.0)
    .with_stops([[0.0, css::WHITE], [1.0, css::DARK_SLATE_BLUE]])
    .with_extend(Extend::Reflect);
ctx.fill(FillDraw::new(&Rect::new(220.0, 0.0, 420.0, 120.0), &radial));

let sweep = Gradient::new_sweep((540.0, 60.0), 0.0, TAU)
    .with_stops([css::MAGENTA, css::CYAN, css::MAGENTA]);
ctx.fill(FillDraw::new(&Circle::new((540.0, 60.0), 60.0), &sweep));`,
  },
  {
    title: 'Strokes',
    text: `<code>StrokeDraw::new</code> takes a shape, a <code>Stroke</code> and a paint.`,
    code: `let stroke = Stroke::new(12.0)
    .with_caps(Cap::Round) // Cap::Butt, Square or Round
    .with_join(Join::Bevel) // Join::Miter, Bevel or Round
    .with_dashes(time * 30.0, [30.0, 20.0]);
ctx.stroke(StrokeDraw::new(&Circle::new((120.0, 120.0), 80.0), &stroke, css::DEEP_PINK));

let outline = Rect::new(240.0, 40.0, 400.0, 200.0);
ctx.stroke(StrokeDraw::new(&outline, &Stroke::new(3.0), css::DEEP_PINK));`,
  },
  {
    title: 'Transforms',
    text: `<code>with_transform</code> gives one draw an <code>Affine</code>, which moves its
      shape and its paint. <code>a * b</code> applies <code>b</code> first, then
      <code>a</code>.`,
    code: `let center = Affine::translate((width / 2.0, height / 2.0));
let square = Rect::new(-20.0, -20.0, 20.0, 20.0);
for i in 0..6 {
    let angle = time + i as f64 * TAU / 6.0;
    let placement = center * Affine::rotate(angle) * Affine::translate((100.0, 0.0));
    let color = Color::hsl(i as f64 * 60.0, 0.7, 0.6);
    ctx.fill(FillDraw::new(&square, color).with_transform(placement));
}

// Also: Affine::scale(2.0), Affine::scale(2.0, 0.5), Affine::skew(0.3, 0.0),
// Affine::rotate_about(angle, (x, y)), Affine::scale_about(s, (x, y)), a.inverse().
let ring = Affine::translate((60.0, 60.0)) * Circle::new((0.0, 0.0), 30.0); // a BezPath
ctx.fill(FillDraw::new(&ring, css::WHITE));`,
  },
  {
    title: 'Clips and layers',
    text: `<code>push_layer(layer, transform)</code> composites everything drawn until the
      matching <code>pop_layer</code> as a group. Build the layer from
      <code>Layer::default()</code> with <code>with_clip</code>, <code>with_opacity</code>,
      <code>with_blend_mode</code> and <code>with_filter</code>. <code>push_clip(shape,
      transform)</code> clips without a layer, and ends with <code>pop_clip</code>.`,
    code: `ctx.push_layer(Layer::default().with_clip(&Circle::new((120.0, 120.0), 90.0)), Affine::IDENTITY);
for i in 0..10 {
    let color = if i % 2 == 0 { css::TEAL } else { css::GOLD };
    ctx.fill(FillDraw::new(&Rect::new(i as f64 * 24.0, 0.0, i as f64 * 24.0 + 24.0, 240.0), color));
}
ctx.pop_layer();

ctx.push_layer(Layer::default().with_opacity(0.5), Affine::IDENTITY);
ctx.fill(FillDraw::new(&Circle::new((280.0, 120.0), 60.0), css::CRIMSON));
ctx.pop_layer();

// Blend with a Mix, a Compose, or BlendMode::new(Mix::Screen, Compose::SrcOver).
ctx.push_layer(Layer::default().with_blend_mode(Mix::Multiply), Affine::IDENTITY);
ctx.fill(FillDraw::new(&Circle::new((420.0, 100.0), 50.0), css::CYAN));
ctx.fill(FillDraw::new(&Circle::new((450.0, 140.0), 50.0), css::YELLOW));
ctx.pop_layer();

ctx.push_clip(&Rect::new(0.0, 0.0, 60.0, 60.0), Affine::translate((500.0, 70.0)));
ctx.fill(FillDraw::new(&Circle::new((500.0, 70.0), 60.0), css::ORCHID));
ctx.pop_clip();`,
  },
  {
    title: 'Images',
    text: `Every image has the ID shown in the Resources panel. Image 0 is a bundled photo; upload,
      drop or paste images to add more. An <code>Image</code> is a paint, with its top-left
      corner at the origin of the shape: fill a rectangle the size of the image to draw it
      whole, and place it with the draw's transform. <code>Paint::new(image)</code> with
      <code>with_transform</code> moves the image within the shape instead.`,
    code: `let image = Image::new(0);
let bounds = Rect::new(0.0, 0.0, image.width, image.height);
let scale = 200.0 / image.width;
let placement = Affine::translate((20.0, 20.0)) * Affine::scale(scale);
ctx.fill(FillDraw::new(&bounds, &image).with_transform(placement));

// A repeating paint, scaled down inside the circle.
let tiles = Paint::new(image.with_extend(Extend::Repeat)).with_transform(Affine::scale(0.2));
ctx.fill(FillDraw::new(&Circle::new((340.0, 120.0), 80.0), &tiles));`,
  },
  {
    title: 'Text',
    text: `<code>ctx.glyph_run(font, paint, transform)</code> chooses the font, the paint and a
      transform; <code>font_size</code> sets the size, and <code>fill_text</code> and
      <code>stroke_text</code> draw text with it. The origin is the start of the first line's
      baseline. <code>measure_text</code> returns the width of the widest line.`,
    code: `let label = "Hello, Vello!";
let size = 40.0;
let w = measure_text(label, size);
ctx.glyph_run(&Font::default(), css::WHITE, Affine::IDENTITY)
    .font_size(size)
    .fill_text(label, ((width - w) / 2.0, height / 2.0));
ctx.glyph_run(&Font::default(), css::WHITE, Affine::IDENTITY)
    .font_size(28.0)
    .stroke_text(&Stroke::new(1.5), "Outlined\\nand on two lines", (40.0, 60.0));`,
  },
  {
    title: 'Fonts',
    text: `Upload a TTF or OTF font in the Resources panel to give it an ID, like an image, and
      pass <code>Font::new(id)</code>, or just the ID, to <code>glyph_run</code>.
      <code>Font::default()</code> is Roboto. A font knows its <code>name</code>, and its
      <code>ascent</code>, <code>descent</code> and <code>line_height</code> at a size, and
      <code>measure_text(text, size, font)</code> measures in any font.`,
    code: `let font = Font::default(); // or Font::new(id) with the ID of an uploaded font
let size = 40.0;
let text = font.name;
let x = 40.0;
let baseline = 90.0;
let bounds = Rect::new(x, baseline - font.ascent(size),
    x + measure_text(text, size, &font), baseline + font.descent(size));
ctx.fill(FillDraw::new(&bounds, css::ORCHID.with_alpha(0.3)));
ctx.glyph_run(&font, css::WHITE, Affine::IDENTITY)
    .font_size(size)
    .fill_text(text, (x, baseline));
println!("{}: line height {}", font, font.line_height(size));`,
  },
  {
    title: 'Filters and shadows',
    text: `<code>fill_blurred_rounded_rect</code> is a fast shadow. A layer
      <code>with_filter</code> applies a filter to everything drawn inside it.`,
    code: `let card = Rect::new(40.0, 40.0, 240.0, 160.0);
// The rectangle, its corner radius, the blur's standard deviation, and the color.
let shadow = BlurredRoundedRect::new(card.inflate(0.0, 4.0), 16.0, 12.0, css::BLACK.with_alpha(0.4));
ctx.fill_blurred_rounded_rect(BlurredRoundedRectDraw::new(shadow));
ctx.fill(FillDraw::new(&card.to_rounded_rect(16.0), css::WHITE));

let shadowed = Layer::default().with_filter(Filter::drop_shadow(6.0, 8.0, 6.0, css::BLACK.with_alpha(0.5)));
ctx.push_layer(shadowed, Affine::IDENTITY);
ctx.fill(FillDraw::new(&Circle::new((360.0, 100.0), 50.0), css::CORAL));
ctx.pop_layer();

ctx.push_layer(Layer::default().with_filter(Filter::blur(2.0 + 2.0 * time.sin())), Affine::IDENTITY);
ctx.fill(FillDraw::new(&Circle::new((500.0, 100.0), 50.0), css::ROYAL_BLUE));
ctx.pop_layer();`,
  },
  {
    title: 'Math',
    text: `Numbers have Rust's methods (<code>sin</code>, <code>sqrt</code>, <code>powf</code>,
      <code>atan2</code>, <code>clamp</code>, ...), plus <code>lerp</code>,
      <code>smoothstep</code>, <code>rand(seed)</code> (the same seed always gives the same number
      in 0..1) and <code>noise(x, y)</code> (smooth noise in 0..1). <code>5 / 2</code> is integer
      division; write <code>5.0 / 2.0</code> for 2.5.`,
    code: `for i in (0..200).step_by(4) {
    let x = i as f64 / 200.0 * width;
    let y = height * noise(i as f64 * 0.05, time);
    let r = lerp(2.0, 8.0, rand(i));
    ctx.fill(FillDraw::new(&Circle::new((x, y), r), Color::hsl(x / width * 360.0, 0.7, 0.6)));
}
let t = smoothstep(0.0, 1.0, (time % 2.0) / 2.0);
let d = Point::new(0.0, 0.0).distance(mouse).clamp(0.0, 100.0);
println!("t = {:.2}, d = {:.1}, PI = {}", t, d, f64::consts::PI);`,
  },
  {
    title: 'Printing and debugging',
    text: `Printed lines appear in the console under the canvas. <code>{}</code>,
      <code>{:?}</code> and <code>{:.2}</code> work as in Rust, but arguments must be passed
      after the format string rather than inlined as <code>{x}</code>.`,
    code: `let p = Point::new(3.0, 4.0);
println!("p = {:?}, |p| = {:.3}", p, p.to_vec2().length());
let n = dbg!(6 * 7);
assert!(n == 42, "math still works");
let label = format!("frame {}", frame);
ctx.glyph_run(&Font::default(), css::WHITE, Affine::IDENTITY)
    .font_size(24.0)
    .fill_text(label, (20.0, 40.0));`,
  },
  {
    title: 'Functions',
    text: `Functions cannot see variables from outside them, including <code>ctx</code> and
      <code>time</code>, so pass what they need as parameters.`,
    code: `fn petal(ctx: &mut RenderContext, center: Point, angle: f64, color: Color) {
    let placement = Affine::translate(center.to_vec2()) * Affine::rotate(angle);
    let petal = Ellipse::new((50.0, 0.0), (50.0, 18.0), 0.0);
    ctx.fill(FillDraw::new(&petal, color).with_transform(placement));
}

let center = Point::new(width / 2.0, height / 2.0);
for i in 0..8 {
    let angle = i as f64 * TAU / 8.0 + time * 0.5;
    petal(&mut ctx, center, angle, Color::hsl(i as f64 * 45.0, 0.8, 0.6));
}`,
  },
  {
    title: 'Rust syntax',
    text: `Scripts are <a href="https://rhai.rs/book/" target="_blank" rel="noopener">Rhai</a>,
      with common Rust syntax added: <code>let mut</code>, <code>&amp;</code> and
      <code>&amp;mut</code>, type annotations, tuples, <code>as</code> casts between number
      types, numeric suffixes such as <code>1.0_f64</code>, and the <code>println!</code>,
      <code>format!</code>, <code>vec!</code>, <code>dbg!</code>, <code>assert!</code> and
      <code>panic!</code> macros, and <code>for (i, x) in v.iter().enumerate()</code>. Values are
      copied when assigned, so <code>.clone()</code> is accepted but never needed. Tuples are
      arrays, so write <code>t[0]</code> rather than
      <code>t.0</code>. There are no structs, enums, traits or <code>match</code>; use object maps
      (<code>#{ x: 1.0 }</code>) and <code>switch</code> instead, and build draws with
      <code>new</code> and <code>with_*</code> methods rather than struct literals.`,
    code: `let mut points: Vec<(f64, f64)> = vec![];
for i in 0..5_usize {
    let x = 60.0 + i as f64 * 80.0;
    points.push((x, 100.0 + 40.0 * (time + x * 0.02).sin()));
}
let style = #{ radius: 12.0, color: css::LIME };
for p in points {
    ctx.fill(FillDraw::new(&Circle::new((p[0], p[1]), style.radius), style.color));
}
let n = points.len();
let label = switch n {
    0 => "none",
    1 => "one",
    _ => "many",
};
ctx.glyph_run(&Font::default(), css::WHITE, Affine::IDENTITY)
    .font_size(20.0)
    .fill_text(label, (20.0, 30.0));`,
  },
];
