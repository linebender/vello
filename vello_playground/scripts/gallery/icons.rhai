// An icon set. Each icon is drawn with strokes on a 24-unit grid, like most
// icon fonts, then scaled into its tile. Point at a tile to highlight it.

fn icon_path(name) {
    switch name {
        "home" => BezPath::from_svg("M3 10.5 L12 3 L21 10.5 M5 9 V20 H10 V14 H14 V20 H19 V9"),
        "search" => BezPath::from_svg("M10.5 4 A6.5 6.5 0 1 1 10.49 4 Z M15.5 15.5 L21 21"),
        "heart" => BezPath::from_svg("M12 20 C5 15 2.5 11.5 3.5 8 C4.5 4.5 9.5 3.5 12 7.5 C14.5 3.5 19.5 4.5 20.5 8 C21.5 11.5 19 15 12 20 Z"),
        "bell" => BezPath::from_svg("M6 17 V11 A6 6 0 0 1 18 11 V17 L20 19 H4 Z M10 21.5 H14"),
        "user" => BezPath::from_svg("M12 4 A4 4 0 1 1 11.99 4 Z M4.5 21 C5.5 16.5 8.5 14.5 12 14.5 C15.5 14.5 18.5 16.5 19.5 21"),
        "mail" => BezPath::from_svg("M3 6 H21 V18 H3 Z M3 6.5 L12 13 L21 6.5"),
        "camera" => BezPath::from_svg("M3 8 H7.5 L9 5.5 H15 L16.5 8 H21 V19 H3 Z M12 9.5 A3.5 3.5 0 1 1 11.99 9.5 Z"),
        "trash" => BezPath::from_svg("M4 6.5 H20 M9 6.5 V4 H15 V6.5 M6 6.5 L7 20 H17 L18 6.5 M10 10 V16.5 M14 10 V16.5"),
        "star" => BezPath::from_svg("M12 3 L14.6 8.6 L20.6 9.3 L16.1 13.4 L17.3 19.4 L12 16.4 L6.7 19.4 L7.9 13.4 L3.4 9.3 L9.4 8.6 Z"),
        "cloud" => BezPath::from_svg("M7 18.5 A4.5 4.5 0 0 1 6.5 9.5 A6 6 0 0 1 17.5 8.5 A5 5 0 0 1 17.5 18.5 Z"),
        "lock" => BezPath::from_svg("M5 11 H19 V21 H5 Z M8 11 V8 A4 4 0 0 1 16 8 V11 M12 15 V17"),
        _ => BezPath::from_svg("M5 12 H19 M12 5 V19"),
    }
}

let names = ["home", "search", "heart", "bell", "user", "mail", "camera", "trash", "star", "cloud", "lock", "plus"];
let columns = 6;
let rows = 2;

ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), Color::from_rgb8(246, 246, 250)));

let tile = ((width - 64.0) / columns as f64).min((height - 64.0) / rows as f64);
let origin = Point::new((width - tile * columns as f64) / 2.0, (height - tile * rows as f64) / 2.0);
let pen = Stroke::new(1.8).with_caps(Cap::Round).with_join(Join::Round);
for (i, name) in names.iter().enumerate() {
    let cell = Rect::from_origin_size(
        (origin.x + (i % columns) as f64 * tile, origin.y + (i / columns) as f64 * tile),
        (tile, tile),
    ).inflate(-8.0, -8.0);
    let hovered = cell.contains(mouse);
    let background = if hovered { Color::from_rgb8(108, 92, 255) } else { css::WHITE };
    ctx.fill(FillDraw::new(&cell.to_rounded_rect(16.0), background));

    // Scale the 24x24 grid to fit the tile with some padding.
    let s = cell.width() * 0.5 / 24.0;
    let grid = Affine::translate(cell.center().to_vec2()) * Affine::scale(s) * Affine::translate((-12.0, -12.0));
    let color = if hovered { css::WHITE } else { Color::from_rgb8(40, 42, 56) };
    ctx.stroke(StrokeDraw::new(&icon_path(name), &pen, color).with_transform(grid));

    let size = (tile * 0.09).clamp(10.0, 13.0);
    let label = if hovered { css::WHITE.with_alpha(0.8) } else { Color::from_rgb8(130, 134, 150) };
    ctx.glyph_run(&Font::default(), label, Affine::IDENTITY)
        .font_size(size)
        .fill_text(name, (cell.center().x - measure_text(name, size) / 2.0, cell.y1 - size));
}
