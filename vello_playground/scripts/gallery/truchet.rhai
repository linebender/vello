// Generative art: Truchet tiles. Each square holds two quarter circles in one
// of two orientations, chosen with `rand`, and the arcs join into long
// winding lines. The tiles near the pointer flip as it passes.

let tile = 40.0;
let columns = (width / tile).ceil() as i64;
let rows = (height / tile).ceil() as i64;
let background = Color::from_rgb8(14, 14, 22);
let canvas = Rect::new(0.0, 0.0, width, height);

ctx.fill(FillDraw::new(&canvas, background));

let line = Stroke::new(tile * 0.22).with_caps(Cap::Butt);
for row in 0..rows {
    for col in 0..columns {
        let x = col as f64 * tile;
        let y = row as f64 * tile;
        let center = Point::new(x + tile / 2.0, y + tile / 2.0);
        // A repeatable coin flip per tile, flipped again near the pointer.
        let mut flip = rand(row * 1000 + col) < 0.5;
        if center.distance(mouse) < 70.0 {
            flip = !flip;
        }

        // The color drifts across the canvas and over time.
        let hue = 200.0 + 120.0 * noise(x * 0.004 + time * 0.1, y * 0.004);
        let color = Color::hsl(hue, 0.75, 0.6);

        let r = tile / 2.0;
        let arcs = if flip {
            [
                Arc::new((x, y), (r, r), 0.0, PI / 2.0, 0.0),
                Arc::new((x + tile, y + tile), (r, r), PI, PI / 2.0, 0.0),
            ]
        } else {
            [
                Arc::new((x + tile, y), (r, r), PI / 2.0, PI / 2.0, 0.0),
                Arc::new((x, y + tile), (r, r), -PI / 2.0, PI / 2.0, 0.0),
            ]
        };
        for arc in arcs {
            ctx.stroke(StrokeDraw::new(&arc, &line, color));
        }
    }
}

// A vignette: a radial gradient from transparent to the background color.
let vignette = Gradient::new_radial((width / 2.0, height / 2.0), width.max(height) * 0.7)
    .with_stops([[0.5, background.with_alpha(0.0)], [1.0, background]]);
ctx.fill(FillDraw::new(&canvas, &vignette));
