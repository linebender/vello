// Images. Every image in the Resources panel has an ID; `Image::new(id)` turns
// it into a paint, placed with its top-left corner at the origin of the
// shape's coordinates. Upload your own images and use their IDs here.

ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), Color::from_rgb8(28, 28, 32)));

let image = Image::new(0);
let half = width / 2.0;

// 1. The whole image, scaled to fit the left half of the canvas: fill a
// rectangle the size of the image, and move and scale it with the transform.
let fit = ((half - 40.0) / image.width).min((height - 40.0) / image.height);
let origin = ((half - image.width * fit) / 2.0, (height - image.height * fit) / 2.0);
let bounds = Rect::new(0.0, 0.0, image.width, image.height);
ctx.fill(FillDraw::new(&bounds, &image).with_transform(Affine::translate(origin) * Affine::scale(fit)));

// 2. The image as a repeating paint inside a rotating circle. The paint's
// transform scales the image relative to the shape.
let center = Point::new(half + half / 2.0, height / 2.0);
let r = (half / 2.0 - 30.0).min(height / 2.0 - 30.0);
let tiles = Paint::new(image.with_extend(Extend::Reflect)).with_transform(Affine::scale(0.25));
let spin = Affine::rotate_about(time * 0.2, center);
ctx.fill(FillDraw::new(&Circle::new(center, r), &tiles).with_transform(spin));
ctx.stroke(StrokeDraw::new(&Circle::new(center, r), &Stroke::new(4.0), css::WHITE));
