// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Using masks with Vello CPU.

use vello_cpu::color::palette::css::{BLUE, RED, WHITE};
use vello_cpu::kurbo::{Affine, Rect};
use vello_cpu::{FillDraw, Layer, Mask, Pixmap, RenderContext, Resources};

const SIZE: u16 = 200;

fn main() {
    // Vello CPU supports applying luminance and alpha masks to your drawings.

    // First, we need to create our actual mask. There are multiple ways how
    // you can get to it, in our case we are going to draw our own custom mask.
    let mask = {
        // In this case, we are drawing the mask ourselves. Note that the
        // dimensions of the final mask need to match the dimensions of our
        // original render context!
        let mut mask_ctx = RenderContext::new(SIZE, SIZE);
        let mut mask_resources = Resources::new();
        let mut pixmap = Pixmap::new(SIZE, SIZE);

        mask_ctx.fill(FillDraw::new(Rect::new(30.0, 30.0, 170.0, 170.0), RED));
        mask_ctx.flush();
        mask_ctx.render(&mut pixmap, &mut mask_resources);

        Mask::new_luminance(&pixmap)
    };

    // Create the main render context.
    let mut ctx = RenderContext::new(SIZE, SIZE);

    // Similarly to clip paths (see the clipping example), there are two
    // different ways of applying them:
    // The first method is by passing the mask to individual drawing operations,
    // in which case the mask will be applied to each shape directly before being
    // drawn. The second method is by creating a new isolated layer where the mask
    // will be applied once the whole layer has been drawn and is composited
    // into the backdrop. Which method you should use once again
    // depends on the imaging model you are reflecting.

    // Method 1: Non-isolated masking by passing the mask to each drawing operation.
    {
        ctx.fill(FillDraw::new(
            Rect::new(0.0, 0.0, SIZE as f64, SIZE as f64),
            WHITE,
        ));

        // We first apply the mask to the blue rectangle and then composite it.
        ctx.fill(FillDraw::new(Rect::new(20.0, 20.0, 130.0, 130.0), BLUE).with_mask(&mask));
        // Now, we yet again first apply the mask to the red rectangle only and
        // then composite the result.
        ctx.fill(FillDraw::new(Rect::new(70.0, 70.0, 180.0, 180.0), RED).with_mask(&mask));

        ctx.flush();
        save_pixmap(&ctx, "example_masking1");
    }

    ctx.reset();
    // Method 2: Isolated masking via a layer with a mask.
    {
        ctx.fill(FillDraw::new(
            Rect::new(0.0, 0.0, SIZE as f64, SIZE as f64),
            WHITE,
        ));

        // Using this method, we first push a new isolated layer. Apart from that,
        // nothing happens so far.
        let layer = Layer::default().with_mask(&mask);
        ctx.push_layer(layer, Affine::IDENTITY);
        // Here, the blue rectangle will be drawn first. Then, the red one is drawn
        // and subsequently composited on top of the blue one,
        // without any special handling.
        ctx.fill(FillDraw::new(Rect::new(20.0, 20.0, 130.0, 130.0), BLUE));
        ctx.fill(FillDraw::new(Rect::new(70.0, 70.0, 180.0, 180.0), RED));
        // Now, the whole layer is taken, the mask is applied to all of it
        // and then composited into the background.
        ctx.pop_layer();

        ctx.flush();
        save_pixmap(&ctx, "example_masking2");
    }

    // As can be seen, the visual result of the two methods can be different!
}

fn save_pixmap(ctx: &RenderContext, filename: &str) {
    let mut resources = Resources::new();
    let mut pixmap = Pixmap::new(ctx.width(), ctx.height());
    ctx.render(&mut pixmap, &mut resources);
    let png = pixmap.into_png().unwrap();
    std::fs::write(format!("{filename}.png"), png).unwrap();
}
