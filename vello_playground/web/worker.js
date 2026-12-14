// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

// Runs scripts and renders them off the main thread, so that a slow script never freezes the
// page. After a panic the module is in an unknown state, so the page replaces the worker.

import init, { WasmPlayground, apiReference, examples } from './pkg/vello_playground.js';

let panicMessage = null;
self.velloPlaygroundPanic = (message) => {
  panicMessage = message;
};

let playground = null;
/** Whether frames are rendered with Vello GPU, which returns them as `ImageBitmap`s. */
let useGpu = false;

function crash(error) {
  self.postMessage({ type: 'crash', message: panicMessage ?? String(error) });
  playground = null;
}

/** Runs `add`, which adds the resource with ID `id`, and reports whether it worked. */
function addResource(id, add) {
  try {
    const name = add();
    self.postMessage({ type: 'resource', id, name });
  } catch (error) {
    if (panicMessage) return crash(error);
    self.postMessage({ type: 'resource', id, error: String(error.message ?? error) });
  }
}

const handlers = {
  image({ id, width, height, rgba }) {
    addResource(id, () => playground.add_image(id, width, height, new Uint8Array(rgba)));
  },
  font({ id, bytes }) {
    addResource(id, () => playground.add_font(id, new Uint8Array(bytes)));
  },
  removeResource({ id }) {
    playground.remove_resource(id);
  },
  backend({ gpu }) {
    try {
      playground.set_renderer(gpu);
      useGpu = gpu;
      self.postMessage({ type: 'backend' });
    } catch (error) {
      if (panicMessage) return crash(error);
      self.postMessage({ type: 'backend', error: String(error.message ?? error) });
    }
  },
  frame({ seq, source, width, height, pixelRatio, time, frame, mouseX, mouseY, mouseDown }) {
    const t0 = performance.now();
    let result = playground.run(source, width, height, pixelRatio, time, frame, mouseX, mouseY, mouseDown);
    const t1 = performance.now();
    let pixels = null;
    let bitmap = null;
    if (result.ok && useGpu) {
      try {
        bitmap = playground.render_bitmap();
      } catch (error) {
        if (panicMessage) return crash(error);
        result = {
          ...result,
          ok: false,
          message: `Vello GPU could not render the scene: ${error.message ?? error}`,
          hint: 'switch to CPU in the preview bar',
        };
      }
    } else if (result.ok) {
      pixels = playground.render();
    }
    const t2 = performance.now();
    const message = { type: 'frame', seq, result, width, height, scriptMs: t1 - t0, renderMs: t2 - t1 };
    if (pixels) {
      message.pixels = pixels.buffer;
      self.postMessage(message, [pixels.buffer]);
    } else if (bitmap) {
      message.bitmap = bitmap;
      self.postMessage(message, [bitmap]);
    } else {
      self.postMessage(message);
    }
  },
};

self.onmessage = (event) => {
  if (!playground) return;
  try {
    handlers[event.data.type](event.data);
  } catch (error) {
    crash(error);
  }
};

try {
  await init();
  playground = new WasmPlayground();
  self.postMessage({ type: 'ready', examples: examples(), reference: apiReference() });
} catch (error) {
  self.postMessage({ type: 'crash', message: `could not load the playground: ${error}` });
}
