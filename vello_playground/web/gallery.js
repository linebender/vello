// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

// The gallery: a card for every bundled example, which plays while the pointer is over it and
// opens the example in the playground.

import { examples, LiveScene } from './scene.js';

/** Thumbnails show this moment, so that scenes which build up over time have finished. */
const THUMBNAIL_TIME = 2.5;
/** Scenes are drawn at this width in logical pixels, like a playground preview, and scaled down. */
const SCENE_WIDTH = 720;

function card(example) {
  const link = document.createElement('a');
  link.className = 'card';
  link.href = `./#example=${encodeURIComponent(example.id)}`;
  const canvas = document.createElement('canvas');
  const text = document.createElement('span');
  text.className = 'card-text';
  const name = document.createElement('strong');
  name.textContent = example.name;
  const description = document.createElement('span');
  description.textContent = example.description;
  text.append(name, description);
  link.append(canvas, text);

  const scene = new LiveScene(canvas, {
    source: example.source,
    time: THUMBNAIL_TIME,
    playing: false,
    restingPointer: { x: -1000, y: -1000 },
    logicalWidth: SCENE_WIDTH,
  });
  link.addEventListener('pointerenter', () => {
    scene.playing = true;
  });
  link.addEventListener('pointerleave', () => {
    scene.playing = false;
    scene.pointer = null;
    scene.needsFrame = true;
  });
  return link;
}

const all = await examples();
document.getElementById('gallery').append(...all.filter((e) => e.gallery).map(card));
document.getElementById('tour').append(...all.filter((e) => !e.gallery).map(card));
