// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

// The guide: turns each scene into a live example, and marks the current chapter in the
// contents.

import { mountExample } from './scene.js';

for (const script of document.querySelectorAll('script[type="text/x-vello-scene"]')) {
  mountExample(script.parentElement);
}

const links = new Map([...document.querySelectorAll('.toc a')].map((a) => [a.hash.slice(1), a]));
const chapters = [...links.keys()].map((id) => document.getElementById(id));
/**
 * The chapter last chosen in the contents. The chapters at the end can't scroll to the top of the
 * window, so this one stays current while it is on screen, until the reader scrolls.
 */
let chosen = null;

function markCurrent() {
  const line = Math.min(160, window.innerHeight * 0.3);
  let current = chapters[0];
  for (const chapter of chapters) {
    if (chapter.getBoundingClientRect().top <= line) current = chapter;
  }
  const root = document.documentElement;
  if (window.scrollY + window.innerHeight >= root.scrollHeight - 2) current = chapters.at(-1);
  if (chosen) {
    const { top, bottom } = chosen.getBoundingClientRect();
    if (top < window.innerHeight && bottom > 0) current = chosen;
  }
  for (const [id, link] of links) link.classList.toggle('current', id === current.id);
}

let pending = false;
window.addEventListener('scroll', () => {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => {
    pending = false;
    markCurrent();
  });
}, { passive: true });
for (const type of ['wheel', 'touchmove', 'keydown']) {
  window.addEventListener(type, () => {
    chosen = null;
  }, { passive: true });
}
for (const [id, link] of links) {
  link.addEventListener('click', () => {
    chosen = document.getElementById(id);
    requestAnimationFrame(markCurrent);
  });
}
window.addEventListener('resize', markCurrent);
markCurrent();
