// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

// A scene for other pages to embed in an iframe. `embed.html#scene=` takes a scene encoded as in
// share links, with its resources, and `embed.html#example=` the ID of a bundled example. The
// scene fills the frame, with playback controls on hover. Options go in the query string:
// `?code` shows an editable example instead, and `?width=` draws the scene at that width in
// logical pixels and scales it to the frame, so that a frame narrower than planned shows the
// whole scene.

import { escapeHtml } from './highlight.js';
import { addResources, examples, LiveScene, mountExample } from './scene.js';
import { decodeScene } from './share.js';

const root = document.getElementById('embed');
/** The largest `?width=`, in logical pixels, matching the playground's largest render target. */
const MAX_WIDTH = 8192;

/** Reads the scene that the link names, as `{ scene, files, link }`, where `link` opens it in the playground. */
async function linkedScene() {
  const hash = new URLSearchParams(location.hash.slice(1));
  const id = hash.get('example');
  if (id) {
    const example = (await examples()).find((e) => e.id === id);
    if (!example) throw new Error(`There is no example named “${id}”.`);
    return { scene: { code: example.source }, files: [], link: `./#example=${encodeURIComponent(id)}` };
  }
  const encoded = hash.get('scene');
  if (!encoded) throw new Error('The link names no scene: it needs #scene= or #example= at the end.');
  let scene;
  try {
    scene = await decodeScene(encoded);
  } catch {
    throw new Error('The link to this scene is damaged, so it could not be opened.');
  }
  return { scene, files: [...scene.images, ...scene.fonts], link: `./#scene=${encoded}` };
}

/**
 * The `LiveScene` options that reproduce the frame a share link was made from: its time and
 * pointer, and its width, which the scene is drawn at and scaled to the frame.
 */
function sharedOptions(scene) {
  const number = (value) => (Number.isFinite(value) ? value : null);
  const options = { time: Math.max(0, number(scene.time) ?? 0), playing: scene.paused !== true };
  const ratio = number(scene.pixelRatio);
  if (Number.isInteger(scene.width) && scene.width > 0 && ratio > 0) options.logicalWidth = scene.width / ratio;
  const x = number(scene.mouse?.[0]);
  const y = number(scene.mouse?.[1]);
  if (x !== null && y !== null) options.restingPointer = { x, y };
  return options;
}

function showMessage(text) {
  root.innerHTML = `<p class="embed-message">${escapeHtml(text)}</p>`;
}

function errorText(error) {
  const where = error.line ? `Line ${error.line}${error.column ? `, column ${error.column}` : ''}: ` : '';
  return `${where}${error.message}`;
}

function mountView({ scene, link }, options) {
  root.innerHTML = `
    <canvas aria-label="Vello scene"></canvas>
    <p class="embed-error" hidden></p>
    <div class="embed-bar">
      <button class="icon embed-play" title="Pause" aria-label="Pause">
        <svg class="icon-pause" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 3h3v10H4zM9 3h3v10H9z" /></svg>
        <svg class="icon-play" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2.5v11l9-5.5z" /></svg>
      </button>
      <button class="icon embed-restart" title="Restart time" aria-label="Restart time">
        <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 8a4.5 4.5 0 1 0 1.4-3.3M3.5 2.5v2.7h2.7" /></svg>
      </button>
      <span class="spacer"></span>
      <a class="button embed-open" target="_blank" rel="noopener">Open in Vello Playground</a>
    </div>`;
  root.classList.add('embed-view');
  const error = root.querySelector('.embed-error');
  const play = root.querySelector('.embed-play');
  root.querySelector('.embed-open').href = link;
  const live = new LiveScene(root.querySelector('canvas'), {
    ...options,
    source: scene.code,
    onResult(result) {
      error.hidden = result.ok;
      if (!result.ok) error.textContent = errorText(result);
    },
  });
  const showPlaying = () => {
    play.classList.toggle('paused', !live.playing);
    const label = live.playing ? 'Pause' : 'Play';
    play.title = label;
    play.setAttribute('aria-label', label);
  };
  play.addEventListener('click', () => {
    live.playing = !live.playing;
    showPlaying();
  });
  root.querySelector('.embed-restart').addEventListener('click', () => live.restart());
  showPlaying();
}

// Pointing the frame at another scene changes only the fragment, which doesn't reload the page.
window.addEventListener('hashchange', () => location.reload());

try {
  const linked = await linkedScene();
  addResources(linked.files).then((failed) => {
    if (failed.length) console.warn('resources that could not be read:', failed.map((file) => file.id));
  });
  const options = sharedOptions(linked.scene);
  const query = new URLSearchParams(location.search);
  const width = Number(query.get('width'));
  if (width > 0 && width <= MAX_WIDTH) options.logicalWidth = width;
  if (query.has('code')) {
    root.classList.add('embed-example');
    mountExample(root, { source: linked.scene.code, files: linked.files, sceneOptions: options });
    root.querySelector('.live-open').textContent = 'Open in Vello Playground';
  } else {
    mountView(linked, options);
  }
} catch (error) {
  showMessage(error.message);
}
