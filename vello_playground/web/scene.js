// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

// Live scenes for pages other than the playground: canvases that render a script while they are
// on screen, all through one shared renderer, and editable examples built on them.

import { setReference } from './completion.js';
import { Editor } from './editor.js';
import { escapeHtml } from './highlight.js';
import { BUNDLED_IMAGE, decodeImage, drawFrame, Renderer, RendererCrash } from './renderer.js';
import { encodeScene, SCENE_VERSION } from './share.js';

const LIVE_DELAY_MS = 250;

/** @type {Renderer} */
let renderer = null;
/** Frames wait while resources load, so that scripts using them don't fail at first. */
let resourcesLoading = 0;
let resolveExamples;
const examplesLoaded = new Promise((resolve) => {
  resolveExamples = resolve;
});
const scenes = new Set();

function start() {
  if (renderer) return;
  renderer = new Renderer({
    onReady(examples, reference) {
      setReference(reference);
      resolveExamples(examples);
      for (const scene of scenes) scene.needsFrame = true;
    },
  });
  loading(
    fetch(BUNDLED_IMAGE.url)
      .then((response) => response.blob())
      .then(decodeImage)
      .then((image) => renderer.setImage({ id: BUNDLED_IMAGE.id, ...image })),
  ).catch(() => {});
  requestAnimationFrame(tick);
}

function loading(promise) {
  resourcesLoading += 1;
  return promise.finally(() => {
    resourcesLoading -= 1;
    for (const scene of scenes) scene.needsFrame = true;
  });
}

function tick() {
  requestAnimationFrame(tick);
  if (!renderer.ready || resourcesLoading > 0) return;
  for (const scene of scenes) scene.update();
}

/**
 * Adds the resources of a shared scene (`{ kind, id, name, blob }`, as `decodeScene` returns them)
 * for every scene on the page.
 *
 * @returns {Promise<Array>} the resources that could not be read.
 */
export async function addResources(resources) {
  start();
  const results = await Promise.allSettled(resources.map((resource) => loading((async () => {
    if (resource.kind === 'font') {
      await renderer.setFont({ id: resource.id, bytes: new Uint8Array(await resource.blob.arrayBuffer()) });
    } else {
      renderer.setImage({ id: resource.id, ...(await decodeImage(resource.blob)) });
    }
  })())));
  return resources.filter((_, i) => results[i].status === 'rejected');
}

/** The bundled examples, as returned by `examples()` in the wasm module. */
export function examples() {
  start();
  return examplesLoaded;
}

const visibility = new IntersectionObserver((entries) => {
  for (const entry of entries) {
    const scene = entry.target.liveScene;
    scene.visible = entry.isIntersecting;
    if (scene.visible) scene.needsFrame = true;
  }
}, { rootMargin: '100px' });

const resizes = new ResizeObserver((entries) => {
  for (const entry of entries) entry.target.liveScene.needsFrame = true;
});

/** A canvas that renders a script while it is on screen, at the canvas's CSS size. */
export class LiveScene {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {object} options - `source`; `time`, the time in seconds to start at; `playing`,
   *   whether time advances; `restingPointer`, the pointer position in scene pixels that scripts
   *   see until the pointer moves over the canvas, which defaults to its center;
   *   `logicalWidth`, a width in logical pixels to draw the scene at and scale to the canvas,
   *   instead of drawing it at the canvas's CSS size; and `onResult(result)`, called with the
   *   result of every frame, or `{ ok: false, crash: true, message, output: [], warnings: [] }`
   *   if the renderer crashed.
   */
  constructor(canvas, {
    source,
    time = 0,
    playing = true,
    restingPointer = null,
    logicalWidth = null,
    onResult = () => {},
  }) {
    start();
    this.canvas = canvas;
    this.context2d = canvas.getContext('2d');
    this.sourceText = source;
    this.crashedSource = null;
    this.onResult = onResult;
    this.needsFrame = true;
    this.visible = false;
    this.inFlight = false;
    this.animated = false;
    this.interactive = false;
    this.error = null;
    this.frame = 0;
    this.playingNow = playing;
    this.clockStart = performance.now() - time * 1000;
    this.pausedAt = time;
    /** The pointer in CSS pixels, or null to use `restingPointer`. */
    this.pointer = null;
    this.restingPointer = restingPointer;
    this.logicalWidth = logicalWidth;
    this.down = false;

    canvas.liveScene = this;
    visibility.observe(canvas);
    resizes.observe(canvas);
    canvas.addEventListener('pointermove', (e) => this.updatePointer(e));
    canvas.addEventListener('pointerdown', (e) => {
      canvas.setPointerCapture(e.pointerId);
      this.updatePointer(e);
    });
    canvas.addEventListener('pointerup', (e) => this.updatePointer(e));
    scenes.add(this);
  }

  get source() {
    return this.sourceText;
  }

  set source(source) {
    this.sourceText = source;
    this.crashedSource = null;
    this.needsFrame = true;
  }

  get playing() {
    return this.playingNow;
  }

  set playing(playing) {
    if (playing === this.playingNow) return;
    if (playing) this.clockStart = performance.now() - this.pausedAt * 1000;
    else this.pausedAt = this.time();
    this.playingNow = playing;
    this.needsFrame = true;
  }

  time() {
    return this.playingNow ? (performance.now() - this.clockStart) / 1000 : this.pausedAt;
  }

  restart() {
    this.clockStart = performance.now();
    this.pausedAt = 0;
    this.frame = 0;
    this.needsFrame = true;
  }

  updatePointer(event) {
    const rect = this.canvas.getBoundingClientRect();
    this.pointer = { x: event.clientX - rect.left, y: event.clientY - rect.top };
    this.down = (event.buttons & 1) === 1;
    if (this.interactive) this.needsFrame = true;
  }

  update() {
    if (!this.visible || this.inFlight || this.sourceText === this.crashedSource) return;
    const animating = this.playingNow && this.animated && !this.error;
    if (!this.needsFrame && !animating) return;
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 1 || rect.height < 1) return;
    this.needsFrame = false;

    const ratio = window.devicePixelRatio || 1;
    const scale = this.logicalWidth ? this.logicalWidth / rect.width : 1;
    const css = this.pointer ?? (this.restingPointer ? null : { x: rect.width / 2, y: rect.height / 2 });
    const pointer = css ? { x: css.x * scale, y: css.y * scale } : this.restingPointer;
    const source = this.sourceText;
    this.inFlight = true;
    renderer.render({
      source,
      width: Math.max(1, Math.round(rect.width * ratio)),
      height: Math.max(1, Math.round(rect.height * ratio)),
      pixelRatio: ratio / scale,
      time: this.time(),
      frame: this.frame,
      mouseX: pointer.x,
      mouseY: pointer.y,
      mouseDown: this.down,
    }).then(
      (frame) => {
        this.inFlight = false;
        this.show(frame);
      },
      (error) => {
        this.inFlight = false;
        if (!(error instanceof RendererCrash)) throw error;
        this.crashedSource = source;
        this.error = { ok: false, crash: true, message: error.message, output: [], warnings: [] };
        this.canvas.classList.add('stale');
        this.onResult(this.error);
      },
    );
  }

  show(frame) {
    const { result, width, height } = frame;
    this.animated = result.animated;
    this.interactive = result.interactive;
    if (result.ok) {
      this.frame += 1;
      this.error = null;
      if (this.canvas.width !== width || this.canvas.height !== height) {
        this.canvas.width = width;
        this.canvas.height = height;
      }
      drawFrame(this.context2d, frame);
      this.canvas.classList.remove('stale');
    } else {
      this.error = result;
      this.canvas.classList.add('stale');
    }
    this.onResult(result);
  }
}

/** Returns a playground link that opens `source` with the resource `files` (see `encodeScene`). */
export async function playgroundLink(source, files = []) {
  return `./#scene=${await encodeScene({ v: SCENE_VERSION, code: source }, files)}`;
}

function errorText(error) {
  const where = error.line ? `Line ${error.line}${error.column ? `, column ${error.column}` : ''}: ` : '';
  return `${where}${error.message}`;
}

/**
 * Turns `figure` into an editable example: an editor, a live preview at least `data-height` CSS
 * pixels tall, the console output, and buttons to reset the code and open it in the playground.
 * The script is `source`, or else the text of a `<script type="text/x-vello-scene">` in `figure`;
 * `files` are the resources that the playground link includes, and `sceneOptions` go to the
 * `LiveScene`.
 */
export function mountExample(figure, { source = null, files = [], sceneOptions = {} } = {}) {
  const original = source ?? figure.querySelector('script[type="text/x-vello-scene"]').textContent
    .replace(/^\n/, '')
    .trimEnd();
  figure.classList.add('live');
  figure.innerHTML = `
    <div class="live-code"></div>
    <div class="live-view"><canvas></canvas></div>
    <div class="live-console" hidden></div>
    <figcaption class="live-bar">
      <span class="live-hint">Edit the code to change the scene.</span>
      <span class="spacer"></span>
      <button class="live-reset" hidden>Reset</button>
      <a class="button live-open" target="_blank" rel="noopener">Open in playground</a>
    </figcaption>`;
  const view = figure.querySelector('.live-view');
  view.style.minHeight = `${Number(figure.dataset.height) || 240}px`;
  const consoleLines = figure.querySelector('.live-console');
  const reset = figure.querySelector('.live-reset');
  const open = figure.querySelector('.live-open');

  let liveTimer = 0;
  let linkTimer = 0;
  const editor = new Editor(figure.querySelector('.live-code'), {
    onChange: () => {
      fit();
      clearTimeout(liveTimer);
      liveTimer = setTimeout(run, LIVE_DELAY_MS);
    },
    onRun: () => run(),
  });
  editor.input.setAttribute('aria-label', 'Example source code');
  const fit = () => figure.style.setProperty('--lines', String(editor.value.split('\n').length));
  const updateLink = async () => {
    open.href = await playgroundLink(editor.value, files);
  };
  const run = () => {
    clearTimeout(liveTimer);
    scene.source = editor.value;
    reset.hidden = editor.value === original;
    clearTimeout(linkTimer);
    linkTimer = setTimeout(updateLink, LIVE_DELAY_MS);
  };

  const scene = new LiveScene(figure.querySelector('canvas'), {
    ...sceneOptions,
    source: original,
    onResult(result) {
      editor.setError(result.ok || !result.line ? null : { line: result.line, message: result.message });
      showConsole(result);
    },
  });

  let consoleKey = '';
  const showConsole = (result) => {
    const error = result.ok ? null : result;
    const output = result.output ?? [];
    const warnings = result.warnings ?? [];
    const key = JSON.stringify([output, warnings, error && errorText(error), error?.hint]);
    if (key === consoleKey) return;
    consoleKey = key;
    let html = '';
    for (const text of output) html += `<div class="console-line">${escapeHtml(text)}</div>`;
    for (const text of warnings) {
      html += `<div class="console-line warning">warning: ${escapeHtml(text)}</div>`;
    }
    if (error) {
      const hint = error.hint ? `<div class="hint">hint: ${escapeHtml(error.hint)}</div>` : '';
      html += `<div class="console-line error">${escapeHtml(errorText(error))}${hint}</div>`;
    }
    consoleLines.innerHTML = html;
    consoleLines.hidden = html === '';
  };

  reset.addEventListener('click', () => {
    editor.input.focus();
    editor.input.select();
    editor.insert(original);
    editor.goTo(1);
    run();
    scene.restart();
  });

  editor.value = original;
  fit();
  updateLink();
  return { editor, scene };
}
