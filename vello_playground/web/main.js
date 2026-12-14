// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

// The playground page: the editor, the frame loop, uploaded resources, the docs drawer, and
// sharing.

import { setReference } from './completion.js';
import { DOCS } from './docs.js';
import { Editor } from './editor.js';
import { codeBlock, escapeHtml } from './highlight.js';
import { BUNDLED_IMAGE, decodeImage, drawFrame, Renderer, RendererCrash } from './renderer.js';
import { decodeScene, encodeScene, SCENE_VERSION } from './share.js';

const SOURCE_KEY = 'vello-playground:source';
const LIVE_KEY = 'vello-playground:live';
const LAYOUT_KEY = 'vello-playground:layout';
const BACKEND_KEY = 'vello-playground:backend';
const LIVE_DELAY_MS = 250;
/** Browsers accept URLs of about 2 MB; images are compressed, then left out, to stay below this. */
const MAX_LINK_LENGTH = 1 << 20;
/** The largest render target side that the playground accepts, in pixels. */
const MAX_SIDE = 8192;

const $ = (id) => document.getElementById(id);
const canvas = $('canvas');
const canvasArea = $('canvas-area');
const context2d = canvas.getContext('2d');

const state = {
  examples: [],
  /** The source that is rendered; with Auto-run on, it follows the editor after a short delay. */
  runSource: '',
  /** A source that crashed the worker, which is not run again until it changes. */
  crashedSource: null,
  inFlight: null,
  needsFrame: true,
  playing: true,
  clockStart: performance.now(),
  pausedAt: 0,
  frame: 0,
  pointer: { x: 0, y: 0, down: false },
  inputs: { animated: false, interactive: false },
  error: null,
  /** Frames wait for the stored resources, so that scripts using them don't fail at first. */
  resourcesLoaded: false,
  /**
   * Images (`kind: 'image'`, with `width`, `height` and `rgba`) and fonts (`kind: 'font'`, with
   * `bytes`, `family` and `cssFamily`), by ID.
   * @type {Map<number, {kind, id, name, blob, url, bundled}>}
   */
  resources: new Map(),
  nextResourceId: 1,
  fps: 0,
  lastFrameAt: 0,
  consoleKey: '',
  /** The inputs of the frame on screen, which share links reproduce. */
  shown: null,
  /** The IDs of the uploaded resources that frames of `usedResourcesSource` have used. */
  usedResources: new Set(),
  usedResourcesSource: '',
  /** A render size from a shared link, used instead of the preview's size until it is cleared. */
  fixedSize: null,
  /** `'cpu'` or `'gpu'`: whether frames are rendered with Vello CPU or Vello GPU. */
  backend: 'gpu',
};

// Editor

let liveTimer = 0;
let saveTimer = 0;
const saveSource = () => {
  clearTimeout(saveTimer);
  saveTimer = 0;
  localStorage.setItem(SOURCE_KEY, editor.value);
};
const editor = new Editor($('editor'), {
  onChange() {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(saveSource, 300);
    if (location.hash) history.replaceState(null, '', location.pathname + location.search);
    if ($('live').checked) {
      clearTimeout(liveTimer);
      liveTimer = setTimeout(() => run(), LIVE_DELAY_MS);
    }
  },
  onRun: () => run(),
});
window.addEventListener('pagehide', () => {
  if (saveTimer) saveSource();
});

function run() {
  clearTimeout(liveTimer);
  state.runSource = editor.value;
  state.crashedSource = null;
  state.needsFrame = true;
}

$('run').addEventListener('click', () => {
  run();
  editor.focus();
});

const live = $('live');
live.checked = localStorage.getItem(LIVE_KEY) !== 'off';
live.addEventListener('change', () => {
  localStorage.setItem(LIVE_KEY, live.checked ? 'on' : 'off');
  if (live.checked) run();
});

// Renderer

/** @type {Renderer} */
let renderer = null;

function startRenderer() {
  renderer = new Renderer({
    onReady(examples, reference) {
      setReference(reference);
      $('status').hidden = true;
      if (state.examples.length === 0) setExamples(examples);
      state.needsFrame = true;
    },
    onCrash(message) {
      state.inFlight = null;
      state.crashedSource = state.runSource;
      showError({ message, crash: true });
    },
    onResourceError: (id, message) => toast(`Resource ${id} could not be added: ${message}`),
    onBackendError: (message) => gpuUnavailable(message),
  });
  if (state.backend === 'gpu') setBackend('gpu', { save: false });
}

// Vello CPU or Vello GPU

const backendInputs = document.querySelectorAll('input[name="backend"]');

function showBackend(backend) {
  state.backend = backend;
  for (const input of backendInputs) input.checked = input.value === backend;
}

/**
 * Renders the next frames with Vello CPU (`'cpu'`) or Vello GPU (`'gpu'`), and remembers the
 * choice for the next visit if `save` is set.
 */
async function setBackend(backend, { save = true } = {}) {
  showBackend(backend);
  if (save) localStorage.setItem(BACKEND_KEY, backend);
  state.needsFrame = true;
  try {
    await renderer.setBackend(backend);
  } catch (error) {
    gpuUnavailable(error.message);
  }
}

function gpuUnavailable(message) {
  showBackend('cpu');
  localStorage.setItem(BACKEND_KEY, 'cpu');
  state.needsFrame = true;
  toast(`Vello GPU can't run in this browser, so the scene is drawn with Vello CPU: ${message}`);
}

for (const input of backendInputs) input.addEventListener('change', () => setBackend(input.value));
showBackend(localStorage.getItem(BACKEND_KEY) === 'cpu' ? 'cpu' : 'gpu');

// Frame loop

function time() {
  return state.playing ? (performance.now() - state.clockStart) / 1000 : state.pausedAt;
}

function canvasSize() {
  if (state.fixedSize) return state.fixedSize;
  const ratio = window.devicePixelRatio || 1;
  const rect = canvasArea.getBoundingClientRect();
  return {
    width: Math.max(1, Math.round(rect.width * ratio)),
    height: Math.max(1, Math.round(rect.height * ratio)),
    ratio,
  };
}

function tick() {
  requestAnimationFrame(tick);
  $('clock').textContent = `${time().toFixed(2)} s`;
  if (!renderer.ready || !state.resourcesLoaded || state.inFlight) return;
  if (state.runSource === state.crashedSource) return;
  const animating = state.playing && state.inputs.animated && !state.error;
  if (!state.needsFrame && !animating) return;
  state.needsFrame = false;

  const { width, height, ratio } = canvasSize();
  const inputs = {
    source: state.runSource,
    width,
    height,
    pixelRatio: ratio,
    time: time(),
    frame: state.frame,
    mouseX: state.pointer.x,
    mouseY: state.pointer.y,
    mouseDown: state.pointer.down,
  };
  const request = { inputs };
  state.inFlight = request;
  renderer.render(inputs).then(
    (frame) => {
      if (state.inFlight === request) onFrame(inputs, frame);
      else frame.bitmap?.close();
    },
    (error) => {
      if (!(error instanceof RendererCrash)) throw error;
    },
  );
}

function onFrame(inputs, frame) {
  const { result, width, height, scriptMs, renderMs } = frame;
  state.inFlight = null;
  state.inputs = { animated: result.animated, interactive: result.interactive };

  if (result.ok) {
    state.frame += 1;
    state.shown = inputs;
    if (state.usedResourcesSource !== inputs.source) {
      state.usedResourcesSource = inputs.source;
      state.usedResources.clear();
    }
    for (const id of result.resources) state.usedResources.add(id);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    layoutCanvas();
    drawFrame(context2d, frame);
    canvas.classList.remove('stale');
    clearError();

    const now = performance.now();
    if (state.lastFrameAt) {
      const fps = 1000 / (now - state.lastFrameAt);
      state.fps = state.fps ? state.fps * 0.9 + fps * 0.1 : fps;
    }
    state.lastFrameAt = state.playing && result.animated ? now : 0;
    const fps = state.lastFrameAt && state.fps ? `${state.fps.toFixed(0)} fps · ` : '';
    $('stats').textContent =
      `${fps}script ${scriptMs.toFixed(1)} ms · render ${renderMs.toFixed(1)} ms · ` +
      `${result.draw_calls} draws · ${width}×${height}`;
    showConsole(result.output, result.warnings, null);
  } else {
    state.lastFrameAt = 0;
    canvas.classList.add('stale');
    showError(result);
    showConsole(result.output, [], result);
  }
}

/**
 * Sizes the canvas in CSS pixels. A fixed size from a shared link keeps the size it had for the
 * sender, scaled down if it doesn't fit, and shows its pixels unsmoothed when they are enlarged.
 */
function layoutCanvas() {
  const ratio = window.devicePixelRatio || 1;
  const sceneRatio = state.fixedSize?.ratio ?? ratio;
  const area = canvasArea.getBoundingClientRect();
  const width = canvas.width / sceneRatio;
  const height = canvas.height / sceneRatio;
  const scale = state.fixedSize ? Math.min(1, area.width / width, area.height / height) : 1;
  canvas.style.width = `${width * scale}px`;
  canvas.style.height = `${height * scale}px`;
  canvas.classList.toggle('pixelated', width * scale * ratio > canvas.width * 1.01);
}

function setFixedSize(size) {
  state.fixedSize = size;
  const chip = $('fixed-size');
  chip.hidden = !size;
  if (size) chip.textContent = `${size.width}×${size.height} @${Number(size.ratio.toFixed(2))}x`;
  state.needsFrame = true;
}
$('fixed-size').addEventListener('click', () => setFixedSize(null));

// Errors and the console

function errorText(error) {
  const where = error.line ? `Line ${error.line}${error.column ? `, column ${error.column}` : ''}: ` : '';
  return `${where}${error.message}`;
}

function showError(error) {
  state.error = error;
  editor.setError(error.line ? { line: error.line, message: error.message } : null);
  const bar = $('error-bar');
  bar.hidden = false;
  bar.innerHTML = escapeHtml(errorText(error)) +
    (error.hint ? `<span class="hint">Hint: ${escapeHtml(error.hint)}</span>` : '');
  bar.onclick = () => error.line && editor.goTo(error.line, error.column);
  if (error.crash) {
    canvas.classList.add('stale');
    showConsole([], [], { ...error, hint: 'Edit the code or press Run to try again.' });
  }
}

function clearError() {
  if (!state.error) return;
  state.error = null;
  editor.setError(null);
  $('error-bar').hidden = true;
}

function showConsole(output, warnings, error) {
  const key = JSON.stringify([output, warnings, error && errorText(error), error?.hint]);
  if (key === state.consoleKey) return;
  state.consoleKey = key;
  const lines = $('console-lines');
  lines.replaceChildren();
  for (const text of output) {
    const line = document.createElement('div');
    line.className = 'console-line';
    line.textContent = text;
    lines.append(line);
  }
  for (const text of warnings) {
    const line = document.createElement('div');
    line.className = 'console-line warning';
    line.textContent = `warning: ${text}`;
    lines.append(line);
  }
  if (error) {
    const line = document.createElement('div');
    line.className = 'console-line error';
    if (error.line) {
      const link = document.createElement('a');
      link.textContent = `line ${error.line}`;
      link.onclick = () => editor.goTo(error.line, error.column);
      line.append('error at ', link, `: ${error.message}`);
    } else {
      line.append(`error: ${error.message}`);
    }
    if (error.hint) {
      const hint = document.createElement('div');
      hint.className = 'hint';
      hint.textContent = `hint: ${error.hint}`;
      line.append(hint);
    }
    lines.append(line);
  }
  $('console-empty').hidden = lines.childElementCount > 0;
  const badge = $('console-badge');
  const count = output.length + warnings.length + (error ? 1 : 0);
  badge.hidden = count === 0;
  badge.textContent = count > 99 ? '99+' : String(count);
  badge.classList.toggle('error', Boolean(error));
}

// Playback controls

function setPlaying(playing) {
  if (playing === state.playing) return;
  if (playing) state.clockStart = performance.now() - state.pausedAt * 1000;
  else state.pausedAt = time();
  // The frame on screen is from before the pause, so draw one at the paused time.
  if (!playing && state.inputs.animated) state.needsFrame = true;
  state.playing = playing;
  state.lastFrameAt = 0;
  const button = $('play');
  button.classList.toggle('paused', !playing);
  button.title = playing ? 'Pause (Space)' : 'Play (Space)';
  button.setAttribute('aria-label', playing ? 'Pause' : 'Play');
}

$('play').addEventListener('click', () => setPlaying(!state.playing));
$('restart').addEventListener('click', () => {
  state.clockStart = performance.now();
  state.pausedAt = 0;
  state.frame = 0;
  state.needsFrame = true;
});
document.addEventListener('keydown', (e) => {
  const typing = e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement ||
    e.target instanceof HTMLSelectElement;
  if (e.key === ' ' && !typing && !(e.target instanceof HTMLButtonElement) && !embedDialog.open) {
    e.preventDefault();
    setPlaying(!state.playing);
  } else if (e.key === 'Escape' && !$('docs').hidden) {
    toggleDocs(false);
  }
});

$('download').addEventListener('click', () => {
  canvas.toBlob((blob) => {
    if (!blob) return;
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = 'vello-playground.png';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }, 'image/png');
});

function updatePointer(event) {
  const rect = canvas.getBoundingClientRect();
  // Scripts see the pointer in scene units, which differ from CSS pixels when a fixed size from
  // a shared link is scaled to fit or uses another pixel ratio.
  const shown = state.shown;
  const units = shown && rect.width > 0 ? shown.width / shown.pixelRatio / rect.width : 1;
  state.pointer.x = (event.clientX - rect.left) * units;
  state.pointer.y = (event.clientY - rect.top) * units;
  state.pointer.down = (event.buttons & 1) === 1;
  if (state.inputs.interactive) state.needsFrame = true;
}
canvas.addEventListener('pointermove', updatePointer);
canvas.addEventListener('pointerdown', (e) => {
  canvas.setPointerCapture(e.pointerId);
  updatePointer(e);
});
canvas.addEventListener('pointerup', updatePointer);

new ResizeObserver(() => {
  if (state.fixedSize) layoutCanvas();
  else state.needsFrame = true;
}).observe(canvasArea);
matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`).addEventListener('change', () => {
  state.needsFrame = true;
});

// Examples

function setExamples(examples) {
  state.examples = examples;
  const select = $('examples');
  const groups = { false: document.createElement('optgroup'), true: document.createElement('optgroup') };
  groups.false.label = 'API tour';
  groups.true.label = 'Gallery';
  for (const [i, example] of examples.entries()) {
    const option = new Option(example.name, String(i));
    option.title = example.description;
    groups[example.gallery].append(option);
  }
  select.append(groups.false, groups.true);
  const linked = linkedExample();
  if (!editor.value) {
    editor.value = (linked ?? examples[0]).source;
    run();
  } else if (linked) {
    openExample(linked);
  }
}

/** The example that a link ending in `#example=` and its ID opens, if any. */
function linkedExample() {
  const id = new URLSearchParams(location.hash.slice(1)).get('example');
  return id ? state.examples.find((example) => example.id === id) : undefined;
}

function openExample(example) {
  if (example.source === editor.value) return;
  replaceSource(example.source);
  toast(`Loaded “${example.name}”. Press Ctrl+Z to get your code back.`);
}

/** Replaces the editor's text as one undoable edit, and runs it. */
function replaceSource(source) {
  editor.input.focus();
  editor.input.select();
  editor.insert(source);
  editor.goTo(1);
  run();
  restartClock();
}

function restartClock() {
  state.clockStart = performance.now();
  state.pausedAt = 0;
  state.frame = 0;
}

$('examples').addEventListener('change', (e) => {
  const example = state.examples[Number(e.target.value)];
  e.target.selectedIndex = 0;
  if (example) openExample(example);
});

const NEW_SCENE = `// A new scene. Draw with \`ctx\`; \`width\`, \`height\`, \`time\` and \`mouse\` are defined.
// The API button lists everything you can draw, with examples.

ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, width, height), css::PEACH_PUFF));

let center = Point::new(width / 2.0, height / 2.0);
let rect = Rect::from_center_size(center, (width / 3.0, height / 3.0));
ctx.fill(FillDraw::new(&rect, css::ROYAL_BLUE));
`;

$('new').addEventListener('click', () => {
  if (editor.value === NEW_SCENE) return;
  replaceSource(NEW_SCENE);
  editor.goTo(NEW_SCENE.split('\n').length);
  toast('Started a new scene. Press Ctrl+Z to get your code back.');
});

// Sharing

/** Re-encodes an image as lossy WebP at the same size, or returns null if the browser can't. */
async function compressImage(image, quality) {
  const surface = new OffscreenCanvas(image.width, image.height);
  surface.getContext('2d').putImageData(new ImageData(image.rgba, image.width, image.height), 0, 0);
  const blob = await surface.convertToBlob({ type: 'image/webp', quality });
  return blob.type === 'image/webp' ? blob : null;
}

/** Lists `resources` (`{ kind, id }`) by kind, as in "images 1, 2 and font 3". */
function listResources(resources, capital = false) {
  const text = ['image', 'font']
    .flatMap((kind) => {
      const ids = resources.filter((r) => r.kind === kind).map((r) => r.id).sort((a, b) => a - b);
      return ids.length ? [`${kind}${ids.length > 1 ? 's' : ''} ${ids.join(', ')}`] : [];
    })
    .join(' and ');
  return capital ? text[0].toUpperCase() + text.slice(1) : text;
}

/** Builds a link that reproduces the frame on screen, as {@link sceneLink} does. */
async function shareLink() {
  const scene = { v: SCENE_VERSION, code: editor.value };
  const shown = state.shown;
  if (shown) {
    Object.assign(scene, {
      width: shown.width,
      height: shown.height,
      pixelRatio: shown.pixelRatio,
      time: shown.time,
      frame: shown.frame,
      mouse: [shown.mouseX, shown.mouseY, shown.mouseDown],
      paused: !state.playing,
      renderer: state.backend,
    });
  }
  return sceneLink(`${location.origin}${location.pathname}#scene=`, scene);
}

/**
 * Builds a link that is `base` followed by `scene` and the uploaded resources that the code in
 * the editor uses. Images that would make the link too long are compressed, and then resources
 * are left out, which `notes` explains.
 */
async function sceneLink(base, scene) {
  // Until the code in the editor has drawn a frame, the resources it uses are unknown.
  const ids = state.usedResourcesSource === editor.value ? state.usedResources : state.resources.keys();
  let files = [...ids]
    .sort((a, b) => a - b)
    .map((id) => state.resources.get(id))
    .filter((resource) => resource && !resource.bundled)
    .map((resource) => ({ kind: resource.kind, id: resource.id, name: resource.name, blob: resource.blob, resource }));

  let encoded = await encodeScene(scene, files);
  const fits = () => base.length + encoded.length <= MAX_LINK_LENGTH;
  const notes = [];
  if (!fits()) {
    for (const quality of [0.9, 0.75, 0.5]) {
      files = await Promise.all(files.map(async (file) => {
        if (file.kind !== 'image') return file;
        const smaller = await compressImage(file.resource, quality);
        return smaller && smaller.size < file.blob.size ? { ...file, blob: smaller } : file;
      }));
      encoded = await encodeScene(scene, files);
      if (fits()) break;
    }
    const dropped = [];
    while (!fits() && files.length > 0) {
      const largest = files.reduce((a, b) => (b.blob.size > a.blob.size ? b : a));
      files = files.filter((file) => file !== largest);
      dropped.push(largest);
      encoded = await encodeScene(scene, files);
    }
    const compressed = files.filter((file) => file.blob !== file.resource.blob);
    if (compressed.length) {
      notes.push(`${listResources(compressed, true)} ${compressed.length > 1 ? 'were' : 'was'} compressed to fit, so pixels may differ slightly.`);
    }
    if (dropped.length) {
      notes.push(`${listResources(dropped, true)} ${dropped.length > 1 ? 'are' : 'is'} too large to include.`);
    }
  }
  return { url: base + encoded, files, notes };
}

$('share').addEventListener('click', async () => {
  const { url, files, notes } = await shareLink();
  history.replaceState(null, '', url);
  const size = url.length < 1024 ? `${url.length} characters` : `${Math.round(url.length / 1024)} KB`;
  const details = files.length ? `${size}, with ${listResources(files)}` : size;
  const note = notes.length ? ` ${notes.join(' ')}` : '';
  try {
    await navigator.clipboard.writeText(url);
    toast(`Link copied to the clipboard (${details}).${note}`);
  } catch {
    toast(`Copy the link from the address bar (${details}).${note}`);
  }
});

// Embedding

const EMBED_DELAY_MS = 300;
const embedDialog = $('embed-dialog');
let embedTimer = 0;

/**
 * Builds the address of `embed.html` for the code in the editor: a bundled example by its ID, and
 * other code as a scene with the resources it uses, at the paused moment if time is paused.
 */
async function embedLink({ code, width }) {
  const page = new URL(`embed.html${code ? '?code' : `?width=${width}`}`, location.href).href;
  const example = state.examples.find((e) => e.source === editor.value);
  if (example) {
    return { url: `${page}#example=${encodeURIComponent(example.id)}`, example, files: [], notes: [] };
  }
  const scene = { v: SCENE_VERSION, code: editor.value };
  if (!state.playing && state.shown) {
    const { time, mouseX, mouseY, mouseDown } = state.shown;
    Object.assign(scene, { time, paused: true, mouse: [mouseX, mouseY, mouseDown] });
  }
  return sceneLink(`${page}#scene=`, scene);
}

/**
 * The HTML of an iframe that shows `url` at `width` CSS pixels or less. Without the code, the
 * frame keeps its aspect ratio as it narrows, and the scene scales with it.
 */
function embedHtml(url, { code, width, height }) {
  const size = code ? `height: ${height}px` : `aspect-ratio: ${width} / ${height}`;
  const style = `display: block; width: 100%; max-width: ${width}px; ${size}; border: 0; border-radius: 8px`;
  return `<iframe src="${escapeHtml(url)}" title="Vello Playground scene" loading="lazy" style="${style}"></iframe>`;
}

function embedOptions() {
  const read = (input) => Math.round(Math.min(Number(input.max), Math.max(Number(input.min), Number(input.value) || 0)));
  return { code: $('embed-code').checked, width: read($('embed-width')), height: read($('embed-height')) };
}

async function updateEmbed() {
  clearTimeout(embedTimer);
  const options = embedOptions();
  const { url, example, files, notes } = await embedLink(options);
  if (!embedDialog.open) return;
  $('embed-snippet').value = embedHtml(url, options);
  const size = url.length < 1024 ? `${url.length} characters` : `${Math.round(url.length / 1024)} KB`;
  const what = example ? `Shows the bundled example “${example.name}”` : `A ${size} link`;
  const resources = files.length ? `, with ${listResources(files)}` : '';
  $('embed-note').textContent = [`${what}${resources}.`, ...notes].join(' ');
  showEmbedPreview(url, options);
}

/** Shows the embed at its size, scaled down to fit the dialog. */
function showEmbedPreview(url, { width, height }) {
  const preview = $('embed-preview');
  let frame = preview.querySelector('iframe');
  if (!frame) {
    frame = document.createElement('iframe');
    frame.title = 'Preview of the embedded scene';
    preview.append(document.createElement('div'));
    preview.firstChild.append(frame);
  }
  const maxHeight = Math.max(160, window.innerHeight * 0.45);
  const scale = Math.min(1, preview.clientWidth / width, maxHeight / height);
  Object.assign(preview.firstChild.style, { width: `${width * scale}px`, height: `${height * scale}px` });
  Object.assign(frame.style, { width: `${width}px`, height: `${height}px`, transform: `scale(${scale})` });
  if (frame.src !== url) frame.src = url;
}

$('embed').addEventListener('click', () => {
  const area = canvasArea.getBoundingClientRect();
  const round = (value) => Math.round(value / 10) * 10;
  if (!$('embed-width').value) $('embed-width').value = String(Math.min(1200, Math.max(320, round(area.width))));
  if (!$('embed-height').value) $('embed-height').value = String(Math.min(900, Math.max(200, round(area.height))));
  embedDialog.showModal();
  updateEmbed();
});
for (const id of ['embed-code', 'embed-width', 'embed-height']) {
  $(id).addEventListener('input', () => {
    clearTimeout(embedTimer);
    embedTimer = setTimeout(updateEmbed, EMBED_DELAY_MS);
  });
}
embedDialog.addEventListener('click', (e) => {
  const rect = embedDialog.getBoundingClientRect();
  const outside = e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom;
  // Keyboard clicks have no position.
  if (outside && e.detail > 0) embedDialog.close();
});
embedDialog.addEventListener('close', () => {
  clearTimeout(embedTimer);
  $('embed-preview').replaceChildren();
  $('embed-snippet').value = '';
  $('embed-note').textContent = '';
});
$('embed-copy').addEventListener('click', async () => {
  const button = $('embed-copy');
  try {
    await navigator.clipboard.writeText($('embed-snippet').value);
    button.textContent = 'Copied';
  } catch {
    $('embed-snippet').select();
    button.textContent = 'Press Ctrl+C to copy';
  }
  setTimeout(() => {
    button.textContent = 'Copy HTML';
  }, 2000);
});

/** Reads the scene from the link that opened the page, if there is one. */
async function sharedScene() {
  const encoded = new URLSearchParams(location.hash.slice(1)).get('scene');
  if (!encoded) return null;
  try {
    return await decodeScene(encoded);
  } catch {
    toast('The shared link is damaged, so it could not be opened.');
    return null;
  }
}

/** Renders the next frames with the size, time, frame number and mouse of a shared scene. */
function applySharedInputs(scene) {
  const number = (value, fallback) => (Number.isFinite(value) ? value : fallback);
  const side = (value) => Number.isInteger(value) && value >= 1 && value <= MAX_SIDE;
  const ratio = Math.min(8, Math.max(0.1, number(scene.pixelRatio, 1)));
  const sized = side(scene.width) && side(scene.height);
  setFixedSize(sized ? { width: scene.width, height: scene.height, ratio } : null);
  const t = Math.max(0, number(scene.time, 0));
  setPlaying(scene.paused !== true);
  state.clockStart = performance.now() - t * 1000;
  state.pausedAt = t;
  state.frame = Math.min(2 ** 32 - 1, Math.max(0, Math.floor(number(scene.frame, 0))));
  if (Array.isArray(scene.mouse)) {
    const [x, y, down] = scene.mouse;
    state.pointer = { x: number(x, 0), y: number(y, 0), down: down === true };
  }
  if (scene.renderer === 'cpu' || scene.renderer === 'gpu') {
    if (renderer) setBackend(scene.renderer, { save: false });
    else showBackend(scene.renderer);
  }
}

async function sameBytes(a, b) {
  if (!a || a.size !== b.size) return false;
  const [x, y] = await Promise.all([a.arrayBuffer(), b.arrayBuffer()]).then((buffers) =>
    buffers.map((buffer) => new Uint8Array(buffer)));
  return x.every((byte, i) => byte === y[i]);
}

/**
 * Adds the resources of a shared scene with the IDs that its code uses. Stored resources with
 * those IDs move to new IDs, so that nothing is lost.
 */
async function addSharedResources(shared) {
  const moved = [];
  const failed = [];
  for (const { id } of shared) state.nextResourceId = Math.max(state.nextResourceId, id + 1);
  for (const record of shared) {
    const existing = state.resources.get(record.id);
    if (existing?.kind === record.kind && (await sameBytes(existing.blob, record.blob))) continue;
    let resource;
    try {
      resource = await readResource(record);
    } catch {
      failed.push(record);
      continue;
    }
    if (existing) {
      const newId = state.nextResourceId++;
      state.resources.delete(record.id);
      if (existing.face) document.fonts.delete(existing.face);
      try {
        await addResource({ ...existing, id: newId });
        resourceDb.put(storedRecord({ ...existing, id: newId }));
        moved.push([record.id, newId]);
      } catch {
        resourceDb.delete(record.id);
      }
    }
    try {
      await addResource(resource);
      resourceDb.put(storedRecord(resource));
    } catch {
      URL.revokeObjectURL(resource.url);
      failed.push(record);
    }
  }
  return { moved, failed };
}

/** Opens a share or example link pasted into a page that is already open. */
window.addEventListener('hashchange', async () => {
  const example = linkedExample();
  if (example) {
    openExample(example);
    return;
  }
  const scene = await sharedScene();
  if (!scene) return;
  const link = location.href;
  state.resourcesLoaded = false;
  replaceSource(scene.code);
  history.replaceState(null, '', link);
  applySharedInputs(scene);
  try {
    toast(describeSharedScene(scene, await addSharedResources([...scene.images, ...scene.fonts])));
  } finally {
    state.resourcesLoaded = true;
  }
});

function describeSharedScene(scene, { moved, failed }) {
  const details = [];
  if (state.fixedSize) details.push(`at ${state.fixedSize.width}×${state.fixedSize.height}`);
  if (!state.playing) details.push(`paused at ${state.pausedAt.toFixed(2)} s`);
  if (scene.renderer === 'gpu') details.push('drawn with Vello GPU');
  const added = [...scene.images, ...scene.fonts].filter((resource) => !failed.includes(resource));
  if (added.length) details.push(`with ${listResources(added)}`);
  let message = `Opened a shared scene${details.length ? ` ${details.join(', ')}` : ''}.`;
  for (const [from, to] of moved) message += ` Your ${state.resources.get(to).kind} ${from} moved to ID ${to}.`;
  if (failed.length) message += ` ${listResources(failed, true)} could not be read.`;
  return message;
}

// Resources

/**
 * Stores the uploaded resources, so that they are still there when the page is opened again. The
 * object store is named after images, which were the only resources at first.
 */
const resourceDb = {
  db: null,
  async open() {
    if (!('indexedDB' in window)) return;
    this.db = await new Promise((resolve) => {
      const request = indexedDB.open('vello-playground', 1);
      request.onupgradeneeded = () => request.result.createObjectStore('images', { keyPath: 'id' });
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => resolve(null);
    });
  },
  async request(mode, use) {
    if (!this.db) return undefined;
    return new Promise((resolve) => {
      const request = use(this.db.transaction('images', mode).objectStore('images'));
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => resolve(undefined);
    });
  },
  all() {
    return this.request('readonly', (store) => store.getAll());
  },
  put(record) {
    return this.request('readwrite', (store) => store.put(record));
  },
  delete(id) {
    return this.request('readwrite', (store) => store.delete(id));
  },
};

const storedRecord = ({ kind, id, name, blob }) => ({ kind, id, name, blob });

const FONT_FILE = /\.(ttf|otf|ttc|otc|woff2?)$/i;
const isFontFile = (file) => file.type.startsWith('font/') || FONT_FILE.test(file.name ?? '');
const isImageFile = (file) => file.type.startsWith('image/');

/**
 * Reads a stored, uploaded or shared resource (`{ kind, id, name, blob }`, where `kind` is missing
 * from images stored before fonts could be uploaded) so that it can be added.
 */
async function readResource({ kind = 'image', id, name, blob }) {
  const resource = { kind, id, name, blob, bundled: false };
  if (kind === 'font') {
    resource.bytes = new Uint8Array(await blob.arrayBuffer());
  } else {
    Object.assign(resource, await decodeImage(blob));
  }
  resource.url = URL.createObjectURL(blob);
  return resource;
}

let fontFaces = 0;

/** Adds or replaces a resource. Fonts are checked by the renderer, which rejects bad files. */
async function addResource(resource) {
  if (resource.kind === 'font') {
    resource.family = await renderer.setFont({ id: resource.id, bytes: resource.bytes });
    // A unique family per font lets the Resources panel preview it with CSS.
    resource.cssFamily = `vello-playground-font-${++fontFaces}`;
    resource.face = new FontFace(resource.cssFamily, `url(${resource.url})`);
    document.fonts.add(resource.face);
    resource.face.load().catch(() => {});
  } else {
    renderer.setImage(resource);
  }
  state.resources.set(resource.id, resource);
  state.nextResourceId = Math.max(state.nextResourceId, resource.id + 1);
  renderResources();
  state.needsFrame = true;
}

async function uploadResources(files) {
  const added = [];
  for (const file of files) {
    const kind = isFontFile(file) ? 'font' : isImageFile(file) ? 'image' : null;
    if (!kind) {
      toast(`${file.name} is not an image or a font, so it was not added.`);
      continue;
    }
    const id = state.nextResourceId++;
    const name = file.name || `pasted-image-${id}.png`;
    try {
      const resource = await readResource({ kind, id, name, blob: file });
      await addResource(resource);
      resourceDb.put(storedRecord(resource));
      added.push(resource);
    } catch (error) {
      toast(`${file.name || 'The image'} could not be read: ${error.message ?? error}`);
    }
  }
  if (added.length) {
    selectTab('resources');
    toast(describeUpload(added));
  }
}

function describeUpload(added) {
  const scaled = added.filter((r) => r.scaled).map((r) => ` Image ${r.id} was scaled to ${r.width}×${r.height}.`);
  const first = added[0];
  const use = first.kind === 'font' ? `Font::new(${first.id})` : `Image::new(${first.id})`;
  const font = added.length === 1 && first.kind === 'font' ? ` (${first.family})` : '';
  return `Added ${listResources(added)}${font}. Use ${added.length > 1 ? 'them by ID, as in' : 'it with'} ${use}.${scaled.join('')}`;
}

function removeResource(id) {
  const resource = state.resources.get(id);
  if (!resource || resource.bundled) return;
  state.resources.delete(id);
  URL.revokeObjectURL(resource.url);
  if (resource.face) document.fonts.delete(resource.face);
  resourceDb.delete(id);
  renderer.removeResource(id);
  renderResources();
  state.needsFrame = true;
}

function resourceSnippet(resource) {
  return resource.kind === 'font'
    ? `ctx.glyph_run(&Font::new(${resource.id}), css::WHITE, Affine::IDENTITY).fill_text("Text", (20.0, 40.0));`
    : `ctx.fill(FillDraw::new(&Rect::new(0.0, 0.0, ${resource.width}.0, ${resource.height}.0), Image::new(${resource.id})));`;
}

function formatBytes(size) {
  return size < 1024 * 1024 ? `${Math.max(1, Math.round(size / 1024))} KB` : `${(size / 1024 / 1024).toFixed(1)} MB`;
}

function renderResources() {
  const list = $('resource-list');
  list.replaceChildren();
  for (const resource of [...state.resources.values()].sort((a, b) => a.id - b.id)) {
    const font = resource.kind === 'font';
    const card = document.createElement('div');
    card.className = 'resource-card';
    let thumb;
    if (font) {
      thumb = document.createElement('div');
      thumb.className = 'font-thumb';
      thumb.textContent = 'Aa';
      thumb.style.fontFamily = `"${resource.cssFamily}", var(--mono)`;
      thumb.title = 'The quick brown fox jumps over the lazy dog';
    } else {
      thumb = document.createElement('img');
      thumb.src = resource.url;
      thumb.alt = resource.name;
    }
    const constructor = font ? 'Font' : 'Image';
    const title = document.createElement('div');
    title.className = 'resource-title';
    title.innerHTML = `<span class="resource-id" title="${constructor} ID">ID ${resource.id}</span>
      <span class="resource-name"></span>
      <span class="resource-size"></span>`;
    const name = title.querySelector('.resource-name');
    name.textContent = font ? resource.family : resource.bundled ? `${resource.name} (bundled)` : resource.name;
    name.title = resource.name;
    title.querySelector('.resource-size').textContent = font
      ? `font · ${formatBytes(resource.blob.size)}`
      : `${resource.width}×${resource.height}`;
    const actions = document.createElement('div');
    actions.className = 'resource-actions';
    const button = (label, onClick, help) => {
      const b = document.createElement('button');
      b.textContent = label;
      b.title = help;
      b.onclick = onClick;
      actions.append(b);
    };
    const handle = `${constructor}::new(${resource.id})`;
    button('Insert', () => editor.insert(resourceSnippet(resource)), 'Insert this snippet at the cursor');
    button('Copy ID', () => copy(handle), `Copy ${handle}`);
    if (!resource.bundled) button('Remove', () => removeResource(resource.id), `Remove this ${resource.kind}`);
    card.append(thumb, title, codeBlock(resourceSnippet(resource)), actions);
    list.append(card);
  }
  const badge = $('resources-badge');
  badge.hidden = state.resources.size === 0;
  badge.textContent = String(state.resources.size);
}

async function loadResources() {
  try {
    const response = await fetch(BUNDLED_IMAGE.url);
    const blob = await response.blob();
    const image = { kind: 'image', ...BUNDLED_IMAGE, ...(await decodeImage(blob)), blob, url: URL.createObjectURL(blob), bundled: true };
    await addResource(image);
  } catch (error) {
    console.warn('the bundled image could not be loaded', error);
  }
  await resourceDb.open();
  for (const record of (await resourceDb.all()) ?? []) {
    try {
      await addResource(await readResource(record));
    } catch {
      resourceDb.delete(record.id);
    }
  }
}

$('upload').addEventListener('change', (e) => {
  uploadResources([...e.target.files]);
  e.target.value = '';
});

let dragDepth = 0;
const hasFiles = (e) => [...(e.dataTransfer?.types ?? [])].includes('Files');
window.addEventListener('dragenter', (e) => {
  if (!hasFiles(e)) return;
  dragDepth += 1;
  $('drop-hint').hidden = false;
});
window.addEventListener('dragleave', (e) => {
  if (!hasFiles(e)) return;
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) $('drop-hint').hidden = true;
});
window.addEventListener('dragover', (e) => {
  if (hasFiles(e)) e.preventDefault();
});
window.addEventListener('drop', (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = 0;
  $('drop-hint').hidden = true;
  uploadResources([...e.dataTransfer.files]);
});
window.addEventListener('paste', (e) => {
  const files = [...(e.clipboardData?.files ?? [])].filter((f) => isImageFile(f) || isFontFile(f));
  if (files.length === 0) return;
  e.preventDefault();
  uploadResources(files);
});

// Tabs

function selectTab(name) {
  for (const tab of ['console', 'resources']) {
    $(`tab-${tab}`).setAttribute('aria-selected', String(tab === name));
    $(tab).hidden = tab !== name;
  }
}
$('tab-console').addEventListener('click', () => selectTab('console'));
$('tab-resources').addEventListener('click', () => selectTab('resources'));

// Docs

function buildDocs() {
  const content = $('docs-content');
  for (const section of DOCS) {
    const element = document.createElement('section');
    element.className = 'docs-section';
    element.dataset.search = `${section.title} ${section.text} ${section.code}`.toLowerCase();
    const heading = document.createElement('h2');
    heading.textContent = section.title;
    const text = document.createElement('p');
    text.innerHTML = section.text;
    const actions = document.createElement('div');
    actions.className = 'docs-actions';
    const button = (label, onClick, help) => {
      const b = document.createElement('button');
      b.textContent = label;
      b.title = help;
      b.onclick = onClick;
      actions.append(b);
    };
    button('Try it', () => {
      replaceSource(section.code);
      toast('Press Ctrl+Z to get your code back.');
    }, 'Replace the code with this example');
    button('Insert', () => editor.insert(section.code), 'Insert at the cursor');
    button('Copy', () => copy(section.code), 'Copy to the clipboard');
    element.append(heading, text, codeBlock(section.code), actions);
    content.append(element);
  }
  $('docs-search').addEventListener('input', (e) => {
    const query = e.target.value.trim().toLowerCase();
    for (const element of content.children) {
      element.hidden = query !== '' && !element.dataset.search.includes(query);
    }
  });
}

function toggleDocs(open) {
  const docs = $('docs');
  docs.hidden = !open;
  $('docs-toggle').setAttribute('aria-expanded', String(open));
  if (open) $('docs-search').focus();
}
$('docs-toggle').addEventListener('click', () => toggleDocs($('docs').hidden));
$('docs-close').addEventListener('click', () => toggleDocs(false));

// Layout

function setupSplitter(splitter, property, measure, min, max) {
  const root = document.documentElement;
  const saved = JSON.parse(localStorage.getItem(LAYOUT_KEY) ?? '{}');
  if (saved[property]) root.style.setProperty(property, saved[property]);
  const save = () => {
    const layout = JSON.parse(localStorage.getItem(LAYOUT_KEY) ?? '{}');
    layout[property] = root.style.getPropertyValue(property);
    localStorage.setItem(LAYOUT_KEY, JSON.stringify(layout));
  };
  const set = (fraction) => {
    root.style.setProperty(property, `${(Math.min(max, Math.max(min, fraction)) * 100).toFixed(2)}%`);
  };
  splitter.addEventListener('pointerdown', (e) => {
    splitter.setPointerCapture(e.pointerId);
    splitter.classList.add('dragging');
    const move = (event) => set(measure(event));
    const up = () => {
      splitter.classList.remove('dragging');
      splitter.removeEventListener('pointermove', move);
      splitter.removeEventListener('pointerup', up);
      save();
    };
    splitter.addEventListener('pointermove', move);
    splitter.addEventListener('pointerup', up);
  });
  splitter.addEventListener('keydown', (e) => {
    const step = { ArrowLeft: -0.02, ArrowUp: -0.02, ArrowRight: 0.02, ArrowDown: 0.02 }[e.key];
    if (!step) return;
    e.preventDefault();
    const current = parseFloat(getComputedStyle(root).getPropertyValue(property)) / 100;
    set(current + (property === '--panel-height' ? -step : step));
    save();
  });
}

setupSplitter($('splitter-x'), '--editor-width', (e) => {
  const rect = $('workspace').getBoundingClientRect();
  return (e.clientX - rect.left) / rect.width;
}, 0.2, 0.8);
setupSplitter($('splitter-y'), '--panel-height', (e) => {
  const rect = $('preview-pane').getBoundingClientRect();
  return (rect.bottom - e.clientY) / rect.height;
}, 0.1, 0.7);

// Misc

let toastTimer = 0;
function toast(message) {
  const element = $('toast');
  element.textContent = message;
  element.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    element.hidden = true;
  }, 4000);
}

async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
    toast(`Copied ${text.length > 40 ? 'to the clipboard' : text}`);
  } catch {
    toast('The clipboard is not available.');
  }
}

// Start

buildDocs();
renderResources();
const shared = await sharedScene();
const initial = shared?.code ?? localStorage.getItem(SOURCE_KEY) ?? '';
if (initial) {
  editor.value = initial;
  run();
}
if (shared) applySharedInputs(shared);
startRenderer();
requestAnimationFrame(tick);
loadResources()
  .then(async () => {
    if (shared) toast(describeSharedScene(shared, await addSharedResources([...shared.images, ...shared.fonts])));
  })
  .finally(() => {
    state.resourcesLoaded = true;
  });

// Exposed for automated tests of the page.
window.velloPlayground = {
  editor,
  state,
  get renderer() {
    return renderer;
  },
  run,
  replaceSource,
  uploadResources,
  selectTab,
};
