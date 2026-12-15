// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

// Completions, signature help and hover docs for the editor, from the API reference that the wasm
// module exports (`apiReference` in `src/web.rs`).
//
// Nothing here parses scripts properly. The type of the receiver in `x.` is guessed from the
// text: from `let x: Type`, from `let x = Rect::new(...)` and other calls whose reference entry
// has a return type, and from parameters such as `fn f(ctx: &mut RenderContext)`. When the guess
// fails, the methods of every type are offered.

import { codeContext, escapeHtml, highlight } from './highlight.js';

const KEYWORDS = [
  'break', 'continue', 'else', 'false', 'fn', 'for', 'if', 'in', 'let', 'loop', 'mut', 'return',
  'switch', 'true', 'while',
];
const KIND_LABELS = {
  type: 'T', variable: 'v', constant: 'c', function: 'f', macro: '!', method: 'm', field: 'p',
  local: 'l', keyword: 'k',
};
const MAX_ITEMS = 100;
const MAX_BLOCKS = 6;
const HOVER_DELAY_MS = 350;
/** How far back to look for the `(` of the call around the cursor. */
const MAX_CALL_SCAN = 4000;
const FLOAT_AT_END =
  /(?:^|[^\w.])\d[\d_]*(?:\.\d[\d_]*(?:[eE][+-]?\d+)?(?:_?f(?:32|64))?|_?f(?:32|64))$/;
const INT_AT_END = /(?:^|[^\w.])\d[\d_]*(?:_?[iu](?:8|16|32|64|128|size))?$/;
/** Text before a name that is being declared, where completions would only get in the way. */
const DECLARING =
  /\b(?:let|mut|fn|for)\s+$|\bfor\s*\(\s*(?:[A-Za-z_]\w*\s*,\s*)?$|(?:^|[(,=\s])\|[\w\s,]*$/;

/**
 * The reference, indexed: `members` maps a receiver type to its methods and fields, `paths` maps
 * a module or type path to its constants, functions and submodules, and `globals` holds the rest.
 * Each map goes from a name to a group of items with that name, which are overloads.
 */
let reference = null;

/**
 * Sets the API reference for all editors. Every worker sends the same reference, so later calls do
 * nothing.
 */
export function setReference(items) {
  if (reference || !items) return;
  const members = new Map();
  const paths = new Map();
  const globals = new Map();
  const add = (map, key, item) => {
    if (!map.has(key)) map.set(key, new Map());
    addTo(map.get(key), item);
  };
  for (const item of items) {
    if (item.kind === 'method' || item.kind === 'field') add(members, item.owner, item);
    else if (item.owner) add(paths, item.owner, item);
    else addTo(globals, item);
  }
  reference = { members, paths, globals };
}

function addTo(groups, item) {
  if (!groups.has(item.name)) {
    groups.set(item.name, { name: item.name, kind: item.kind, items: [] });
  }
  groups.get(item.name).items.push(item);
}

/** `std::f64::consts` is `f64::consts`. */
function modulePath(path) {
  const short = path.replace(/^std::/, '');
  return short !== path && reference.paths.has(short) ? short : path;
}

/** Maps a type in a signature or annotation to the receiver type its methods are under. */
function receiverType(type) {
  if (!type) return null;
  type = type.replace(/^&\s*(?:mut\s+)?/, '').trim();
  if (/^[[(]|^Vec\s*</.test(type)) return 'Array';
  if (type === 'str' || type === 'String') return 'String';
  if (/^[iu](?:8|16|32|64|128|size)$/.test(type)) return 'i64';
  if (type === 'f32') return 'f64';
  if (type === 'any' || type.includes('|')) return null;
  return type;
}

function returnType(group) {
  return receiverType(group?.items.find((item) => item.returns)?.returns);
}

/** The methods and fields of `type`, or of every type if it is unknown, by name. */
function members(type) {
  const maps = type
    ? [reference.members.get(type), reference.members.get('any')]
    : reference.members.values();
  const merged = new Map();
  for (const map of maps) {
    for (const [name, group] of map ?? []) {
      const existing = merged.get(name);
      merged.set(
        name,
        existing ? { ...existing, items: [...existing.items, ...group.items] } : group,
      );
    }
  }
  return merged;
}

/** Returns the index of the bracket that `text[close]` closes, or -1. */
function matchingOpen(text, close) {
  let depth = 0;
  for (let i = close; i >= 0; i--) {
    const c = text[i];
    if (c === '"') {
      i = text.lastIndexOf('"', i - 1);
      if (i < 0) return -1;
    } else if (c === ')' || c === ']' || c === '}') {
      depth++;
    } else if (c === '(' || c === '[' || c === '{') {
      if (--depth === 0) return i;
    }
  }
  return -1;
}

/** Returns the index of the `;` that ends the statement starting at `start`, or `text.length`. */
function statementEnd(text, start) {
  let depth = 0;
  for (let i = start; i < text.length; i++) {
    const c = text[i];
    if (c === '"') {
      i = text.indexOf('"', i + 1);
      if (i < 0) break;
    } else if (c === '(' || c === '[' || c === '{') {
      depth++;
    } else if (c === ')' || c === ']' || c === '}') {
      if (--depth < 0) return i;
    } else if (c === ';' && depth === 0) {
      return i;
    }
  }
  return text.length;
}

/** Whether `text` ends with a number literal, so that a `.` after it is a decimal point. */
function endsWithNumber(text) {
  return /(?:^|[^\w.])\d[\d_]*(?:\.\d[\d_]*)?$/.test(text);
}

/** Guesses the type of the expression that ends at the end of `text`, or returns null. */
function typeOf(text, depth = 0) {
  text = text.trimEnd();
  if (!text || depth > 12) return null;
  let match;
  if ((match = text.match(/\bas\s+([A-Za-z_]\w*)$/))) return receiverType(match[1]);
  if (text.endsWith('"')) return 'String';
  if (FLOAT_AT_END.test(text)) return 'f64';
  if (INT_AT_END.test(text)) return 'i64';
  if (/\b(?:true|false)$/.test(text)) return 'bool';
  const last = text.at(-1);
  if (last === ')' || last === ']') {
    const open = matchingOpen(text, text.length - 1);
    if (open < 0) return null;
    const before = text.slice(0, open);
    if (last === ']') return /[\w)\]]\s*$/.test(before) ? null : 'Array';
    if (/[A-Za-z_]\w*!?\s*$/.test(before)) {
      const callee = resolve(before, depth + 1);
      return callee?.local ? null : returnType(callee);
    }
    const inner = text.slice(open + 1, -1);
    return /^[^,]*$/.test(inner.replace(/\([^()]*\)|\[[^[\]]*\]/g, ''))
      ? typeOf(inner, depth + 1)
      : 'Array';
  }
  if (/[A-Za-z_]\w*$/.test(text)) {
    const group = resolve(text, depth + 1);
    if (group?.local) return group.type;
    if (group?.kind === 'variable' || group?.kind === 'constant' || group?.kind === 'field') {
      return returnType(group);
    }
  }
  return null;
}

/**
 * Finds what the name at the end of `text` refers to: a group of reference items, or
 * `{ local: true, type }` for a variable that the script declares.
 */
function resolve(text, depth = 0) {
  const match = text.match(/([A-Za-z_]\w*)!?\s*$/);
  if (!match || depth > 12) return null;
  const name = match[1];
  const before = text.slice(0, match.index);
  const path = before.match(/((?:[A-Za-z_]\w*\s*::\s*)+)$/);
  if (path) {
    return (
      reference.paths.get(modulePath(path[1].replace(/\s/g, '').slice(0, -2)))?.get(name) ?? null
    );
  }
  if (/[^.]\.\s*$|^\.\s*$/.test(before)) {
    const receiver = typeOf(before.replace(/\.\s*$/, ''), depth + 1);
    return members(receiver).get(name) ?? members(null).get(name) ?? null;
  }
  const local = localType(name, before, depth);
  if (local !== undefined) return { name, kind: 'local', local: true, type: local, items: [] };
  return reference.globals.get(name) ?? null;
}

/**
 * Guesses the type of a variable from its last declaration in `before`. Returns `undefined` if
 * the script doesn't declare it, and `null` if the type is unknown.
 */
function localType(name, before, depth) {
  const declaration = new RegExp(
    [
      String.raw`\blet\s+(?:mut\s+)?${name}\b\s*(?::(?<annotation>[^=;]+))?(?<init>=)?`,
      String.raw`\bfn\s+[A-Za-z_]\w*\s*\([^)]*?\b${name}\s*:\s*(?<param>[^,)]+)`,
      String.raw`\bfor\s+\(?\s*(?:[A-Za-z_]\w*\s*,\s*)?${name}\b`,
      String.raw`\|[\w\s,]*\b${name}\b[\w\s,]*\|`,
    ].join('|'),
    'g',
  );
  let found = null;
  for (const match of before.matchAll(declaration)) found = match;
  if (!found) return undefined;
  const { annotation, init, param } = found.groups;
  if (annotation || param) return receiverType(annotation ?? param);
  if (!init) return null;
  const end = statementEnd(before, found.index + found[0].length);
  // A declaration that is still being typed has no type yet.
  if (end === before.length) return null;
  return typeOf(before.slice(0, end), depth + 1);
}

/** The variables and functions that the script declares, as completion groups. */
function locals(source) {
  const names = new Set();
  const patterns = [
    /\blet\s+(?:mut\s+)?([A-Za-z_]\w*)/g,
    /\bfn\s+([A-Za-z_]\w*)/g,
    /\bfor\s+\(?\s*([A-Za-z_]\w*)(?:\s*,\s*([A-Za-z_]\w*))?/g,
  ];
  for (const pattern of patterns) {
    for (const match of source.matchAll(pattern)) {
      names.add(match[1]);
      if (match[2]) names.add(match[2]);
    }
  }
  for (const match of source.matchAll(/\bfn\s+[A-Za-z_]\w*\s*\(([^)]*)\)/g)) {
    for (const param of match[1].matchAll(/([A-Za-z_]\w*)\s*:/g)) names.add(param[1]);
  }
  return [...names].map((name) => ({
    name,
    kind: 'local',
    callable: new RegExp(String.raw`\bfn\s+${name}\b`).test(source),
    items: [],
  }));
}

/**
 * Returns what to complete at `caret`: `{ start, word, groups, unknownReceiver }`, where `word`
 * is the part of a name before the cursor, starting at `start`. Returns null where nothing should
 * be completed. `explicit` is true when the user asked for completions.
 */
function completionsAt(source, caret, explicit) {
  const before = source.slice(0, caret);
  if (codeContext(before)) return null;
  const word = before.match(/[A-Za-z_]\w*$/)?.[0] ?? '';
  const start = caret - word.length;
  const head = before.slice(0, start);
  if (/\d$/.test(head)) return null;
  const path = head.match(/((?:[A-Za-z_]\w*\s*::\s*)+)$/);
  if (path) {
    const groups = reference.paths.get(modulePath(path[1].replace(/\s/g, '').slice(0, -2)));
    return groups ? { start, word, groups: [...groups.values()] } : null;
  }
  if (/\.\s*$/.test(head)) {
    const receiver = head.replace(/\.\s*$/, '');
    if (receiver.endsWith('.') || endsWithNumber(receiver)) return null;
    const type = typeOf(receiver);
    return { start, word, groups: [...members(type).values()], unknownReceiver: !type };
  }
  if (!word && !explicit) return null;
  if (DECLARING.test(head)) return null;
  const keywords = KEYWORDS.map((name) => ({ name, kind: 'keyword', items: [] }));
  const declared = locals(source).filter((group) => group.name !== word);
  const globals = [...reference.globals.values()].filter(
    (group) => !declared.some((d) => d.name === group.name),
  );
  return { start, word, groups: [...declared, ...globals, ...keywords] };
}

function filterGroups(groups, word) {
  const lower = word.toLowerCase();
  const scored = [];
  for (const group of groups) {
    const name = group.name.toLowerCase();
    let score;
    if (group.name.startsWith(word)) score = 0;
    else if (name.startsWith(lower)) score = 1;
    else if (word && `_${name}`.includes(`_${lower}`)) score = 2;
    else continue;
    scored.push({ score, group });
  }
  scored.sort((a, b) => a.score - b.score || a.group.name.localeCompare(b.group.name));
  return scored.slice(0, MAX_ITEMS).map(({ group }) => group);
}

/** Whether accepting the group should add `()` after its name. */
function isCallable(group) {
  if (group.kind === 'local') return group.callable;
  return group.kind === 'function' || group.kind === 'method' || group.kind === 'macro';
}

/** The text of a CSS color constant, such as `css::REBECCA_PURPLE`, as a CSS color. */
function swatchColor(group) {
  const item = group.items[0];
  if (group.kind !== 'constant' || item.returns !== 'Color' || !/(?:^|::)css$/.test(item.owner)) {
    return null;
  }
  return group.name.replaceAll('_', '').toLowerCase();
}

function docHtml(doc) {
  return escapeHtml(doc).replace(/`([^`]+)`/g, '<code>$1</code>');
}

/** Renders a group's signatures, each overload under the doc of the item it belongs to. */
function groupHtml(group, { param = -1 } = {}) {
  const blocks = [];
  for (const item of group.items) {
    if (item.doc || blocks.length === 0) blocks.push({ items: [], doc: item.doc });
    blocks.at(-1).items.push(item);
  }
  const shown = blocks.slice(0, MAX_BLOCKS);
  let html = shown
    .map(({ items, doc }) => {
      const signatures = items
        .map(
          (item) => `<code class="assist-signature">${signatureHtml(item.signature, param)}</code>`,
        )
        .join('');
      return `<div class="assist-block">${signatures}${doc ? `<p>${docHtml(doc)}</p>` : ''}</div>`;
    })
    .join('');
  if (blocks.length > shown.length) {
    html += `<p class="assist-more">and ${blocks.length - shown.length} more</p>`;
  }
  return html;
}

/** Highlights a signature, with the parameter at index `param` marked. */
function signatureHtml(signature, param) {
  const open = signature.indexOf('(');
  const close = signature.lastIndexOf(')');
  if (param < 0 || open < 0) return highlight(signature);
  const params = [];
  let depth = 0;
  let start = open + 1;
  for (let i = start; i < close; i++) {
    const c = signature[i];
    if ('([<'.includes(c)) depth++;
    else if (')]>'.includes(c)) depth--;
    else if (c === ',' && depth === 0) {
      params.push(signature.slice(start, i).trim());
      start = i + 1;
    }
  }
  if (close > start) params.push(signature.slice(start, close).trim());
  const variadic = params.at(-1) === 'args...';
  const current = variadic && param >= params.length - 1 ? params.length - 1 : param;
  const list = params
    .map((p, i) =>
      i === current ? `<span class="assist-param">${highlight(p)}</span>` : highlight(p),
    )
    .join(', ');
  return `${highlight(signature.slice(0, open + 1))}${list}${highlight(signature.slice(close))}`;
}

/**
 * Finds the call whose parentheses contain the end of `text`, and returns `{ open, arg }`: the
 * offset of its `(` and the index of the argument at the end. Returns null outside any call.
 */
function enclosingCall(text) {
  let depth = 0;
  let arg = 0;
  for (let i = text.length - 1; i >= Math.max(0, text.length - MAX_CALL_SCAN); i--) {
    const c = text[i];
    if (c === '"') {
      i = text.lastIndexOf('"', i - 1);
      if (i < 0) return null;
    } else if (c === ')' || c === ']' || c === '}') {
      depth++;
    } else if (c === '(' || c === '[' || c === '{') {
      if (depth === 0) return c === '(' ? { open: i, arg } : null;
      depth--;
    } else if (c === ',' && depth === 0) {
      arg++;
    } else if (c === ';' && depth === 0) {
      return null;
    }
  }
  return null;
}

/** Character and line metrics of a textarea with a monospace font. */
function metrics(input) {
  const style = getComputedStyle(input);
  metrics.canvas ??= document.createElement('canvas');
  const context = metrics.canvas.getContext('2d');
  context.font = `${style.fontSize} ${style.fontFamily}`;
  return {
    charWidth: context.measureText('0'.repeat(64)).width / 64,
    lineHeight: parseFloat(style.lineHeight),
    left: input.clientLeft + parseFloat(style.paddingLeft),
    top: input.clientTop + parseFloat(style.paddingTop),
  };
}

let nextId = 0;

/** Completions, signature help and hover docs for an `Editor`. */
export class Assist {
  constructor(editor) {
    this.editor = editor;
    this.input = editor.input;
    this.id = `assist-${nextId++}`;
    /** The open completion list: `{ context, groups, selected, explicit }`, or null. */
    this.list = null;
    this.accepting = false;
    this.hoverTimer = 0;
    /** What the tooltip shows: `'signature'`, `'hover'`, or null when hidden. */
    this.tipMode = null;
    this.hoverRange = null;

    this.input.setAttribute('aria-autocomplete', 'list');
    this.input.setAttribute('aria-expanded', 'false');
    this.input.setAttribute('aria-controls', `${this.id}-list`);
    this.input.addEventListener('blur', () => {
      this.close();
      this.hideTip();
    });
    this.input.addEventListener('scroll', () => {
      if (this.tipMode === 'hover') this.hideTip();
      if (this.list) this.position(this.popup, this.list.context.start, 'below');
      if (this.tipMode === 'signature') this.updateSignature();
    });
    this.input.addEventListener('mousedown', () => {
      this.close();
      this.hideTip();
    });
    this.input.addEventListener('click', () => this.updateSignature());
    this.input.addEventListener('keyup', (e) => {
      if (/^(?:Arrow|Home|End|Page)/.test(e.key) && !this.list) this.updateSignature();
    });
    this.input.addEventListener('mousemove', (e) => this.hoverMove(e));
    this.input.addEventListener('mouseleave', () => {
      clearTimeout(this.hoverTimer);
      if (this.tipMode === 'hover') this.hideTip();
    });
  }

  /** Handles a key press before the editor does, and returns whether it was handled. */
  keydown(e) {
    const mod = e.ctrlKey || e.metaKey;
    if (mod && (e.key === ' ' || e.code === 'Space')) {
      e.preventDefault();
      this.open(true);
      return true;
    }
    if (!this.list) {
      if (e.key === 'Escape' && this.tipMode) {
        this.hideTip();
        e.stopPropagation();
        return true;
      }
      return false;
    }
    const { groups } = this.list;
    switch (e.key) {
      case 'ArrowDown':
      case 'ArrowUp': {
        e.preventDefault();
        const step = e.key === 'ArrowDown' ? 1 : -1;
        this.select((this.list.selected + step + groups.length) % groups.length);
        return true;
      }
      case 'PageDown':
      case 'PageUp': {
        e.preventDefault();
        const step = e.key === 'PageDown' ? 8 : -8;
        this.select(Math.max(0, Math.min(groups.length - 1, this.list.selected + step)));
        return true;
      }
      case 'Enter':
      case 'Tab':
        if (e.shiftKey || mod || e.altKey) break;
        e.preventDefault();
        this.accept(groups[this.list.selected]);
        return true;
      case 'Escape':
        e.preventDefault();
        e.stopPropagation();
        this.close();
        return true;
      case 'ArrowLeft':
      case 'ArrowRight':
      case 'Home':
      case 'End':
        this.close();
        break;
    }
    return false;
  }

  /** Updates the completions and signature help after an edit. */
  onInput(e) {
    if (this.accepting || !reference) return;
    if (this.tipMode === 'hover') this.hideTip();
    const value = this.input.value;
    const caret = this.input.selectionStart;
    if (this.list) {
      this.open(this.list.explicit);
    } else if (e.inputType === 'insertText') {
      const typed = e.data ?? '';
      const opensPath = typed === ':' && value.slice(caret - 2, caret) === '::';
      if (/^[A-Za-z_]$/.test(typed) || typed === '.' || opensPath) this.open(false);
    }
    this.updateSignature();
  }

  /** Opens the completion list at the cursor, or updates it, or closes it if nothing matches. */
  open(explicit) {
    if (!reference) return;
    const { value, selectionStart: caret, selectionEnd } = this.input;
    const context = caret === selectionEnd ? completionsAt(value, caret, explicit) : null;
    const groups = context ? filterGroups(context.groups, context.word) : [];
    const exact = groups.length === 1 && groups[0].name === context.word;
    if (groups.length === 0 || (exact && !explicit)) {
      this.close();
      return;
    }
    const previous = this.list?.groups[this.list.selected]?.name;
    const selected = Math.max(0, groups.findIndex((group) => group.name === previous));
    this.list = { context, groups, selected, explicit: explicit || this.list?.explicit };
    this.hideTip();
    this.renderList();
  }

  close() {
    if (!this.list) return;
    this.list = null;
    this.popup?.remove();
    this.input.setAttribute('aria-expanded', 'false');
    this.input.removeAttribute('aria-activedescendant');
  }

  renderList() {
    if (!this.popup) {
      this.popup = document.createElement('div');
      this.popup.className = 'assist-popup';
      this.popup.innerHTML = `<ul class="assist-list" role="listbox" id="${this.id}-list"
        aria-label="Completions"></ul><div class="assist-detail"></div>`;
      // Keep the focus in the editor.
      this.popup.addEventListener('mousedown', (e) => e.preventDefault());
      this.popup.addEventListener('click', (e) => {
        const row = e.target.closest('.assist-row');
        if (row) this.accept(this.list.groups[Number(row.dataset.index)]);
      });
    }
    const { context, groups } = this.list;
    const word = context.word;
    const rows = groups.map((group, i) => {
      const { name } = group;
      const at = word ? name.toLowerCase().indexOf(word.toLowerCase()) : -1;
      const end = at + word.length;
      const label =
        at >= 0
          ? `${name.slice(0, at)}<b>${name.slice(at, end)}</b>${name.slice(end)}`
          : name;
      const swatch = swatchColor(group);
      const detail = this.detail(group);
      return `<li class="assist-row" role="option" id="${this.id}-${i}" data-index="${i}">
        <span class="assist-kind kind-${group.kind}">${KIND_LABELS[group.kind] ?? '?'}</span>
        <span class="assist-name">${label}${group.kind === 'macro' ? '!' : ''}</span>
        ${swatch ? `<span class="assist-swatch" style="background: ${swatch}"></span>` : ''}
        <span class="assist-type">${escapeHtml(detail)}</span></li>`;
    });
    this.popup.querySelector('.assist-list').innerHTML = rows.join('');
    if (!this.popup.isConnected) document.body.append(this.popup);
    this.input.setAttribute('aria-expanded', 'true');
    this.select(this.list.selected);
    this.position(this.popup, context.start, 'below');
  }

  /** The short text at the right of a completion: a type, or the types a method belongs to. */
  detail(group) {
    if (group.kind === 'keyword') return 'keyword';
    if (group.kind === 'local') return group.callable ? 'fn' : 'local';
    if (this.list?.context.unknownReceiver) {
      const owners = [...new Set(group.items.map((item) => item.owner))];
      return owners.length > 3 ? `${owners.slice(0, 3).join(', ')}, …` : owners.join(', ');
    }
    if (group.kind === 'type') {
      return group.items[0].owner || /^[a-z]/.test(group.name) ? 'module' : 'type';
    }
    return group.items.find((item) => item.returns)?.returns ?? '';
  }

  select(index) {
    this.list.selected = index;
    const list = this.popup.querySelector('.assist-list');
    for (const row of list.querySelectorAll('.assist-row.selected')) {
      row.classList.remove('selected');
      row.removeAttribute('aria-selected');
    }
    const row = list.children[index];
    row?.classList.add('selected');
    row?.setAttribute('aria-selected', 'true');
    row?.scrollIntoView({ block: 'nearest' });
    this.input.setAttribute('aria-activedescendant', `${this.id}-${index}`);
    const group = this.list.groups[index];
    const detail = this.popup.querySelector('.assist-detail');
    detail.innerHTML = group.items.length ? groupHtml(group) : '';
    detail.hidden = group.items.length === 0;
  }

  accept(group) {
    const value = this.input.value;
    const { start } = this.list.context;
    let end = this.input.selectionStart;
    while (end < value.length && /\w/.test(value[end])) end++;
    let text = group.kind === 'macro' ? `${group.name}!` : group.name;
    let back = 0;
    if (isCallable(group) && !/^!?\(/.test(value.slice(end, end + 2))) {
      const takesArgs =
        group.kind === 'local' || group.items.some((item) => item.arity > 0 || item.variadic);
      text += '()';
      back = takesArgs ? 1 : 0;
    }
    this.close();
    this.accepting = true;
    try {
      this.editor.replace(start, end, text);
    } finally {
      this.accepting = false;
    }
    if (back) {
      const caret = start + text.length - back;
      this.input.setSelectionRange(caret, caret);
    }
    this.updateSignature();
  }

  /** Shows the signature of the call around the cursor, if any. */
  updateSignature() {
    if (!reference || this.list) return;
    const { value, selectionStart: caret, selectionEnd } = this.input;
    let before = value.slice(0, caret);
    const inside = codeContext(before);
    if (inside?.kind === 'comment' || caret !== selectionEnd) {
      if (this.tipMode === 'signature') this.hideTip();
      return;
    }
    if (inside) before = before.slice(0, inside.start);
    const call = enclosingCall(before);
    const group = call ? resolve(before.slice(0, call.open)) : null;
    if (!group || !isCallable(group) || group.local) {
      if (this.tipMode === 'signature') this.hideTip();
      return;
    }
    const fits = group.items.filter((item) => item.arity > call.arg || item.variadic);
    const items = fits.length ? fits : group.items;
    const html = groupHtml({ ...group, items }, { param: call.arg });
    this.showTip('signature', html, call.open + 1, 'above');
  }

  hoverMove(e) {
    clearTimeout(this.hoverTimer);
    if (e.buttons || !reference) return;
    const offset = this.offsetAt(e.clientX, e.clientY);
    if (
      this.tipMode === 'hover' &&
      !(this.hoverRange && offset >= this.hoverRange[0] && offset < this.hoverRange[1])
    ) {
      this.hideTip();
    }
    if (offset >= 0 && this.tipMode !== 'hover') {
      this.hoverTimer = setTimeout(() => this.showHover(offset), HOVER_DELAY_MS);
    }
  }

  showHover(offset) {
    if (this.list) return;
    const value = this.input.value;
    if (!/\w/.test(value[offset] ?? '')) return;
    let start = offset;
    let end = offset;
    while (start > 0 && /\w/.test(value[start - 1])) start--;
    while (end < value.length && /\w/.test(value[end])) end++;
    if (!/^[A-Za-z_]/.test(value.slice(start, end)) || codeContext(value.slice(0, start))) return;
    const group = resolve(value.slice(0, end));
    if (!group || group.local) return;
    this.hoverRange = [start, end];
    this.showTip('hover', groupHtml(group), start, 'below');
  }

  showTip(mode, html, offset, side) {
    if (!this.tip) {
      this.tip = document.createElement('div');
      this.tip.className = 'assist-tip';
      this.tip.setAttribute('role', 'tooltip');
    }
    this.tipMode = mode;
    this.tip.dataset.mode = mode;
    this.tip.innerHTML = html;
    if (!this.tip.isConnected) document.body.append(this.tip);
    this.position(this.tip, offset, side);
  }

  hideTip() {
    clearTimeout(this.hoverTimer);
    this.tipMode = null;
    this.hoverRange = null;
    this.tip?.remove();
  }

  /** Places a fixed-position element next to the text at `offset`, flipping it to fit on screen. */
  position(element, offset, side) {
    const m = metrics(this.input);
    const before = this.input.value.slice(0, offset);
    const line = before.split('\n').length - 1;
    const column = offset - before.lastIndexOf('\n') - 1;
    const rect = this.input.getBoundingClientRect();
    const x = rect.left + m.left + column * m.charWidth - this.input.scrollLeft;
    const top = rect.top + m.top + line * m.lineHeight - this.input.scrollTop;
    element.style.left = '0px';
    element.style.top = '0px';
    const { width, height } = element.getBoundingClientRect();
    const below = top + m.lineHeight + 2;
    const above = top - height - 2;
    const fits = (y) => y >= 0 && y + height <= innerHeight;
    const [preferred, other] = side === 'below' ? [below, above] : [above, below];
    const y = fits(preferred) || !fits(other) ? preferred : other;
    const indent = element === this.popup ? 30 : 8;
    element.style.left = `${Math.max(4, Math.min(x - indent, innerWidth - width - 4))}px`;
    element.style.top = `${Math.max(4, y)}px`;
  }

  /** Returns the text offset under a point in the textarea, or -1 past the end of a line. */
  offsetAt(clientX, clientY) {
    const m = metrics(this.input);
    const rect = this.input.getBoundingClientRect();
    const line = Math.floor((clientY - rect.top - m.top + this.input.scrollTop) / m.lineHeight);
    const column = Math.floor((clientX - rect.left - m.left + this.input.scrollLeft) / m.charWidth);
    const lines = this.input.value.split('\n');
    if (line < 0 || line >= lines.length || column < 0 || column >= lines[line].length) return -1;
    let offset = column;
    for (let i = 0; i < line; i++) offset += lines[i].length + 1;
    return offset;
  }
}
