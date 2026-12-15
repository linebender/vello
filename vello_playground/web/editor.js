// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

// A code editor: a transparent <textarea> over a highlighted <pre>. The textarea keeps native
// editing (caret, selection, IME, undo), and the <pre> follows its scroll position. Completions,
// signature help and hover docs come from `completion.js`, once `setReference` has been called.

import { Assist } from './completion.js';
import { highlight } from './highlight.js';

const INDENT = '    ';
const OPENERS = { '{': '}', '(': ')', '[': ']' };

export class Editor {
  /**
   * @param {HTMLElement} root - Element to build the editor in.
   * @param {object} callbacks - `onChange(source)` after every edit, and `onRun()` for Ctrl+Enter.
   */
  constructor(root, { onChange, onRun }) {
    this.onChange = onChange;
    this.onRun = onRun;
    root.classList.add('editor');
    root.innerHTML = `
      <div class="editor-gutter" aria-hidden="true"><div class="editor-gutter-inner"></div></div>
      <div class="editor-code">
        <div class="editor-layer" aria-hidden="true">
          <div class="editor-error-line" hidden></div>
          <pre class="editor-highlight"><code></code></pre>
        </div>
        <textarea class="editor-input" spellcheck="false" autocapitalize="off" autocomplete="off"
          autocorrect="off" wrap="off" aria-label="Scene source code"></textarea>
      </div>`;
    this.gutter = root.querySelector('.editor-gutter-inner');
    this.layer = root.querySelector('.editor-layer');
    this.code = root.querySelector('.editor-highlight code');
    this.errorLine = root.querySelector('.editor-error-line');
    this.input = root.querySelector('.editor-input');
    this.lineCount = 0;
    this.error = null;

    this.assist = new Assist(this);

    this.input.addEventListener('input', (e) => {
      this.refresh();
      this.assist.onInput(e);
      this.onChange(this.input.value);
    });
    this.input.addEventListener('scroll', () => this.syncScroll());
    this.input.addEventListener('keydown', (e) => this.keydown(e));
  }

  get value() {
    return this.input.value;
  }

  /** Replaces the whole text, which also clears the undo history. */
  set value(text) {
    this.assist.close();
    this.assist.hideTip();
    this.input.value = text;
    this.input.setSelectionRange(0, 0);
    this.input.scrollTop = 0;
    this.refresh();
  }

  focus() {
    this.input.focus();
  }

  /** Inserts `text` at the cursor, replacing the selection, as one undoable edit. */
  insert(text) {
    this.input.focus();
    this.replace(this.input.selectionStart, this.input.selectionEnd, text);
  }

  /** Marks the 1-based `line` as having an error, or clears the mark when `error` is null. */
  setError(error) {
    this.error = error;
    this.renderGutter(true);
    const line = error?.line;
    this.errorLine.hidden = !line;
    if (line) {
      this.errorLine.style.top = `calc(var(--editor-pad) + ${line - 1} * var(--editor-line))`;
    }
  }

  /** Moves the cursor to the start of `line`, and column if given, and scrolls it into view. */
  goTo(line, column = 1) {
    const lines = this.input.value.split('\n');
    let offset = 0;
    for (let i = 0; i < Math.min(line - 1, lines.length); i++) offset += lines[i].length + 1;
    offset += Math.max(0, column - 1);
    this.input.focus();
    this.input.setSelectionRange(offset, offset);
    const lineHeight = parseFloat(getComputedStyle(this.input).lineHeight);
    const top = (line - 1) * lineHeight;
    if (top < this.input.scrollTop || top > this.input.scrollTop + this.input.clientHeight - 2 * lineHeight) {
      this.input.scrollTop = top - this.input.clientHeight / 3;
    }
  }

  refresh() {
    const text = this.input.value;
    // A trailing newline would otherwise not get a line box, and the layers would drift apart.
    this.code.innerHTML = highlight(text) + (text.endsWith('\n') || text === '' ? ' ' : '');
    this.renderGutter(false);
    this.syncScroll();
  }

  renderGutter(force) {
    const count = this.input.value.split('\n').length;
    if (count === this.lineCount && !force) return;
    this.lineCount = count;
    const errorLine = this.error?.line;
    let html = '';
    for (let i = 1; i <= count; i++) {
      html += i === errorLine ? `<div class="error" title="">${i}</div>` : `<div>${i}</div>`;
    }
    this.gutter.innerHTML = html;
    const marked = this.gutter.querySelector('.error');
    if (marked) marked.title = this.error.message;
  }

  syncScroll() {
    const { scrollLeft, scrollTop } = this.input;
    this.layer.style.transform = `translate(${-scrollLeft}px, ${-scrollTop}px)`;
    this.gutter.style.transform = `translateY(${-scrollTop}px)`;
  }

  replace(start, end, text) {
    this.input.setSelectionRange(start, end);
    // `insertText` keeps the edit in the browser's undo history, unlike assigning `value`.
    if (!document.execCommand('insertText', false, text)) {
      this.input.setRangeText(text, start, end, 'end');
      this.input.dispatchEvent(new Event('input'));
    }
  }

  /** Replaces whole lines `[first, last]` with `map(line)` and keeps them selected. */
  mapLines(map) {
    const { value, selectionStart, selectionEnd } = this.input;
    const start = value.lastIndexOf('\n', selectionStart - 1) + 1;
    let end = value.indexOf('\n', selectionEnd - (selectionEnd > selectionStart && value[selectionEnd - 1] === '\n' ? 1 : 0));
    if (end === -1) end = value.length;
    const lines = value.slice(start, end).split('\n');
    const mapped = map(lines).join('\n');
    this.replace(start, end, mapped);
    this.input.setSelectionRange(start, start + mapped.length);
  }

  keydown(e) {
    if (this.assist.keydown(e)) return;
    const mod = e.ctrlKey || e.metaKey;
    const { value, selectionStart: start, selectionEnd: end } = this.input;
    if (mod && (e.key === 'Enter' || e.key === 's')) {
      e.preventDefault();
      this.onRun();
    } else if (mod && e.key === '/') {
      e.preventDefault();
      this.mapLines((lines) => {
        const code = lines.filter((l) => l.trim());
        const commented = code.length > 0 && code.every((l) => /^\s*\/\//.test(l));
        if (commented) return lines.map((l) => l.replace(/^(\s*)\/\/ ?/, '$1'));
        const indent = Math.min(...code.map((l) => l.match(/^ */)[0].length));
        return lines.map((l) => (l.trim() ? `${l.slice(0, indent)}// ${l.slice(indent)}` : l));
      });
    } else if (e.key === 'Tab' && !mod && !e.altKey) {
      e.preventDefault();
      if (e.shiftKey) {
        this.mapLines((lines) => lines.map((l) => l.replace(/^ {1,4}/, '')));
      } else if (value.slice(start, end).includes('\n')) {
        this.mapLines((lines) => lines.map((l) => (l ? INDENT + l : l)));
      } else {
        const column = start - value.lastIndexOf('\n', start - 1) - 1;
        this.replace(start, end, ' '.repeat(4 - (column % 4)));
      }
    } else if (e.key === 'Enter' && !mod && !e.shiftKey && !e.altKey && !e.isComposing) {
      e.preventDefault();
      const lineStart = value.lastIndexOf('\n', start - 1) + 1;
      const indent = value.slice(lineStart, start).match(/^ */)[0];
      const before = value.slice(lineStart, start).trimEnd().at(-1);
      const after = value[end];
      if (before in OPENERS) {
        const inner = `\n${indent}${INDENT}`;
        if (after === OPENERS[before]) {
          this.replace(start, end, `${inner}\n${indent}`);
          this.input.setSelectionRange(start + inner.length, start + inner.length);
        } else {
          this.replace(start, end, inner);
        }
      } else {
        this.replace(start, end, `\n${indent}`);
      }
    } else if ('})]'.includes(e.key) && e.key.length === 1 && start === end && !mod) {
      const lineStart = value.lastIndexOf('\n', start - 1) + 1;
      const typed = value.slice(lineStart, start);
      if (typed.length >= 4 && /^ +$/.test(typed)) {
        e.preventDefault();
        this.replace(start - 4, start, e.key);
      }
    }
  }
}
