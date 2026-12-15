// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

// Rust syntax highlighting for the editor, the docs, and the snippets in the resources panel.

const KEYWORDS = new Set([
  'as', 'break', 'const', 'continue', 'crate', 'do', 'else', 'enum', 'extern', 'false', 'fn',
  'for', 'if', 'impl', 'in', 'let', 'loop', 'match', 'mod', 'move', 'mut', 'pub', 'ref', 'return',
  'self', 'Self', 'static', 'struct', 'super', 'switch', 'throw', 'trait', 'true', 'type',
  'unsafe', 'use', 'where', 'while',
]);

const PRIMITIVES = new Set([
  'bool', 'char', 'f32', 'f64', 'i8', 'i16', 'i32', 'i64', 'i128', 'isize', 'str', 'u8', 'u16',
  'u32', 'u64', 'u128', 'usize', 'String', 'Vec',
]);

/** Variables that the playground defines for every frame. */
export const INPUTS = new Set([
  'ctx', 'width', 'height', 'time', 'frame', 'mouse', 'mouse_down', 'pixel_ratio',
]);

const TOKEN = new RegExp(
  [
    String.raw`(?<comment>\/\/[^\n]*|\/\*[\s\S]*?(?:\*\/|$))`,
    String.raw`(?<string>r#*"[\s\S]*?(?:"#*|$)|b?"(?:[^"\\]|\\[\s\S])*(?:"|$)|\x60[^\x60]*(?:\x60|$))`,
    String.raw`(?<char>b?'(?:[^'\\\n]|\\[^\n]{1,8}?)')`,
    String.raw`(?<lifetime>'[A-Za-z_]\w*)`,
    String.raw`(?<number>\b(?:0x[\da-fA-F_]+|0b[01_]+|0o[0-7_]+|\d[\d_]*(?:\.(?!\.)[\d_]*)?(?:[eE][+-]?\d+)?)(?:_?(?:[iu](?:8|16|32|64|128|size)|f32|f64))?)`,
    String.raw`(?<ident>[A-Za-z_]\w*)`,
    String.raw`(?<punct>::|->|=>|[{}()\[\];,.:]|[-+*/%=!<>&|^?@#~]+)`,
  ].join('|'),
  'g',
);

/** Escapes text for use inside HTML elements. */
export function escapeHtml(text) {
  return text.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
}

function identClass(name, source, end) {
  if (KEYWORDS.has(name)) return 'kw';
  if (PRIMITIVES.has(name)) return 'ty';
  if (source[end] === '!' && source[end + 1] !== '=') return 'mac';
  if (/^[A-Z][A-Z\d_]+$/.test(name)) return 'const';
  if (/^[A-Z]/.test(name)) return 'ty';
  if (/^\s*\(/.test(source.slice(end, end + 64))) return 'fn';
  if (INPUTS.has(name)) return 'input';
  return null;
}

/** Returns `source` as HTML with `<span class="tok-...">` around highlighted tokens. */
export function highlight(source) {
  let html = '';
  let last = 0;
  for (const match of source.matchAll(TOKEN)) {
    let start = match.index;
    let text = match[0];
    // Skip the `!` that was emitted with the macro name before it.
    if (start < last) {
      text = text.slice(last - start);
      start = last;
      if (!text) continue;
    }
    html += escapeHtml(source.slice(last, start));
    last = start + text.length;
    const groups = match.groups;
    let cls = null;
    if (groups.comment) cls = 'comment';
    else if (groups.string || groups.char) cls = 'str';
    else if (groups.lifetime) cls = 'kw';
    else if (groups.number) cls = 'num';
    else if (groups.ident) {
      cls = identClass(text, source, last);
      // The `!` of a macro belongs to its name.
      if (cls === 'mac') {
        html += `<span class="tok-mac">${text}!</span>`;
        last += 1;
        continue;
      }
    } else if (groups.punct) cls = text === '&' || text === '&&' || text === '|' ? 'op' : 'punct';
    html += cls ? `<span class="tok-${cls}">${escapeHtml(text)}</span>` : escapeHtml(text);
  }
  return html + escapeHtml(source.slice(last));
}

/**
 * If the end of `source` is inside a comment, or a string or character literal, returns
 * `{ kind, start }` with `kind` `'comment'` or `'string'` and the offset where it starts.
 * Otherwise returns `null`.
 */
export function codeContext(source) {
  // The end is inside a comment or string exactly when one more character would extend it.
  const end = source.length;
  for (const match of `${source}x`.matchAll(TOKEN)) {
    if (match.index + match[0].length <= end) continue;
    if (match.index >= end) return null;
    const { comment, string, char } = match.groups;
    if (comment) return { kind: 'comment', start: match.index };
    if (string || char) return { kind: 'string', start: match.index };
    return null;
  }
  return null;
}

/** Creates a `<pre>` with highlighted code. */
export function codeBlock(source, className = 'snippet') {
  const pre = document.createElement('pre');
  pre.className = className;
  const code = document.createElement('code');
  code.innerHTML = highlight(source);
  pre.append(code);
  return pre;
}
