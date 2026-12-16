/*
Copyright 2026 OÜ KAVAL AI (registry code 17393877)

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

import { NgTemplateOutlet } from '@angular/common';
import { Component, computed, input } from '@angular/core';

/** A run of inline content: text, a line break, code, emphasis or a link. */
export type MdInline =
  | { kind: 'text'; text: string }
  | { kind: 'break' }
  | { kind: 'code'; text: string }
  | { kind: 'strong'; children: MdInline[] }
  | { kind: 'em'; children: MdInline[] }
  | { kind: 'link'; href: string; children: MdInline[] };

/** A block: a paragraph, a fenced code block or a list of items. */
export type MdBlock =
  | { kind: 'paragraph'; children: MdInline[] }
  | { kind: 'code'; text: string }
  | { kind: 'list'; ordered: boolean; start: number; items: MdInline[][] };

/** The schemes a link may have; anything else stays text. */
const SAFE_PROTOCOLS = new Set(['http:', 'https:', 'mailto:']);

/** Nesting beyond this is text: emphasis in a link in emphasis… is not worth a deep tree. */
const MAX_DEPTH = 6;

/** How far a link's label and address are looked for, so unclosed brackets cost little. */
const LABEL_LIMIT = 1000;
const ADDRESS_LIMIT = 2048;

const PUNCTUATION = '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~';
const URL_TRAILING = '.,;:!?\'"*';

const FENCE = /^ {0,3}(`{3,}|~{3,})/;
const BULLET = /^ {0,3}[-*+][ \t]+(.*)$/;
const ORDERED = /^ {0,3}(\d{1,9})[.)][ \t]+(.*)$/;

/**
 * The address a link may point at: an absolute `http:`, `https:` or `mailto:`
 * URL, as the browser would parse it (so `java\tscript:` is recognised for
 * what it is), or `null`.
 */
export function safeHref(raw: string): string | null {
  let url: URL;
  try {
    url = new URL(raw);
  } catch {
    return null;
  }
  return SAFE_PROTOCOLS.has(url.protocol) ? url.href : null;
}

function isSpace(ch: string | undefined): boolean {
  return ch === ' ' || ch === '\t' || ch === '\n';
}

function isWordChar(ch: string | undefined): boolean {
  return !!ch && ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9'));
}

/** Text with each backslash-escaped punctuation character read as itself. */
function unescapePunctuation(text: string): string {
  let out = '';
  for (let i = 0; i < text.length; i++) {
    if (text[i] === '\\' && i + 1 < text.length && PUNCTUATION.includes(text[i + 1])) i++;
    out += text[i];
  }
  return out;
}

/** Where a `[label](address)` starting at `open` ends, or `null` if it is not one. */
function matchLink(
  source: string,
  open: number,
  to: number
): { labelFrom: number; labelTo: number; address: string; end: number } | null {
  let depth = 0;
  let close = -1;
  const labelLimit = Math.min(to, open + LABEL_LIMIT);
  for (let j = open; j < labelLimit; j++) {
    const ch = source[j];
    if (ch === '\\') {
      j++;
    } else if (ch === '[') {
      depth++;
    } else if (ch === ']' && --depth === 0) {
      close = j;
      break;
    }
  }
  if (close < 0 || close + 1 >= to || source[close + 1] !== '(') return null;
  const from = close + 2;
  const addressLimit = Math.min(to, from + ADDRESS_LIMIT);
  let parens = 0;
  for (let k = from; k < addressLimit; k++) {
    const ch = source[k];
    if (ch === '\\') {
      k++;
    } else if (ch === '\n') {
      return null;
    } else if (ch === '(') {
      parens++;
    } else if (ch === ')') {
      if (parens === 0) {
        const written = source.slice(from, k).trim();
        const angled = written.startsWith('<') ? written.indexOf('>') : -1;
        const address = unescapePunctuation(angled > 0 ? written.slice(1, angled) : written.split(/\s/, 1)[0]);
        return { labelFrom: open + 1, labelTo: close, address, end: k + 1 };
      }
      parens--;
    }
  }
  return null;
}

/** A bare `http(s)://` address starting at `i`, without the punctuation that ends its sentence. */
function matchBareUrl(source: string, i: number, to: number): number {
  const head = source.slice(i, i + 8).toLowerCase();
  if (!head.startsWith('https://') && !head.startsWith('http://')) return -1;
  let end = i;
  while (end < to && !isSpace(source[end]) && source[end] !== '<') end++;
  const keepsParen = source.slice(i, end).includes('(');
  while (end > i && (URL_TRAILING.includes(source[end - 1]) || (source[end - 1] === ')' && !keepsParen))) end--;
  return end;
}

/**
 * Inline markdown between `from` and `to`: escapes, line breaks, code spans,
 * `**strong**`, `*emphasis*`, links and bare addresses. An image is its alt
 * text, so a comment cannot make the reader's browser fetch anything. Each
 * kind of closer that was looked for and not found is remembered, so a run of
 * unmatched delimiters costs one scan rather than one per delimiter.
 */
function parseInline(source: string, from: number, to: number, depth: number, inLink: boolean): MdInline[] {
  const nodes: MdInline[] = [];
  let text = '';
  const push = (node: MdInline) => {
    if (text) nodes.push({ kind: 'text', text });
    text = '';
    nodes.push(node);
  };
  const nested = depth < MAX_DEPTH;
  let noStrongAfter = Infinity;
  let noEmAfter = Infinity;
  const noCodeAfter = new Map<number, number>();

  const strongClose = (start: number): number => {
    for (let j = source.indexOf('**', start + 1); j >= 0 && j + 2 <= to; j = source.indexOf('**', j + 1)) {
      if (!isSpace(source[j - 1])) return j;
    }
    return -1;
  };
  const emClose = (start: number): number => {
    for (let j = start + 1; j < to; j++) {
      if (source[j] !== '*') continue;
      if (j + 1 < to && source[j + 1] === '*') {
        j++;
      } else if (!isSpace(source[j - 1])) {
        return j;
      }
    }
    return -1;
  };
  const codeClose = (start: number, run: number): number => {
    for (let j = start; j < to; ) {
      if (source[j] !== '`') {
        j++;
        continue;
      }
      let length = 0;
      while (j + length < to && source[j + length] === '`') length++;
      if (length === run) return j;
      j += length;
    }
    return -1;
  };

  let i = from;
  while (i < to) {
    const ch = source[i];
    const next = i + 1 < to ? source[i + 1] : undefined;

    if (ch === '\\' && next !== undefined && PUNCTUATION.includes(next)) {
      text += next;
      i += 2;
      continue;
    }
    if (ch === '\n') {
      push({ kind: 'break' });
      i++;
      continue;
    }
    if (ch === '`') {
      let run = 0;
      while (i + run < to && source[i + run] === '`') run++;
      const close = i >= (noCodeAfter.get(run) ?? Infinity) ? -1 : codeClose(i + run, run);
      if (close < 0) {
        noCodeAfter.set(run, Math.min(i, noCodeAfter.get(run) ?? Infinity));
        text += source.slice(i, i + run);
        i += run;
        continue;
      }
      let code = source.slice(i + run, close).replace(/\n/g, ' ');
      if (code.length > 2 && code.startsWith(' ') && code.endsWith(' ') && code.trim()) code = code.slice(1, -1);
      push({ kind: 'code', text: code });
      i = close + run;
      continue;
    }
    if (nested && ch === '*' && next === '*') {
      if (i < noStrongAfter && i + 2 < to && !isSpace(source[i + 2])) {
        const close = strongClose(i + 2);
        if (close >= 0) {
          push({ kind: 'strong', children: parseInline(source, i + 2, close, depth + 1, inLink) });
          i = close + 2;
          continue;
        }
        noStrongAfter = i;
      }
      text += '**';
      i += 2;
      continue;
    }
    if (nested && ch === '*') {
      if (i < noEmAfter && next !== undefined && !isSpace(next)) {
        const close = emClose(i + 1);
        if (close >= 0) {
          push({ kind: 'em', children: parseInline(source, i + 1, close, depth + 1, inLink) });
          i = close + 1;
          continue;
        }
        noEmAfter = i;
      }
      text += '*';
      i++;
      continue;
    }
    if (ch === '!' && next === '[') {
      const image = matchLink(source, i + 1, to);
      if (image) {
        text += source.slice(image.labelFrom, image.labelTo);
        i = image.end;
        continue;
      }
    }
    if (nested && !inLink && ch === '[') {
      const link = matchLink(source, i, to);
      if (link) {
        const href = safeHref(link.address);
        if (href) {
          push({ kind: 'link', href, children: parseInline(source, link.labelFrom, link.labelTo, depth + 1, true) });
        } else {
          text += source.slice(i, link.end);
        }
        i = link.end;
        continue;
      }
    }
    if (!inLink && ch === '<') {
      const close = source.indexOf('>', i + 1);
      const inside = close > 0 && close < to && close - i <= ADDRESS_LIMIT ? source.slice(i + 1, close) : '';
      const href = inside && !/\s/.test(inside) ? safeHref(inside) : null;
      if (href) {
        push({ kind: 'link', href, children: [{ kind: 'text', text: inside }] });
        i = close + 1;
        continue;
      }
    }
    if (!inLink && (ch === 'h' || ch === 'H') && !isWordChar(source[i - 1])) {
      const end = matchBareUrl(source, i, to);
      const href = end > 0 ? safeHref(source.slice(i, end)) : null;
      if (href) {
        push({ kind: 'link', href, children: [{ kind: 'text', text: source.slice(i, end) }] });
        i = end;
        continue;
      }
    }
    text += ch;
    i++;
  }
  if (text) nodes.push({ kind: 'text', text });
  return nodes;
}

/** A list while its items are collected: each item's lines, in order. */
interface ListDraft {
  ordered: boolean;
  start: number;
  items: string[][];
}

function inline(text: string): MdInline[] {
  return parseInline(text, 0, text.length, 0, false);
}

/**
 * Markdown as a tree of blocks: paragraphs (each line break kept), fenced
 * code blocks, and bullet or numbered lists, whose items continue on indented
 * lines. Headings, quotes, tables and HTML are not interpreted: they read as
 * the text they are.
 */
export function parseMarkdown(source: string): MdBlock[] {
  const lines = source.replace(/\r\n?/g, '\n').split('\n');
  const blocks: MdBlock[] = [];
  let paragraph: string[] = [];
  let list: ListDraft | null = null;

  /** Close the open paragraph or list; at most one of them is open. */
  const close = () => {
    if (paragraph.length) blocks.push({ kind: 'paragraph', children: inline(paragraph.join('\n')) });
    if (list) {
      const items = list.items.map((item) => inline(item.join('\n')));
      blocks.push({ kind: 'list', ordered: list.ordered, start: list.start, items });
    }
    paragraph = [];
    list = null;
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const fence = FENCE.exec(line);
    // A backtick fence's info string holds no backtick: ```x``` is a code span.
    if (fence && !(fence[1][0] === '`' && line.slice(fence.index + fence[0].length).includes('`'))) {
      close();
      const body: string[] = [];
      for (i++; i < lines.length && !lines[i].trim().startsWith(fence[1]); i++) body.push(lines[i]);
      blocks.push({ kind: 'code', text: body.join('\n') });
      continue;
    }
    if (!line.trim()) {
      close();
      continue;
    }
    const bullet = BULLET.exec(line);
    const numbered = bullet ? null : ORDERED.exec(line);
    if (bullet || numbered) {
      const ordered = numbered !== null;
      if (list === null || list.ordered !== ordered) {
        close();
        list = { ordered, start: numbered ? Number(numbered[1]) : 1, items: [] };
      }
      list.items.push([bullet ? bullet[1] : numbered![2]]);
      continue;
    }
    if (list !== null && (line.startsWith(' ') || line.startsWith('\t'))) {
      list.items[list.items.length - 1].push(line.trim());
      continue;
    }
    if (list !== null) close();
    paragraph.push(line.trim());
  }
  close();
  return blocks;
}

/**
 * Markdown written by someone else — a feedback comment from an anonymous chat
 * user — rendered as a safe subset: paragraphs and line breaks, `**bold**`,
 * `*italic*`, inline and fenced code, bullet and numbered lists, and links.
 *
 * Nothing goes through `innerHTML`: the text is parsed into a small tree that
 * the template renders element by element, so markup in it is text. A link is
 * kept only for `http:`, `https:` and `mailto:` and opens in a new tab without
 * the opener or a referrer; any other `[label](address)` stays as written. An
 * image is its alt text and is never loaded, since a remote image would tell
 * its author who read the comment and when.
 */
@Component({
  selector: 'ui-markdown',
  imports: [NgTemplateOutlet],
  templateUrl: './markdown.html',
  styleUrl: './markdown.css',
})
export class UiMarkdown {
  readonly text = input<string | null | undefined>('');
  readonly blocks = computed(() => parseMarkdown(this.text() ?? ''));
}
