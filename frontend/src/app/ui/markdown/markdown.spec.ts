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

import { ComponentFixture, TestBed } from '@angular/core/testing';
import { UiMarkdown, parseMarkdown, safeHref } from './markdown';

describe('UiMarkdown', () => {
  let fixture: ComponentFixture<UiMarkdown>;

  function render(text: string | null): HTMLElement {
    fixture = TestBed.createComponent(UiMarkdown);
    fixture.componentRef.setInput('text', text);
    fixture.detectChanges();
    return fixture.nativeElement;
  }

  it('renders nothing for no text', () => {
    expect(render(null).children.length).toBe(0);
    expect(render('').children.length).toBe(0);
  });

  it('keeps paragraphs apart and each line break within one', () => {
    const el = render('First line\nsecond line\n\n\nNext paragraph');
    const paragraphs = el.querySelectorAll('p');
    expect(paragraphs.length).toBe(2);
    expect(paragraphs[0].querySelectorAll('br').length).toBe(1);
    expect(paragraphs[0].textContent).toBe('First linesecond line');
    expect(paragraphs[1].textContent).toBe('Next paragraph');
  });

  it('renders bold, italic and code without adding spaces', () => {
    const el = render('A **bold**, *italic* and `x < y` word.');
    const p = el.querySelector('p')!;
    expect(p.textContent).toBe('A bold, italic and x < y word.');
    expect(p.querySelector('strong')!.textContent).toBe('bold');
    expect(p.querySelector('em')!.textContent).toBe('italic');
    expect(p.querySelector('code')!.textContent).toBe('x < y');
  });

  it('nests emphasis', () => {
    const el = render('*a **b** c* and **d *e* f**');
    expect(el.querySelector('em > strong')!.textContent).toBe('b');
    expect(el.querySelector('strong > em')!.textContent).toBe('e');
  });

  it('renders a fenced code block as text, markup included', () => {
    const el = render('Before\n```html\n<b>**not bold**</b>\n  indented\n```\nAfter');
    const pre = el.querySelector('pre code')!;
    expect(pre.textContent).toBe('<b>**not bold**</b>\n  indented');
    expect(el.querySelector('b')).toBeNull();
    expect(el.querySelector('strong')).toBeNull();
    expect(Array.from(el.querySelectorAll('p')).map((p) => p.textContent)).toEqual(['Before', 'After']);
  });

  it('runs an unclosed fence to the end', () => {
    const el = render('~~~\ncode');
    expect(el.querySelector('pre')!.textContent).toBe('code');
  });

  it('renders bullet and numbered lists, with continued items', () => {
    const el = render('- one\n- **two**\n  continued\n\n3. three\n4) four\nAfter');
    const ul = el.querySelector('ul')!;
    expect(Array.from(ul.querySelectorAll('li')).map((li) => li.textContent)).toEqual(['one', 'twocontinued']);
    expect(ul.querySelector('li strong')!.textContent).toBe('two');
    expect(ul.querySelector('li br')).not.toBeNull();
    const ol = el.querySelector('ol')!;
    expect(ol.getAttribute('start')).toBe('3');
    expect(Array.from(ol.querySelectorAll('li')).map((li) => li.textContent)).toEqual(['three', 'four']);
    expect(el.querySelector('p')!.textContent).toBe('After');
  });

  it('starts a new list when the kind changes', () => {
    const blocks = parseMarkdown('* a\n1. b\n+ c');
    expect(blocks.map((b) => b.kind === 'list' && b.ordered)).toEqual([false, true, false]);
  });

  it('ends a list at an unindented line', () => {
    expect(parseMarkdown('- a\nb').map((b) => b.kind)).toEqual(['list', 'paragraph']);
  });

  it('links http, https and mailto addresses, in a new tab without opener or referrer', () => {
    const el = render('[docs](https://docs.kaval.ai/a_(b)) [site](http://example.com "Title") [mail](mailto:ada@example.com) [x](<https://x.org/a b>)');
    const links = Array.from(el.querySelectorAll('a'));
    expect(links.map((a) => a.getAttribute('href'))).toEqual([
      'https://docs.kaval.ai/a_(b)',
      'http://example.com/',
      'mailto:ada@example.com',
      'https://x.org/a%20b',
    ]);
    expect(links[0].textContent).toBe('docs');
    for (const a of links) {
      expect(a.getAttribute('target')).toBe('_blank');
      expect(a.getAttribute('rel')).toBe('noopener noreferrer nofollow');
    }
  });

  it('keeps a link to any other scheme as the text it was written as', () => {
    const el = render(
      '[click](javascript:alert(1)) [tab](java\tscript:alert(1)) [data](data:text/html,<b>x</b>) [rel](/settings) [v](vbscript:x)'
    );
    expect(el.querySelector('a')).toBeNull();
    expect(el.querySelector('b')).toBeNull();
    expect(el.textContent).toContain('[click](javascript:alert(1))');
    expect(el.textContent).toContain('[rel](/settings)');
  });

  it('never loads an image: it is its alt text', () => {
    const el = render('See ![the tracking pixel](https://evil.example/p.gif?who=me) and ![](http://x.org/i.png).');
    expect(el.querySelector('img')).toBeNull();
    expect(el.querySelector('a')).toBeNull();
    expect(el.querySelector('p')!.textContent).toBe('See the tracking pixel and .');
  });

  it('treats HTML as text', () => {
    const el = render('<script>alert(1)</script><img src=x onerror="alert(2)"> <a href="javascript:x">y</a>');
    expect(el.querySelector('script, img, a')).toBeNull();
    expect(el.textContent).toContain('<img src=x onerror="alert(2)">');
  });

  it('links bare and angle-bracketed addresses, without the punctuation after them', () => {
    const el = render('Open https://kaval.ai/docs. Or (see http://x.org/a), <https://y.org/b> or <mailto:a@b.org>; not <b> nor xhttps://z.org');
    expect(Array.from(el.querySelectorAll('a')).map((a) => a.textContent)).toEqual([
      'https://kaval.ai/docs',
      'http://x.org/a',
      'https://y.org/b',
      'mailto:a@b.org',
    ]);
    expect(el.textContent).toContain('<b> nor xhttps://z.org');
  });

  it('keeps a parenthesis that belongs to a bare address', () => {
    const el = render('https://en.wikipedia.org/wiki/Ada_(name)');
    expect(el.querySelector('a')!.textContent).toBe('https://en.wikipedia.org/wiki/Ada_(name)');
  });

  it('reads escapes in a label and an address, and no address across lines', () => {
    const el = render('[a \\] b](https://x.org/\\)) and [c](https://y.org\nz)');
    const links = el.querySelectorAll('a');
    expect(links.length).toBe(2);
    expect(links[0].textContent).toBe('a ] b');
    expect(links[0].getAttribute('href')).toBe('https://x.org/)');
    // The second is no link of its own: only its address is linked, as a bare one.
    expect(el.textContent).toContain('[c](https://y.org');
    expect(links[1].textContent).toBe('https://y.org');
  });

  it('does not link inside a link label', () => {
    const el = render('[see https://a.org and [b](https://b.org)](https://c.org)');
    const links = el.querySelectorAll('a');
    expect(links.length).toBe(1);
    expect(links[0].getAttribute('href')).toBe('https://c.org/');
    expect(links[0].textContent).toBe('see https://a.org and [b](https://b.org)');
  });

  it('reads escaped punctuation literally', () => {
    const el = render('\\*not italic\\* and \\[not a link\\](https://x.org) and \\a');
    expect(el.querySelector('em')).toBeNull();
    expect(el.textContent).toBe('*not italic* and [not a link](https://x.org) and \\a');
    // What is left is a bare address, linked as itself.
    expect(el.querySelector('a')!.textContent).toBe('https://x.org');
  });

  it('leaves unmatched delimiters as they are', () => {
    const el = render('2 * 3 = 6, ** loose, **open, *open, [x] (y), [z](unclosed, !bang, ``a`b');
    expect(el.querySelector('em, strong, code, a')).toBeNull();
    expect(el.textContent).toBe('2 * 3 = 6, ** loose, **open, *open, [x] (y), [z](unclosed, !bang, ``a`b');
  });

  it('reads code spans of several backticks and trims their padding', () => {
    const el = render('``a ` b`` and ` `` ` and ```inline```');
    expect(Array.from(el.querySelectorAll('code')).map((c) => c.textContent)).toEqual(['a ` b', '``', 'inline']);
    expect(el.querySelector('pre')).toBeNull();
  });

  it('keeps emphasis inside a code span as text', () => {
    const el = render('`**x**`');
    expect(el.querySelector('strong')).toBeNull();
    expect(el.querySelector('code')!.textContent).toBe('**x**');
  });

  it('handles a hostile run of delimiters quickly', () => {
    const hostile = '*'.repeat(5000) + '`'.repeat(5000) + '['.repeat(5000) + '**a '.repeat(2000);
    const started = performance.now();
    parseMarkdown(hostile);
    expect(performance.now() - started).toBeLessThan(1000);
  });

  it('normalises Windows line endings', () => {
    expect(parseMarkdown('a\r\nb\r\rc')).toEqual([
      {
        kind: 'paragraph',
        children: [
          { kind: 'text', text: 'a' },
          { kind: 'break' },
          { kind: 'text', text: 'b' },
        ],
      },
      { kind: 'paragraph', children: [{ kind: 'text', text: 'c' }] },
    ]);
  });

  describe('safeHref', () => {
    it('accepts absolute http, https and mailto addresses only', () => {
      expect(safeHref('https://kaval.ai')).toBe('https://kaval.ai/');
      expect(safeHref('HTTP://KAVAL.AI/x')).toBe('http://kaval.ai/x');
      expect(safeHref('mailto:a@b.org')).toBe('mailto:a@b.org');
      expect(safeHref('javascript:alert(1)')).toBeNull();
      expect(safeHref(' javascript:alert(1)')).toBeNull();
      expect(safeHref('JaVaScRiPt:alert(1)')).toBeNull();
      expect(safeHref('data:text/html,x')).toBeNull();
      expect(safeHref('file:///etc/passwd')).toBeNull();
      expect(safeHref('//evil.example')).toBeNull();
      expect(safeHref('/relative')).toBeNull();
      expect(safeHref('')).toBeNull();
    });
  });
});
