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
import { provideHttpClient } from '@angular/common/http';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { FeedbackRecord } from '../../models/feedback';
import { makeFeedback, settle } from '../../../testing';
import { FeedbackItem } from './feedback-item';

describe('FeedbackItem', () => {
  let fixture: ComponentFixture<FeedbackItem>;
  let el: HTMLElement;

  async function render(feedback: FeedbackRecord, inputs: Record<string, unknown> = {}): Promise<void> {
    fixture = TestBed.createComponent(FeedbackItem);
    fixture.componentRef.setInput('feedback', feedback);
    fixture.componentRef.setInput('projectId', 'p1');
    for (const [name, value] of Object.entries(inputs)) fixture.componentRef.setInput(name, value);
    el = fixture.nativeElement;
    fixture.detectChanges();
    await settle(fixture);
  }

  function query<T extends Element = HTMLElement>(testId: string): T | null {
    return el.querySelector<T>(`[data-testid="${testId}"]`);
  }

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [FeedbackItem],
      providers: [provideRouter([]), provideHttpClient()],
    }).compileComponents();
  });

  it('shows a down vote, when and where it came from, and the comment as markdown', async () => {
    await render(makeFeedback({ author: 'ada@example.com' }));
    const vote = query('feedback-vote')!;
    expect(vote.classList).toContain('fa-thumbs-down');
    expect(vote.getAttribute('aria-label')).toBe('Thumbs down');
    expect(query('feedback-item')!.classList).toContain('down');
    expect(query('feedback-when')!.getAttribute('datetime')).toBe('2026-11-24T10:00:00Z');
    expect(query('feedback-agent')!.textContent).toContain('pulse_answer');
    expect(query('feedback-source')!.textContent).toContain('widget');
    expect(query('feedback-author')!.textContent).toContain('by ada@example.com');
    expect(query('feedback-comment')!.querySelector('strong')!.textContent).toBe('wrong');
    expect(query('feedback-rating')).toBeNull();
    expect(query('feedback-tags')).toBeNull();
    expect(query('feedback-correction')).toBeNull();
    expect(query('feedback-attachment')).toBeNull();
    expect(el.querySelector('ui-badge')).toBeNull();
  });

  it('shows an up vote, the stars, the tags, the correction and an eval marker', async () => {
    await render(
      makeFeedback({
        vote: 'up',
        rating: 4,
        tags: ['tone', 'helpful'],
        correction: 'It is *42*.',
        external_id: 'eval:suite:case',
        source: null,
        comment: null,
      })
    );
    expect(query('feedback-vote')!.classList).toContain('fa-thumbs-up');
    expect(query('feedback-item')!.classList).not.toContain('down');
    const rating = query('feedback-rating')!;
    expect(rating.getAttribute('aria-label')).toBe('4 of 5 stars');
    expect(rating.querySelectorAll('.fa-solid.fa-star').length).toBe(4);
    expect(rating.querySelectorAll('.fa-regular.fa-star').length).toBe(1);
    expect(Array.from(query('feedback-tags')!.querySelectorAll('ui-badge')).map((b) => b.textContent!.trim())).toEqual([
      'tone',
      'helpful',
    ]);
    const correction = query('feedback-correction')!;
    expect(correction.textContent).toContain('Correction');
    expect(correction.querySelector('em')!.textContent).toBe('42');
    expect(el.textContent).toContain('eval');
    expect(query('feedback-source')).toBeNull();
    expect(query('feedback-comment')).toBeNull();
  });

  it('shows no vote icon for a report without a vote, and leaves the agent out when asked', async () => {
    await render(makeFeedback({ vote: null }), { agent: false });
    expect(query('feedback-vote')).toBeNull();
    expect(query('feedback-agent')).toBeNull();
  });

  it('links to the conversation and names the run, or the whole conversation', async () => {
    await render(makeFeedback({ session_id: 's1', run_id: 'run-1234567890' }));
    expect(query<HTMLAnchorElement>('feedback-conversation')!.getAttribute('href')).toBe('/conversations/s1');
    const run = query('feedback-run')!;
    expect(run.textContent).toContain('run-1234');
    expect(run.querySelector('.mono')!.getAttribute('title')).toBe('run-1234567890');

    await render(makeFeedback({ run_id: null }));
    expect(query('feedback-run')!.textContent).toContain('on the whole conversation');

    await render(makeFeedback(), { conversationLink: false });
    expect(query('feedback-conversation')).toBeNull();
  });

  it('shows screenshots as lazy thumbnails that open full size', async () => {
    await render(
      makeFeedback({
        attachments: [
          { id: 'att-1', media_type: 'image/png', name: 'wrong total.png', size_bytes: 1200 },
          { id: 'att-2', media_type: 'image/jpeg', name: null, size_bytes: 900 },
        ],
      })
    );
    const thumbs = Array.from(el.querySelectorAll<HTMLButtonElement>('[data-testid="feedback-attachment"]'));
    expect(thumbs.length).toBe(2);
    const img = thumbs[0].querySelector('img')!;
    expect(img.getAttribute('src')).toBe('/api/projects/p1/feedback/attachments/att-1');
    expect(img.getAttribute('loading')).toBe('lazy');
    expect(img.getAttribute('alt')).toBe('wrong total.png');
    expect(thumbs[1].querySelector('img')!.getAttribute('alt')).toBe('Screenshot');
    expect(thumbs[1].getAttribute('aria-label')).toBe('Show Screenshot full size');

    thumbs[1].click();
    await settle(fixture);
    const dialog = el.querySelector<HTMLDialogElement>('dialog')!;
    expect(dialog.open).toBeTrue();
    expect(dialog.querySelector('.ui-dialog-title')!.textContent).toContain('Screenshot');
    expect(query('attachment-full')!.getAttribute('src')).toBe('/api/projects/p1/feedback/attachments/att-2');

    query<HTMLButtonElement>('close-attachment')!.click();
    await settle(fixture);
    expect(dialog.open).toBeFalse();
    expect(query('attachment-full')).toBeNull();
  });

  it('closes the full-size view when it is dismissed', async () => {
    await render(makeFeedback({ attachments: [{ id: 'att-1', media_type: 'image/png', name: 'a.png', size_bytes: 1 }] }));
    query<HTMLButtonElement>('feedback-attachment')!.click();
    await settle(fixture);
    const dialog = el.querySelector<HTMLDialogElement>('dialog')!;
    // The browser fires the close event from a task of its own, after the close itself.
    const closed = new Promise((resolve) => dialog.addEventListener('close', resolve, { once: true }));
    dialog.close();
    await closed;
    await settle(fixture);
    expect(query('attachment-full')).toBeNull();
  });
});
