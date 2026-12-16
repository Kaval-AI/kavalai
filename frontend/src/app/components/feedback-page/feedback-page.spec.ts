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
import { HttpErrorResponse } from '@angular/common/http';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { NEVER, of, throwError } from 'rxjs';
import { Agent } from '../../models/agent';
import { FeedbackRecord } from '../../models/feedback';
import { AgentService } from '../../services/agent-service';
import { FeedbackService } from '../../services/feedback-service';
import { UserService } from '../../services/user-service';
import { makeFeedback, makeFeedbackSummary, settle, signedInAs } from '../../../testing';
import { FeedbackPage } from './feedback-page';

describe('FeedbackPage', () => {
  let fixture: ComponentFixture<FeedbackPage>;
  let el: HTMLElement;
  let agentService: jasmine.SpyObj<AgentService>;
  let feedbackService: jasmine.SpyObj<FeedbackService>;

  const agents: Agent[] = [
    { id: 'a1', name: 'pulse_answer' },
    { id: 'a2', name: 'pulse_report' },
  ];

  function page(items: FeedbackRecord[], total = items.length) {
    return of({ items, total_count: total });
  }

  function many(count: number, from = 0): FeedbackRecord[] {
    return Array.from({ length: count }, (_, i) => makeFeedback({ id: `f${from + i}` }));
  }

  function failure(status: number, detail: string) {
    return throwError(() => new HttpErrorResponse({ status, error: { detail } }));
  }

  async function render(project: string | null = 'p1'): Promise<void> {
    TestBed.overrideProvider(UserService, { useValue: signedInAs('viewer', { active_project_id: project as never }) });
    fixture = TestBed.createComponent(FeedbackPage);
    el = fixture.nativeElement;
    fixture.detectChanges();
    await settle(fixture);
  }

  function query<T extends Element = HTMLElement>(testId: string): T | null {
    return el.querySelector<T>(`[data-testid="${testId}"]`);
  }

  function all(testId: string): HTMLElement[] {
    return Array.from(el.querySelectorAll<HTMLElement>(`[data-testid="${testId}"]`));
  }

  function text(testId: string): string {
    return query(testId)?.textContent?.replace(/\s+/g, ' ').trim() ?? '';
  }

  function lastList() {
    const [projectId, filters, limit, offset] = feedbackService.list.calls.mostRecent().args;
    return { projectId, filters: filters!, limit, offset };
  }

  function change(testId: string, value: string | boolean): void {
    const control = query<HTMLInputElement | HTMLSelectElement>(testId)!;
    if (typeof value === 'boolean') {
      (control as HTMLInputElement).checked = value;
      control.dispatchEvent(new Event('change'));
    } else {
      control.value = value;
      control.dispatchEvent(new Event(control instanceof HTMLSelectElement ? 'change' : 'input'));
    }
  }

  beforeEach(async () => {
    agentService = jasmine.createSpyObj('AgentService', ['getAgentsByProject']);
    agentService.getAgentsByProject.and.returnValue(of(agents));
    feedbackService = jasmine.createSpyObj('FeedbackService', ['getSummary', 'list', 'attachmentUrl']);
    feedbackService.getSummary.and.returnValue(of(makeFeedbackSummary()));
    feedbackService.attachmentUrl.and.callFake((p, a) => `/api/projects/${p}/feedback/attachments/${a}`);

    await TestBed.configureTestingModule({
      imports: [FeedbackPage],
      providers: [
        provideRouter([]),
        { provide: AgentService, useValue: agentService },
        { provide: FeedbackService, useValue: feedbackService },
        { provide: UserService, useValue: signedInAs('viewer') },
      ],
    }).compileComponents();
  });

  it('opens with its page header', async () => {
    feedbackService.list.and.returnValue(page([]));
    await render();
    expect(el.querySelector('ui-page-header h1')!.textContent).toContain('Feedback');
    expect(el.querySelector('ui-page-header')!.textContent).toContain('Quality');
  });

  it('shows a loading state while the feedback is fetched', async () => {
    feedbackService.list.and.returnValue(NEVER);
    feedbackService.getSummary.and.returnValue(NEVER);
    await render();
    expect(query('loading')).not.toBeNull();
    expect(query('summary-loading')).not.toBeNull();
    expect(query('reports')).toBeNull();
  });

  it('asks for the last month of the active project, twenty at a time, figures included', async () => {
    feedbackService.list.and.returnValue(page([]));
    await render();
    const call = lastList();
    expect(call.projectId).toBe('p1');
    expect(call.limit).toBe(20);
    expect(call.offset).toBe(0);
    expect(call.filters.agentId).toBeUndefined();
    expect(call.filters.votes).toBeUndefined();
    expect(call.filters.hasComment).toBeUndefined();
    expect(call.filters.hasAttachments).toBeUndefined();
    expect(call.filters.search).toBeUndefined();
    const days = (new Date(call.filters.end!).getTime() - new Date(call.filters.start!).getTime()) / 86400000;
    expect(days).toBeGreaterThan(30);
    expect(days).toBeLessThan(31.1);
    const [projectId, range] = feedbackService.getSummary.calls.mostRecent().args;
    expect(projectId).toBe('p1');
    expect(range).toEqual({ agentId: undefined, start: call.filters.start, end: call.filters.end });
  });

  it('shows the server error with a Retry that loads again', async () => {
    feedbackService.list.and.returnValue(failure(500, 'Database unreachable'));
    await render();
    expect(text('error')).toContain('Database unreachable');

    feedbackService.list.and.returnValue(page([makeFeedback()]));
    query<HTMLButtonElement>('retry')!.click();
    await settle(fixture);
    expect(query('error')).toBeNull();
    expect(all('feedback-item').length).toBe(1);
  });

  it('names the next step when no feedback matches, and clears the filters', async () => {
    feedbackService.list.and.returnValue(page([]));
    await render();
    expect(text('empty')).toContain('No feedback matches');
    expect(text('empty')).toContain('Widen the dates or clear the filters');
    expect(text('empty')).toContain('POST /feedback');

    change('filter-vote', 'down');
    change('filter-comment', true);
    await settle(fixture);
    expect(lastList().filters.votes).toEqual(['down']);

    query<HTMLButtonElement>('clear-filters')!.click();
    await settle(fixture);
    const { filters } = lastList();
    expect(filters.votes).toBeUndefined();
    expect(filters.hasComment).toBeUndefined();
    expect(query<HTMLSelectElement>('filter-vote')!.value).toBe('');
  });

  it('shows the figures: votes, satisfaction, rated conversations and average rating', async () => {
    feedbackService.list.and.returnValue(page([]));
    feedbackService.getSummary.and.returnValue(
      of(
        makeFeedbackSummary({
          votes_up: 41,
          votes_down: 9,
          ratings: 1,
          rating_average: 4,
          sessions: { total: 200, rated: 30, positive: 25, negative: 4, mixed: 1 },
        })
      )
    );
    await render();
    expect(text('stat-up')).toContain('41');
    expect(text('stat-down')).toContain('9');
    expect(query('stat-down')!.querySelector('a')!.getAttribute('href')).toBe('/conversations?feedback=down');
    expect(text('stat-satisfaction')).toContain('82 %');
    expect(text('stat-satisfaction')).toContain('50 votes');
    expect(text('stat-rated')).toContain('30');
    expect(text('stat-rated')).toContain('of 200 conversations, 15 %');
    expect(text('stat-rating')).toContain('4.0 / 5');
    expect(text('stat-rating')).toContain('1 rating');
  });

  it('shows dashes when nothing was voted or rated', async () => {
    feedbackService.list.and.returnValue(page([]));
    feedbackService.getSummary.and.returnValue(
      of(
        makeFeedbackSummary({
          votes_up: 0,
          votes_down: 0,
          ratings: 0,
          rating_average: null,
          sessions: { total: 0, rated: 0, positive: 0, negative: 0, mixed: 0 },
        })
      )
    );
    await render();
    expect(text('stat-satisfaction')).toContain('—');
    expect(text('stat-rated')).toContain('of 0 conversations, —');
    expect(text('stat-rating')).toContain('—');
    expect(text('stat-rating')).toContain('0 ratings');
  });

  it('shows why the figures could not be loaded, keeps the list, and loads them again on Retry', async () => {
    feedbackService.list.and.returnValue(page([makeFeedback()]));
    feedbackService.getSummary.and.returnValue(failure(503, 'Database is not connected.'));
    await render();
    expect(text('summary-error')).toContain('Database is not connected.');
    expect(all('feedback-item').length).toBe(1);

    feedbackService.getSummary.and.returnValue(of(makeFeedbackSummary()));
    query<HTMLButtonElement>('summary-retry')!.click();
    await settle(fixture);
    expect(query('summary-error')).toBeNull();
    expect(text('stat-up')).toContain('3');
  });

  it('lists the reports newest first, as the server sends them', async () => {
    feedbackService.list.and.returnValue(
      page(
        [
          makeFeedback({ id: 'f1', comment: 'Latest' }),
          makeFeedback({ id: 'f2', vote: 'up', comment: 'Earlier', rating: 5 }),
        ],
        57
      )
    );
    await render();
    const items = all('feedback-item');
    expect(items.length).toBe(2);
    expect(items[0].textContent).toContain('Latest');
    expect(items[0].textContent).toContain('pulse_answer');
    expect(items[1].querySelector('[data-testid="feedback-rating"]')!.getAttribute('aria-label')).toBe('5 of 5 stars');
    expect(text('count')).toBe('2 of 57');
    expect(query('load-more')).not.toBeNull();
  });

  it('narrows the figures and the list by agent and dates', async () => {
    feedbackService.list.and.returnValue(page([makeFeedback()]));
    await render();
    feedbackService.getSummary.calls.reset();

    change('filter-agent', 'a2');
    await settle(fixture);
    expect(lastList().filters.agentId).toBe('a2');
    expect(feedbackService.getSummary.calls.mostRecent().args[1]!.agentId).toBe('a2');
    expect(text('agent-chip')).toContain('pulse_report');
    expect(query('feedback-agent')).toBeNull();

    const from = query<HTMLInputElement>('filter-from')!;
    from.value = '2026-01-01T00:00';
    from.dispatchEvent(new Event('input'));
    from.dispatchEvent(new Event('change'));
    await settle(fixture);
    expect(lastList().filters.start).toBe(new Date('2026-01-01T00:00').toISOString());

    const to = query<HTMLInputElement>('filter-to')!;
    to.value = '';
    to.dispatchEvent(new Event('input'));
    to.dispatchEvent(new Event('change'));
    await settle(fixture);
    expect(lastList().filters.end).toBeUndefined();
    expect(feedbackService.getSummary.calls.mostRecent().args[1]!.end).toBeUndefined();
  });

  it('narrows only the list by vote, comment, screenshot and text', async () => {
    feedbackService.list.and.returnValue(page([]));
    await render();
    feedbackService.getSummary.calls.reset();

    change('filter-vote', 'up');
    await settle(fixture);
    expect(lastList().filters.votes).toEqual(['up']);

    change('filter-comment', true);
    await settle(fixture);
    expect(lastList().filters.hasComment).toBeTrue();

    change('filter-screenshot', true);
    await settle(fixture);
    expect(lastList().filters.hasAttachments).toBeTrue();

    const search = query<HTMLInputElement>('filter-search')!;
    search.value = '  opening hours ';
    search.dispatchEvent(new Event('input'));
    search.dispatchEvent(new KeyboardEvent('keyup', { key: 'Enter' }));
    await settle(fixture);
    expect(lastList().filters.search).toBe('opening hours');

    query<HTMLButtonElement>('apply')!.click();
    await settle(fixture);
    expect(lastList().filters.search).toBe('opening hours');
    expect(feedbackService.getSummary).not.toHaveBeenCalled();
  });

  it('loads more reports, and retries a failed page', async () => {
    feedbackService.list.and.returnValue(page(many(20), 25));
    await render();
    expect(all('feedback-item').length).toBe(20);

    feedbackService.list.and.returnValue(failure(502, 'Bad gateway'));
    query<HTMLButtonElement>('load-more')!.click();
    await settle(fixture);
    expect(lastList().offset).toBe(20);
    expect(text('error')).toContain('Bad gateway');
    expect(all('feedback-item').length).toBe(20);

    feedbackService.list.and.returnValue(page(many(5, 20), 25));
    query<HTMLButtonElement>('retry')!.click();
    await settle(fixture);
    expect(lastList().offset).toBe(20);
    expect(all('feedback-item').length).toBe(25);
    expect(text('count')).toBe('25 of 25');
    expect(query('load-more')).toBeNull();
  });

  it('holds a busy Load more button while the next page loads', async () => {
    feedbackService.list.and.returnValue(page(many(20), 45));
    await render();
    feedbackService.list.and.returnValue(NEVER);
    query<HTMLButtonElement>('load-more')!.click();
    await settle(fixture);
    const button = query<HTMLButtonElement>('load-more')!;
    expect(button.disabled).toBeTrue();
    expect(button.querySelector('ui-spinner')).not.toBeNull();

    feedbackService.list.calls.reset();
    fixture.componentInstance.loadMore();
    expect(feedbackService.list).not.toHaveBeenCalled();
  });

  it('warns when the agents cannot be loaded, with a Retry', async () => {
    agentService.getAgentsByProject.and.returnValue(throwError(() => new Error('offline')));
    feedbackService.list.and.returnValue(page([]));
    await render();
    expect(text('agents-error')).toContain('offline');

    agentService.getAgentsByProject.and.returnValue(of(agents));
    query('agents-error')!.querySelector<HTMLButtonElement>('button')!.click();
    await settle(fixture);
    expect(query('agents-error')).toBeNull();
  });

  it('asks for a project when none is active, and loads nothing', async () => {
    feedbackService.list.and.returnValue(page([]));
    await render(null);
    expect(query('no-project')).not.toBeNull();
    expect(query('filters')).toBeNull();
    fixture.componentInstance.load();
    fixture.componentInstance.loadSummary();
    fixture.componentInstance.loadAgents();
    expect(feedbackService.list).not.toHaveBeenCalled();
    expect(feedbackService.getSummary).not.toHaveBeenCalled();
    expect(agentService.getAgentsByProject).not.toHaveBeenCalled();
  });
});
