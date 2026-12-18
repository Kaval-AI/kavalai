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
import { HttpErrorResponse } from '@angular/common/http';
import { ActivatedRoute, Params, Router, provideRouter } from '@angular/router';
import { BehaviorSubject, NEVER, of, throwError } from 'rxjs';
import { ConversationsPage, parseAnalysedParam, parseFeedbackParam, parseListParam, SENTIMENT_OPTIONS } from './conversations-page';
import { AgentService } from '../../services/agent-service';
import { UserService } from '../../services/user-service';
import { SessionSummary } from '../../models/session';
import { Agent } from '../../models/agent';
import { makeAssessment, makeSession, settle, signedInAs } from '../../../testing';

/** The address with none of the panel's conditions. */
const NO_QUERY = { feedback: null, sentiment: null, outcome: null, issue: null, analysed: null, cached: null };

describe('ConversationsPage', () => {
  let fixture: ComponentFixture<ConversationsPage>;
  let el: HTMLElement;
  let agentService: jasmine.SpyObj<AgentService>;
  let userService: jasmine.SpyObj<UserService>;
  let queryParams: BehaviorSubject<Params>;

  const agents: Agent[] = [
    { id: 'a1', name: 'pulse_answer' },
    { id: 'a2', name: 'pulse_report' },
  ];

  function page(sessions: SessionSummary[], total = sessions.length) {
    return of({ sessions, total_count: total });
  }

  function many(count: number, from = 0): SessionSummary[] {
    return Array.from({ length: count }, (_, i) => makeSession({ session_id: `s${from + i}` }));
  }

  async function render(): Promise<void> {
    fixture = TestBed.createComponent(ConversationsPage);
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

  /** The arguments of the last `getSessions` call, by name. */
  function lastCall() {
    const [projectId, agentId, search, start, end, limit, offset, externalId, filters] =
      agentService.getSessions.calls.mostRecent().args;
    return { projectId, agentId, search, start, end, limit, offset, externalId, filters };
  }

  beforeEach(async () => {
    agentService = jasmine.createSpyObj('AgentService', ['getAgentsByProject', 'getSessions']);
    agentService.getAgentsByProject.and.returnValue(of(agents));
    userService = signedInAs('owner');
    queryParams = new BehaviorSubject<Params>({});

    await TestBed.configureTestingModule({
      imports: [ConversationsPage],
      providers: [
        provideRouter([]),
        { provide: AgentService, useValue: agentService },
        { provide: UserService, useValue: userService },
        { provide: ActivatedRoute, useValue: { queryParams } },
      ],
    }).compileComponents();
  });

  it('opens with its page header', async () => {
    agentService.getSessions.and.returnValue(page([]));
    await render();
    expect(el.querySelector('ui-page-header h1')!.textContent).toContain('Conversations');
  });

  it('shows a loading state while the sessions are fetched', async () => {
    agentService.getSessions.and.returnValue(NEVER);
    await render();
    expect(query('loading')).not.toBeNull();
    expect(query('sessions-table')).toBeNull();
  });

  it('asks for the last week of the active project, twenty at a time', async () => {
    agentService.getSessions.and.returnValue(page([]));
    await render();
    const call = lastCall();
    expect(agentService.getAgentsByProject).toHaveBeenCalledWith('p1');
    expect(call.projectId).toBe('p1');
    expect(call.agentId).toBeUndefined();
    expect(call.search).toBeUndefined();
    expect(call.externalId).toBeUndefined();
    expect(call.filters).toEqual({});
    expect(call.limit).toBe(20);
    expect(call.offset).toBe(0);
    const days = (new Date(call.end!).getTime() - new Date(call.start!).getTime()) / 86400000;
    expect(days).toBeGreaterThan(7);
    expect(days).toBeLessThan(8.1);
  });

  it('shows the server error with a Retry that loads again', async () => {
    agentService.getSessions.and.returnValue(
      throwError(() => new HttpErrorResponse({ status: 500, error: { detail: 'Database unreachable' } }))
    );
    await render();
    expect(query('error')!.textContent).toContain('Database unreachable');
    expect(query('sessions-table')).toBeNull();

    agentService.getSessions.and.returnValue(page([makeSession()]));
    query<HTMLButtonElement>('retry')!.click();
    await settle(fixture);
    expect(query('error')).toBeNull();
    expect(all('session-row').length).toBe(1);
  });

  it('names the next step when no conversation matches, and clears the filters', async () => {
    queryParams.next({ agentId: 'a1', externalId: 'eval:suite:' });
    agentService.getSessions.and.returnValue(page([]));
    await render();
    expect(query('empty')!.textContent).toContain('No conversations match');
    expect(lastCall().agentId).toBe('a1');

    query<HTMLButtonElement>('clear-filters')!.click();
    await settle(fixture);
    const call = lastCall();
    expect(call.agentId).toBeUndefined();
    expect(call.externalId).toBeUndefined();
    expect(call.search).toBeUndefined();
  });

  it('lists the sessions with their counts, eval marker and errors', async () => {
    agentService.getSessions.and.returnValue(
      page(
        [
          makeSession({ session_id: 's1', errors_count: 0, first_message: 'Hello there' }),
          makeSession({ session_id: 's2', errors_count: 3, external_id: 'eval:suite:tag:case', first_message: null }),
        ],
        57
      )
    );
    await render();
    const rows = all('session-row');
    expect(rows.length).toBe(2);
    expect(rows[0].textContent).toContain('pulse_answer');
    expect(rows[0].textContent).toContain('Hello there');
    expect(rows[0].querySelector('[data-testid="errors-badge"]')).toBeNull();
    expect(rows[0].querySelector('ui-badge')).toBeNull();
    expect(rows[1].querySelector('[data-testid="errors-badge"]')!.textContent).toContain('3');
    expect(rows[1].textContent).toContain('eval');
    expect(rows[1].textContent).toContain('—');
    expect(query('count')!.textContent).toContain('2 of 57');
    expect(query('load-more')).toBeNull();
  });

  it('shows each session by its short id, with its first and last message', async () => {
    agentService.getSessions.and.returnValue(
      page([
        makeSession({
          session_id: 'abcdef1234567890',
          first_message: 'How many claims?',
          last_message: '{"cards": []}',
        }),
        makeSession({ session_id: 's2', first_message: null, last_message: null }),
      ])
    );
    await render();
    const [first, second] = all('session-row');
    const id = first.querySelector<HTMLElement>('[data-testid="session-id"]')!;
    expect(id.textContent!.trim()).toBe('abcdef12');
    expect(id.title).toBe('abcdef1234567890');
    expect(first.textContent).toContain('How many claims?');
    expect(first.querySelector('[data-testid="last-message"]')!.textContent).toContain('{"cards": []}');
    expect(second.querySelector('[data-testid="last-message"]')!.textContent!.trim()).toBe('—');
  });

  it('opens the conversation of a row, by click or Enter', async () => {
    agentService.getSessions.and.returnValue(page([makeSession({ session_id: 's1' }), makeSession({ session_id: 's2' })]));
    await render();
    const navigate = spyOn(TestBed.inject(Router), 'navigate').and.resolveTo(true);

    all('session-row')[0].click();
    expect(navigate).toHaveBeenCalledWith(['/conversations', 's1']);

    all('session-row')[1].dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }));
    expect(navigate).toHaveBeenCalledWith(['/conversations', 's2']);
  });

  it('copies a session id without opening the conversation', async () => {
    agentService.getSessions.and.returnValue(page([makeSession({ session_id: 'abcdef1234567890' })]));
    await render();
    const navigate = spyOn(TestBed.inject(Router), 'navigate').and.resolveTo(true);
    const writeText = spyOn(navigator.clipboard, 'writeText').and.resolveTo();

    all('session-row')[0].querySelector<HTMLButtonElement>('ui-copy-button button')!.click();
    await settle(fixture);
    expect(writeText).toHaveBeenCalledWith('abcdef1234567890');

    all('session-row')[0]
      .querySelector('.copy')!
      .dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    expect(navigate).not.toHaveBeenCalled();
  });

  it('narrows the list by agent, message text and external id', async () => {
    agentService.getSessions.and.returnValue(page([]));
    await render();

    const select = query<HTMLSelectElement>('filter-agent')!;
    expect(Array.from(select.options).map((o) => o.textContent!.trim())).toEqual([
      'All agents',
      'pulse_answer',
      'pulse_report',
    ]);
    select.value = select.options[2].value;
    select.dispatchEvent(new Event('change'));
    await settle(fixture);
    expect(lastCall().agentId).toBe('a2');
    expect(query('agent-chip')!.textContent).toContain('pulse_report');

    const search = query<HTMLInputElement>('filter-search')!;
    search.value = '  claims  ';
    search.dispatchEvent(new Event('input'));
    search.dispatchEvent(new KeyboardEvent('keyup', { key: 'Enter' }));
    await settle(fixture);
    expect(lastCall().search).toBe('claims');

    const external = query<HTMLInputElement>('filter-external')!;
    external.value = 'eval:suite:';
    external.dispatchEvent(new Event('input'));
    query<HTMLButtonElement>('apply')!.click();
    await settle(fixture);
    expect(lastCall().externalId).toBe('eval:suite:');
  });

  it('applies a changed date range', async () => {
    agentService.getSessions.and.returnValue(page([]));
    await render();
    const from = el.querySelector<HTMLInputElement>('#filter-from')!;
    from.value = '2026-01-01T00:00';
    from.dispatchEvent(new Event('input'));
    from.dispatchEvent(new Event('change'));
    await settle(fixture);
    expect(lastCall().start).toBe(new Date('2026-01-01T00:00').toISOString());

    const to = el.querySelector<HTMLInputElement>('#filter-to')!;
    to.value = '';
    to.dispatchEvent(new Event('input'));
    to.dispatchEvent(new Event('change'));
    await settle(fixture);
    expect(lastCall().end).toBeUndefined();
  });

  it('loads more sessions after a full page, and retries a failed page', async () => {
    agentService.getSessions.and.returnValue(page(many(20), 45));
    await render();
    expect(all('session-row').length).toBe(20);

    agentService.getSessions.and.returnValue(
      throwError(() => new HttpErrorResponse({ status: 502, error: { detail: 'Bad gateway' } }))
    );
    query<HTMLButtonElement>('load-more')!.click();
    await settle(fixture);
    expect(lastCall().offset).toBe(20);
    expect(query('error')!.textContent).toContain('Bad gateway');
    expect(all('session-row').length).toBe(20);

    agentService.getSessions.and.returnValue(page(many(5, 20), 45));
    query<HTMLButtonElement>('retry')!.click();
    await settle(fixture);
    expect(lastCall().offset).toBe(20);
    expect(all('session-row').length).toBe(25);
    expect(query('count')!.textContent).toContain('25 of 45');
    expect(query('load-more')).toBeNull();
  });

  it('holds a busy Load more button while the next page loads', async () => {
    agentService.getSessions.and.returnValue(page(many(20), 45));
    await render();
    agentService.getSessions.and.returnValue(NEVER);
    query<HTMLButtonElement>('load-more')!.click();
    await settle(fixture);
    const button = query<HTMLButtonElement>('load-more')!;
    expect(button.disabled).toBeTrue();
    expect(button.querySelector('ui-spinner')).not.toBeNull();

    agentService.getSessions.calls.reset();
    fixture.componentInstance.loadMore();
    expect(agentService.getSessions).not.toHaveBeenCalled();
  });

  it('warns when the agents cannot be loaded, with a Retry', async () => {
    agentService.getAgentsByProject.and.returnValue(throwError(() => new Error('offline')));
    agentService.getSessions.and.returnValue(page([]));
    await render();
    expect(query('agents-error')!.textContent).toContain('offline');

    agentService.getAgentsByProject.and.returnValue(of(agents));
    query('agents-error')!.querySelector<HTMLButtonElement>('button')!.click();
    await settle(fixture);
    expect(query('agents-error')).toBeNull();
  });

  it('asks for a project when none is active, and loads nothing', async () => {
    userService = signedInAs('owner', { active_project_id: null as never });
    TestBed.overrideProvider(UserService, { useValue: userService });
    agentService.getSessions.and.returnValue(page([]));
    await render();
    expect(query('no-project')).not.toBeNull();
    expect(query('filters')).toBeNull();
    expect(agentService.getSessions).not.toHaveBeenCalled();
    fixture.componentInstance.load();
    fixture.componentInstance.loadAgents();
    expect(agentService.getSessions).not.toHaveBeenCalled();
    expect(agentService.getAgentsByProject).not.toHaveBeenCalled();
  });

  it('shows the feedback of each session: its votes, other feedback, or a dash', async () => {
    agentService.getSessions.and.returnValue(
      page([
        makeSession({ session_id: 's1', votes_up: 2, votes_down: 1, feedback_count: 3 }),
        makeSession({ session_id: 's2', votes_up: 0, votes_down: 4, feedback_count: 4 }),
        makeSession({ session_id: 's3', feedback_count: 1 }),
        makeSession({ session_id: 's4' }),
      ])
    );
    await render();
    const cells = all('feedback-cell');
    expect(Array.from(cells[0].querySelectorAll('[role="img"]')).map((e) => e.getAttribute('aria-label'))).toEqual([
      '2 thumbs up',
      '1 thumbs down',
    ]);
    expect(cells[0].querySelector('.fa-thumbs-up')).not.toBeNull();
    expect(cells[1].querySelector('.fa-thumbs-up')).toBeNull();
    expect(cells[1].textContent).toContain('4');
    expect(cells[2].querySelector('[role="img"]')!.getAttribute('aria-label')).toBe('1 feedback without a vote');
    expect(cells[3].textContent!.trim()).toBe('—');
  });

  describe('More filters', () => {
    let navigate: jasmine.Spy;

    beforeEach(() => {
      agentService.getSessions.and.returnValue(page([]));
    });

    async function open(): Promise<void> {
      navigate = spyOn(TestBed.inject(Router), 'navigate').and.resolveTo(true);
      query<HTMLButtonElement>('more-filters')!.click();
      await settle(fixture);
    }

    function check(value: string, checked = true): void {
      tick(`feedback-${value}`, checked);
    }

    /** Check or uncheck the checkbox or radio button `testId`. */
    function tick(testId: string, checked = true): void {
      const box = query<HTMLInputElement>(testId)!;
      box.checked = checked;
      box.dispatchEvent(new Event('change'));
    }

    function chips(): string[] {
      return all('filter-chip').map((c) => c.textContent!.replace(/\s+/g, ' ').trim());
    }

    it('opens a panel with the Feedback conditions', async () => {
      await render();
      const button = query<HTMLButtonElement>('more-filters')!;
      expect(button.getAttribute('aria-controls')).toBe('more-filters-panel');
      expect(button.getAttribute('aria-expanded')).toBe('false');
      expect(query('more-filters-panel')).toBeNull();
      expect(query('more-filters-count')).toBeNull();

      await open();
      expect(button.getAttribute('aria-expanded')).toBe('true');
      // The panel is part of the page, under the toolbar — not a sheet over it.
      const panel = query('more-filters-panel')!;
      expect(panel.closest('ui-toolbar')).toBeNull();
      expect(el.querySelector('ui-menu')).toBeNull();
      const group = query('feedback-filters')!;
      expect(group.querySelector('legend')!.textContent).toBe('Feedback');
      expect(Array.from(group.querySelectorAll('label')).map((l) => l.textContent!.trim())).toEqual([
        'Thumbs up',
        'Thumbs down',
        'Any feedback',
        'No feedback',
        'With comment',
        'With screenshot',
      ]);

      button.click();
      await settle(fixture);
      expect(query('more-filters-panel')).toBeNull();
    });

    it('applies a checked condition, writes it to the address and shows it as a chip', async () => {
      await render();
      await open();
      check('down');
      await settle(fixture);
      expect(lastCall().filters).toEqual({ feedback: ['down'] });
      expect(lastCall().offset).toBe(0);
      expect(navigate.calls.mostRecent().args[1]!.queryParams).toEqual({ ...NO_QUERY, feedback: 'down' });
      expect(navigate.calls.mostRecent().args[1]!.replaceUrl).toBeTrue();

      check('up');
      await settle(fixture);
      expect(lastCall().filters).toEqual({ feedback: ['up', 'down'] });
      expect(navigate.calls.mostRecent().args[1]!.queryParams).toEqual({ ...NO_QUERY, feedback: 'up,down' });

      expect(query('more-filters-count')!.textContent!.trim()).toBe('2');
      expect(query('more-filters')!.getAttribute('aria-label')).toBe('More filters, 2 active');
      expect(all('filter-chip').map((c) => c.textContent!.replace(/\s+/g, ' ').trim())).toEqual([
        'Feedback Thumbs up',
        'Feedback Thumbs down',
      ]);

      check('up', false);
      await settle(fixture);
      expect(lastCall().filters).toEqual({ feedback: ['down'] });
    });

    it('removes a condition with its chip', async () => {
      queryParams.next({ feedback: 'down,none' });
      await render();
      navigate = spyOn(TestBed.inject(Router), 'navigate').and.resolveTo(true);
      const remove = all('remove-filter');
      expect(remove[0].getAttribute('aria-label')).toBe('Remove the filter Feedback: Thumbs down');
      remove[0].click();
      await settle(fixture);
      expect(lastCall().filters).toEqual({ feedback: ['none'] });
      expect(navigate.calls.mostRecent().args[1]!.queryParams).toEqual({ ...NO_QUERY, feedback: 'none' });

      all('remove-filter')[0].click();
      await settle(fixture);
      expect(lastCall().filters).toEqual({});
      expect(navigate.calls.mostRecent().args[1]!.queryParams).toEqual({ ...NO_QUERY, feedback: null });
      expect(query('active-filters')).toBeNull();
    });

    it('reads the conditions from the address, and follows it when it changes', async () => {
      queryParams.next({ feedback: 'none,up,bogus,up' });
      await render();
      expect(lastCall().filters).toEqual({ feedback: ['up', 'none'] });
      expect(agentService.getSessions).toHaveBeenCalledTimes(1);

      queryParams.next({ feedback: 'up,none' });
      await settle(fixture);
      expect(agentService.getSessions).toHaveBeenCalledTimes(1);

      queryParams.next({ feedback: 'attachment' });
      await settle(fixture);
      expect(agentService.getSessions).toHaveBeenCalledTimes(2);
      expect(lastCall().filters).toEqual({ feedback: ['attachment'] });
      await open();
      expect(query<HTMLInputElement>('feedback-attachment')!.checked).toBeTrue();
      expect(query<HTMLInputElement>('feedback-up')!.checked).toBeFalse();
    });

    it('clears the panel with its Clear button', async () => {
      queryParams.next({ feedback: 'comment' });
      await render();
      await open();
      query<HTMLButtonElement>('clear-more-filters')!.click();
      await settle(fixture);
      expect(lastCall().filters).toEqual({});
      expect(query<HTMLButtonElement>('clear-more-filters')!.disabled).toBeTrue();
    });

    it('clears the conditions with the other filters', async () => {
      queryParams.next({ feedback: 'down' });
      await render();
      navigate = spyOn(TestBed.inject(Router), 'navigate').and.resolveTo(true);
      query<HTMLButtonElement>('clear-filters')!.click();
      await settle(fixture);
      expect(lastCall().filters).toEqual({});
      expect(navigate.calls.mostRecent().args[1]!.queryParams).toEqual({ ...NO_QUERY, feedback: null });
    });

    it('reads a query value in the panel order, dropping what it does not know', () => {
      expect(parseFeedbackParam('attachment, down,x')).toEqual(['down', 'attachment']);
      expect(parseFeedbackParam(undefined)).toEqual([]);
      expect(parseFeedbackParam('')).toEqual([]);
    });

    it('offers the Sentiment group beside the Feedback one', async () => {
      await render();
      await open();
      const group = query('sentiment-filters')!;
      expect(group.getAttribute('aria-label')).toBe('Sentiment analysis');
      const lists = Array.from(group.querySelectorAll('fieldset')).map((g) => [
        g.querySelector('legend')!.textContent,
        ...Array.from(g.querySelectorAll('label')).map((l) => l.textContent!.trim()),
      ]);
      expect(lists).toEqual([
        ['Sentiment', 'Positive', 'Neutral', 'Negative', 'Mixed'],
        ['Outcome', 'Resolved', 'Partially resolved', 'Unresolved', 'Abandoned', 'Unclear'],
        [
          'Issue',
          'Wrong answer',
          'Incomplete',
          'Misunderstood',
          'Refused',
          'Tone',
          'Error',
          'Frustration',
          'Other',
        ],
        ['Analysed', 'Any', 'Analysed', 'Not analysed'],
      ]);
      expect(query<HTMLInputElement>('analysed-any')!.checked).toBeTrue();
    });

    it('combines a sentiment, an outcome and an issue, in the address and as chips', async () => {
      await render();
      await open();
      tick('sentiment-negative');
      tick('outcome-unresolved');
      tick('issue-wrong_answer');
      tick('feedback-down');
      await settle(fixture);
      expect(lastCall().filters).toEqual({
        feedback: ['down'],
        sentiment: ['negative'],
        outcome: ['unresolved'],
        issue: ['wrong_answer'],
      });
      expect(navigate.calls.mostRecent().args[1]!.queryParams).toEqual({
        ...NO_QUERY,
        feedback: 'down',
        sentiment: 'negative',
        outcome: 'unresolved',
        issue: 'wrong_answer',
      });
      expect(query('more-filters-count')!.textContent!.trim()).toBe('4');
      expect(chips()).toEqual(['Feedback Thumbs down', 'Sentiment Negative', 'Outcome Unresolved', 'Issue Wrong answer']);
      expect(all('remove-filter')[3].getAttribute('aria-label')).toBe('Remove the filter Issue: Wrong answer');
    });

    it('lets "Not analysed" and a sentiment, outcome or issue exclude each other', async () => {
      queryParams.next({ sentiment: 'negative', issue: 'tone', feedback: 'down' });
      await render();
      await open();
      tick('analysed-no');
      await settle(fixture);
      expect(lastCall().filters).toEqual({ feedback: ['down'], analysed: false });
      expect(navigate.calls.mostRecent().args[1]!.queryParams).toEqual({ ...NO_QUERY, feedback: 'down', analysed: 'false' });
      expect(query<HTMLInputElement>('sentiment-negative')!.checked).toBeFalse();
      expect(chips()).toEqual(['Feedback Thumbs down', 'Sentiment Not analysed']);

      tick('outcome-abandoned');
      await settle(fixture);
      expect(lastCall().filters).toEqual({ feedback: ['down'], outcome: ['abandoned'] });
      expect(query<HTMLInputElement>('analysed-any')!.checked).toBeTrue();
    });

    it('keeps "Analysed" with a sentiment, and goes back to either', async () => {
      await render();
      await open();
      tick('analysed-yes');
      tick('sentiment-mixed');
      await settle(fixture);
      expect(lastCall().filters).toEqual({ sentiment: ['mixed'], analysed: true });
      expect(chips()).toEqual(['Sentiment Mixed', 'Sentiment Analysed']);

      tick('analysed-any');
      await settle(fixture);
      expect(lastCall().filters).toEqual({ sentiment: ['mixed'] });
    });

    it('reads the Sentiment conditions from the address, and removes one with its chip', async () => {
      queryParams.next({ sentiment: 'mixed,bogus', outcome: 'resolved', analysed: 'true' });
      await render();
      expect(lastCall().filters).toEqual({ sentiment: ['mixed'], outcome: ['resolved'], analysed: true });
      navigate = spyOn(TestBed.inject(Router), 'navigate').and.resolveTo(true);
      all('remove-filter')[2].click();
      await settle(fixture);
      expect(lastCall().filters).toEqual({ sentiment: ['mixed'], outcome: ['resolved'] });
      expect(navigate.calls.mostRecent().args[1]!.queryParams).toEqual({ ...NO_QUERY, sentiment: 'mixed', outcome: 'resolved' });
    });

    it('clears the Sentiment conditions with the panel and with the other filters', async () => {
      queryParams.next({ issue: 'refused', analysed: 'true' });
      await render();
      await open();
      query<HTMLButtonElement>('clear-more-filters')!.click();
      await settle(fixture);
      expect(lastCall().filters).toEqual({});

      queryParams.next({ analysed: 'false' });
      await settle(fixture);
      expect(lastCall().filters).toEqual({ analysed: false });
      query<HTMLButtonElement>('clear-filters')!.click();
      await settle(fixture);
      expect(lastCall().filters).toEqual({});
      expect(navigate.calls.mostRecent().args[1]!.queryParams).toEqual(NO_QUERY);
    });

    it("shows the server's refusal of too broad a filter", async () => {
      agentService.getSessions.and.returnValue(
        throwError(
          () =>
            new HttpErrorResponse({
              status: 400,
              error: { detail: 'The filter matches more than 10000 analysed conversations; narrow the dates.' },
            })
        )
      );
      queryParams.next({ sentiment: 'positive' });
      await render();
      expect(query('error')!.textContent).toContain('narrow the dates');
    });

    it('narrows the list to conversations served from the answer cache, or never', async () => {
      await render();
      await open();
      tick('cached-yes');
      await settle(fixture);
      expect(lastCall().filters).toEqual({ cached: true });
      expect(navigate.calls.mostRecent().args[1]!.queryParams).toEqual({ ...NO_QUERY, cached: 'true' });
      expect(chips()).toEqual(['Cache Served from cache']);

      tick('cached-no');
      await settle(fixture);
      expect(lastCall().filters).toEqual({ cached: false });
      expect(chips()).toEqual(['Cache Never from cache']);

      query<HTMLButtonElement>('remove-filter')!.click();
      await settle(fixture);
      expect(lastCall().filters).toEqual({});
      expect(query<HTMLInputElement>('cached-any')!.checked).toBeTrue();
    });

    it('reads the cache filter from the address', async () => {
      queryParams.next({ cached: 'true' });
      await render();
      expect(lastCall().filters).toEqual({ cached: true });
    });

    it('reads list and analysed values, dropping what it does not know', () => {
      expect(parseListParam('mixed, negative,x', SENTIMENT_OPTIONS)).toEqual(['negative', 'mixed']);
      expect(parseAnalysedParam('true')).toBeTrue();
      expect(parseAnalysedParam('false')).toBeFalse();
      expect(parseAnalysedParam('yes')).toBeNull();
      expect(parseAnalysedParam(undefined)).toBeNull();
    });
  });

  it('shows how many runs of a session were served from the answer cache', async () => {
    agentService.getSessions.and.returnValue(
      page([makeSession({ session_id: 's1', runs_count: 3, cached_runs_count: 2 }), makeSession({ session_id: 's2' })])
    );
    await render();
    const marks = all('cached-runs');
    expect(marks.length).toBe(1);
    expect(marks[0].textContent!.trim()).toBe('2');
    expect(marks[0].getAttribute('title')).toBe('2 served from the answer cache');
  });

  it('shows the sentiment of each analysed session, its outcome in the title, or a dash', async () => {
    agentService.getSessions.and.returnValue(
      page([
        makeSession({ session_id: 's1', assessment: makeAssessment() }),
        makeSession({ session_id: 's2', assessment: makeAssessment({ sentiment: 'positive', outcome: 'partially_resolved' }) }),
        makeSession({ session_id: 's3' }),
      ])
    );
    await render();
    const cells = all('sentiment-cell');
    const first = cells[0].querySelector('ui-badge')!;
    expect(first.textContent!.trim()).toBe('Negative');
    expect(first.classList).toContain('ui-badge-error');
    expect(first.getAttribute('title')).toBe('Outcome: Unresolved');
    expect(cells[1].querySelector('ui-badge')!.classList).toContain('ui-badge-success');
    expect(cells[1].querySelector('ui-badge')!.getAttribute('title')).toBe('Outcome: Partially resolved');
    expect(cells[2].textContent!.trim()).toBe('—');
    expect(cells[2].querySelector('span')!.getAttribute('title')).toBe('Not analysed');
  });
});
