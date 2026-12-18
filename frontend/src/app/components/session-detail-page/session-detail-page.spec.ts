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
import { HttpErrorResponse, provideHttpClient } from '@angular/common/http';
import { ActivatedRoute, convertToParamMap, provideRouter } from '@angular/router';
import { NEVER, Subject, of, throwError } from 'rxjs';
import { SessionDetailPage } from './session-detail-page';
import { AgentService } from '../../services/agent-service';
import { AnalysisService } from '../../services/analysis-service';
import { ProjectService } from '../../services/project-service';
import { SessionAssessment } from '../../models/analysis';
import { UserService } from '../../services/user-service';
import { SessionDetails } from '../../models/session';
import {
  Role,
  makeAssessment,
  makeFeedback,
  makeMessage,
  makeModelCall,
  makeProject,
  makeRun,
  makeTask,
  settle,
  signedInAs,
} from '../../../testing';
import { OPEN_ALL_RUNS } from './session-detail-page';

describe('SessionDetailPage', () => {
  let fixture: ComponentFixture<SessionDetailPage>;
  let el: HTMLElement;
  let agentService: jasmine.SpyObj<AgentService>;
  let projectService: jasmine.SpyObj<ProjectService>;
  let analysisService: jasmine.SpyObj<AnalysisService>;

  /** Two runs, listed out of order, the second with an error and no context. */
  const details: SessionDetails = {
    session_id: 's1',
    runs: [
      makeRun({
        id: 'r2-0000000000',
        created_at: '2026-11-24T10:05:00Z',
        duration_seconds: 75,
        tasks_count: 2,
        context: null,
      }),
      makeRun({
        id: 'r1-0000000000',
        created_at: '2026-11-24T10:00:00Z',
        duration_seconds: 0.25,
        context: { run_templates: {} },
      }),
    ],
    messages: [
      makeMessage({ id: 'm2', run_id: 'r1-0000000000', role: 'assistant', content: '{"cards": [1]}', created_at: '2026-11-24T10:00:04Z' }),
      makeMessage({ id: 'm1', run_id: 'r1-0000000000', role: 'user', content: 'How many claims?', created_at: '2026-11-24T10:00:01Z' }),
      makeMessage({ id: 'm3', run_id: 'r1-0000000000', role: 'assistant', content: '   ', created_at: '2026-11-24T10:00:05Z' }),
      makeMessage({ id: 'm4', run_id: null, role: 'system', content: 'Imported', created_at: '2026-11-24T09:00:00Z' }),
    ],
    tasks: [
      makeTask({ id: 't2', run_id: 'r1-0000000000', name: 'answer', seq: 2 }),
      makeTask({ id: 't1', run_id: 'r1-0000000000', name: 'fetch', seq: 1 }),
      makeTask({ id: 't3', run_id: 'r1-0000000000', name: 'sql_tool', seq: 3, parent_task_name: 'fetch' }),
      makeTask({ id: 't4', run_id: 'r2-0000000000', name: null, seq: null, errors: ['boom', 'bang'] }),
      makeTask({ id: 't5', run_id: 'r2-0000000000', name: 'fetch', seq: null, errors: null }),
    ],
    feedback: [],
    assessment: null,
  };

  async function render(project: string | null = 'p1', role: Role = 'owner'): Promise<void> {
    projectService.getAll.and.returnValue(of([makeProject({ role: role === 'viewer' ? 'viewer' : 'owner' })]));
    TestBed.overrideProvider(UserService, {
      useValue: signedInAs(role, { active_project_id: project as never }),
    });
    fixture = TestBed.createComponent(SessionDetailPage);
    el = fixture.nativeElement;
    fixture.detectChanges();
    await settle(fixture);
  }

  function query<T extends Element = HTMLElement>(testId: string, root: Element = el): T | null {
    return root.querySelector<T>(`[data-testid="${testId}"]`);
  }

  function all(testId: string, root: Element = el): HTMLElement[] {
    return Array.from(root.querySelectorAll<HTMLElement>(`[data-testid="${testId}"]`));
  }

  beforeEach(async () => {
    agentService = jasmine.createSpyObj('AgentService', ['getSessionDetails', 'getLLMCallStats']);
    agentService.getLLMCallStats.and.returnValue(of([]));
    projectService = jasmine.createSpyObj<ProjectService>('ProjectService', ['getAll']);
    analysisService = jasmine.createSpyObj<AnalysisService>('AnalysisService', ['analyseSession']);
    await TestBed.configureTestingModule({
      imports: [SessionDetailPage],
      providers: [
        provideRouter([]),
        provideHttpClient(),
        { provide: AgentService, useValue: agentService },
        { provide: ProjectService, useValue: projectService },
        { provide: AnalysisService, useValue: analysisService },
        { provide: UserService, useValue: signedInAs('owner') },
        { provide: ActivatedRoute, useValue: { paramMap: of(convertToParamMap({ sessionId: 's1-abcdefghij' })) } },
      ],
    }).compileComponents();
  });

  it('opens with a header leading back to the conversations', async () => {
    agentService.getSessionDetails.and.returnValue(of(details));
    await render();
    expect(el.querySelector('ui-page-header h1')!.textContent).toContain('Conversation');
    expect(el.querySelector('ui-page-header h1')!.textContent).toContain('s1-abcde');
    expect(el.querySelector<HTMLAnchorElement>('.ui-back-link')!.getAttribute('href')).toBe('/conversations');
    expect(query<HTMLAnchorElement>('session-model-calls')!.getAttribute('href')).toBe(
      '/llm-call-stats?session_id=s1-abcdefghij'
    );
    expect(agentService.getSessionDetails).toHaveBeenCalledOnceWith('p1', 's1-abcdefghij');
  });

  it('shows a loading state while the conversation is fetched', async () => {
    agentService.getSessionDetails.and.returnValue(NEVER);
    await render();
    expect(query('loading')).not.toBeNull();
    expect(all('run').length).toBe(0);
  });

  it('shows the server error with a Retry that loads again', async () => {
    agentService.getSessionDetails.and.returnValue(
      throwError(() => new HttpErrorResponse({ status: 404, error: { detail: 'Session not found' } }))
    );
    await render();
    expect(query('error')!.textContent).toContain('Session not found');

    agentService.getSessionDetails.and.returnValue(of(details));
    query<HTMLButtonElement>('retry')!.click();
    await settle(fixture);
    expect(query('error')).toBeNull();
    expect(all('run').length).toBe(2);
  });

  it('says so when the session recorded nothing', async () => {
    agentService.getSessionDetails.and.returnValue(of({ session_id: 's1', runs: [], messages: [], tasks: [], feedback: [], assessment: null }));
    await render();
    expect(query('empty')!.textContent).toContain('No runs or messages');
    expect(all('run').length).toBe(0);
  });

  it('asks for a project when none is active, and loads nothing', async () => {
    await render(null);
    expect(query('no-project')).not.toBeNull();
    expect(agentService.getSessionDetails).not.toHaveBeenCalled();
  });

  it('groups the transcript by run, in the order the runs started', async () => {
    agentService.getSessionDetails.and.returnValue(of(details));
    await render();
    const runs = all('run');
    expect(runs.length).toBe(2);
    expect(runs[0].querySelector('.ui-card-title')!.textContent).toContain('Run 1');
    expect(runs[0].textContent).toContain('r1-00000');
    expect(query('run-duration', runs[0])!.textContent).toContain('250 ms');
    expect(query('run-steps', runs[0])!.textContent).toContain('fetch → answer');
    expect(query('run-errors', runs[0])).toBeNull();

    const messages = all('message', runs[0]);
    expect(messages.map((m) => m.dataset['role'])).toEqual(['user', 'assistant']);
    expect(messages[0].classList).toContain('from-user');
    expect(messages[0].textContent).toContain('User');
    expect(messages[0].textContent).toContain('How many claims?');
    expect(messages[1].textContent).toContain('Agent');
    expect(messages[1].querySelector('pre')!.textContent).toBe('{\n  "cards": [\n    1\n  ]\n}');

    expect(runs[1].querySelector('.ui-card-title')!.textContent).toContain('Run 2');
    expect(query('run-duration', runs[1])!.textContent).toContain('1 min 15 s');
    expect(query('run-errors', runs[1])!.textContent).toContain('2 errors');
    expect(query('run-steps', runs[1])!.textContent).toContain('t4 → fetch');
    expect(query('transcript', runs[1])).toBeNull();
    expect(runs[1].textContent).toContain('This run recorded no messages.');

    const outside = query('unassigned')!;
    expect(outside.textContent).toContain('Imported');
    expect(outside.textContent).toContain('system');
  });

  it('marks a run served from the answer cache and names the run that computed the answer', async () => {
    agentService.getSessionDetails.and.returnValue(
      of({
        ...details,
        runs: details.runs.map((run) =>
          run.id === 'r2-0000000000' ? { ...run, cached: true, cache_source_run_id: 'source-run-0001' } : run
        ),
      })
    );
    await render();
    const runs = all('run');
    expect(query('run-cached', runs[0])).toBeNull();
    expect(query('run-cache-source', runs[0])).toBeNull();
    expect(query('run-cached', runs[1])!.textContent).toContain('Served from cache');
    expect(query('run-cache-source', runs[1])!.textContent).toContain('source-r');
  });

  it('shows the feedback on an answer under its run, and on the whole conversation above the runs', async () => {
    agentService.getSessionDetails.and.returnValue(
      of({
        ...details,
        feedback: [
          makeFeedback({ id: 'f2', run_id: 'r1-0000000000', vote: 'up', comment: 'Second', created_at: '2026-11-24T10:02:00Z' }),
          makeFeedback({ id: 'f1', run_id: 'r1-0000000000', comment: 'First', created_at: '2026-11-24T10:01:00Z' }),
          makeFeedback({ id: 'f3', run_id: null, comment: 'Overall **fine**', rating: 4 }),
          makeFeedback({ id: 'f4', run_id: 'gone', comment: 'On a run no longer listed' }),
        ],
      })
    );
    await render();
    const runs = all('run');
    const onRun = all('feedback-item', query('run-feedback', runs[0])!);
    expect(onRun.map((f) => f.querySelector('[data-testid="feedback-comment"]')!.textContent!.trim())).toEqual([
      'First',
      'Second',
    ]);
    expect(query('feedback-conversation', runs[0])).toBeNull();
    expect(query('feedback-agent', runs[0])).toBeNull();
    expect(query('run-feedback', runs[1])).toBeNull();

    const overall = query('conversation-feedback')!;
    expect(overall.querySelector('.ui-card-title')!.textContent).toContain('Feedback');
    const items = all('feedback-item', overall);
    expect(items.length).toBe(2);
    expect(items[0].querySelector('strong')!.textContent).toBe('fine');
    expect(query('feedback-rating', items[0])!.getAttribute('aria-label')).toBe('4 of 5 stars');
    expect(items[1].textContent).toContain('On a run no longer listed');
  });

  it('shows no feedback card without feedback on the conversation', async () => {
    agentService.getSessionDetails.and.returnValue(of(details));
    await render();
    expect(query('conversation-feedback')).toBeNull();
    expect(query('run-feedback')).toBeNull();
  });

  it('shows a conversation that holds only feedback', async () => {
    agentService.getSessionDetails.and.returnValue(
      of({ session_id: 's1', runs: [], messages: [], tasks: [], feedback: [makeFeedback({ run_id: null })], assessment: null })
    );
    await render();
    expect(query('empty')).toBeNull();
    expect(all('feedback-item', query('conversation-feedback')!).length).toBe(1);
  });

  it('links each run to its tasks and model calls', async () => {
    agentService.getSessionDetails.and.returnValue(of(details));
    await render();
    const first = all('run')[0];
    // The run's steps and calls are in its card, so it has no link to the run page.
    expect(query('open-tasks', first)).toBeNull();
    expect(query<HTMLAnchorElement>('run-model-calls', first)!.getAttribute('href')).toBe(
      '/llm-call-stats?session_id=s1&run_id=r1-0000000000'
    );
  });

  it('shows a run payload as a JSON tree in a dialog, and closes it', async () => {
    agentService.getSessionDetails.and.returnValue(of(details));
    await render();
    const dialog = el.querySelector<HTMLDialogElement>('dialog')!;
    expect(dialog.open).toBeFalse();

    query<HTMLButtonElement>('show-input', all('run')[0])!.click();
    await settle(fixture);
    expect(dialog.open).toBeTrue();
    expect(dialog.textContent).toContain('Run 1 input');
    expect(dialog.querySelector('app-json-tree')).not.toBeNull();
    expect(dialog.textContent).toContain('question');

    query<HTMLButtonElement>('close-json')!.click();
    await settle(fixture);
    expect(dialog.open).toBeFalse();
    expect(dialog.querySelector('app-json-tree')).toBeNull();

    query<HTMLButtonElement>('show-output', all('run')[0])!.click();
    await settle(fixture);
    expect(dialog.textContent).toContain('Run 1 output');
    dialog.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    await settle(fixture);
    expect(dialog.open).toBeFalse();

    query<HTMLButtonElement>('show-context', all('run')[0])!.click();
    await settle(fixture);
    expect(dialog.textContent).toContain('Run 1 context');
  });

  it('disables the payload a run did not record', async () => {
    agentService.getSessionDetails.and.returnValue(of(details));
    await render();
    const second = all('run')[1];
    expect(query<HTMLButtonElement>('show-context', second)!.disabled).toBeTrue();
    expect(query<HTMLButtonElement>('show-input', second)!.disabled).toBeFalse();
  });

  it('shows text that only looks like JSON as text', async () => {
    agentService.getSessionDetails.and.returnValue(
      of({
        ...details,
        messages: [makeMessage({ run_id: 'r1-0000000000', role: 'assistant', content: '{not json' })],
      })
    );
    await render();
    const message = all('message')[0];
    expect(message.querySelector('pre')).toBeNull();
    expect(message.textContent).toContain('{not json');
  });
  it("shows each run's timeline, steps and model calls in its card", async () => {
    agentService.getSessionDetails.and.returnValue(of(details));
    agentService.getLLMCallStats.and.callFake((_p, _a, _l, _o, filters) =>
      of(filters?.runId === 'r1-0000000000' ? [makeModelCall({ id: 'c1', run_id: 'r1-0000000000' })] : [])
    );
    await render();
    const [first, second] = Array.from(el.querySelectorAll<HTMLElement>('[data-testid="run"]'));
    expect(first.querySelector('[data-testid="run-timeline"] app-task-timeline-chart')).not.toBeNull();
    expect(first.querySelectorAll('[data-testid="run-step-list"] app-tasks-list').length).toBe(1);
    expect(first.querySelectorAll('[data-testid="run-calls"] [data-testid="model-call-row"]').length).toBe(1);
    expect(second.querySelector('[data-testid="run-calls"] [data-testid="model-calls-empty"]')).not.toBeNull();
    // Two runs: both open, one request for the model calls of each.
    expect(agentService.getLLMCallStats).toHaveBeenCalledTimes(2);
  });

  it("draws a run's model calls on its timeline once they have loaded", async () => {
    agentService.getSessionDetails.and.returnValue(of(details));
    agentService.getLLMCallStats.and.callFake((_p, _a, _l, _o, filters) =>
      of(filters?.runId === 'r1-0000000000' ? [makeModelCall({ id: 'c1', run_id: 'r1-0000000000' })] : [])
    );
    await render();
    const [first, second] = Array.from(el.querySelectorAll<HTMLElement>('[data-testid="run"]'));
    const callRows = (card: HTMLElement) =>
      card.querySelectorAll('[data-testid="run-timeline"] [data-testid="timeline-row"][data-kind="call"]').length;
    expect(callRows(first)).toBe(1);
    expect(callRows(second)).toBe(0);

    // Closing the list keeps what the timeline already drew.
    query<HTMLButtonElement>('toggle-run-details', first)!.click();
    await settle(fixture);
    expect(callRows(first)).toBe(1);
  });

  it('hides and shows a run\'s steps and model calls', async () => {
    agentService.getSessionDetails.and.returnValue(of(details));
    await render();
    const first = el.querySelector<HTMLElement>('[data-testid="run"]')!;
    const toggle = query<HTMLButtonElement>('toggle-run-details', first)!;
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    expect(toggle.textContent).toContain('Hide steps and model calls');

    toggle.click();
    await settle(fixture);
    expect(query('run-step-list', first)).toBeNull();
    expect(query('run-calls', first)).toBeNull();
    expect(toggle.textContent).toContain('Show steps and model calls');
    // The timeline stays: it needs no request.
    expect(query('run-timeline', first)).not.toBeNull();

    toggle.click();
    await settle(fixture);
    expect(query('run-step-list', first)).not.toBeNull();
  });

  it('opens only the latest run of a long conversation', async () => {
    const runs = Array.from({ length: OPEN_ALL_RUNS + 1 }, (_, i) =>
      makeRun({ id: `run-${i}`, created_at: `2026-11-24T10:0${i}:00Z` })
    );
    agentService.getSessionDetails.and.returnValue(of({ session_id: 's1', runs, messages: [], tasks: [], feedback: [], assessment: null }));
    await render();
    const cards = Array.from(el.querySelectorAll<HTMLElement>('[data-testid="run"]'));
    expect(cards.length).toBe(OPEN_ALL_RUNS + 1);
    expect(cards.map((c) => !!query('run-step-list', c))).toEqual([false, false, false, true]);
    expect(agentService.getLLMCallStats).toHaveBeenCalledTimes(1);
    expect(query('run-timeline', cards[0])!.textContent).toContain('no steps');
  });

  describe('Assessment', () => {
    function text(testId: string, root: Element = el): string {
      return query(testId, root)?.textContent?.replace(/\s+/g, ' ').trim() ?? '';
    }

    /** The texts of an issue's parts: its kind, its run link if any, its note. */
    function parts(issue: Element): string[] {
      return Array.from(issue.children).map((child) => child.textContent!.trim());
    }

    function analysed(assessment: Partial<SessionAssessment> = {}): SessionDetails {
      return {
        ...details,
        assessment: makeAssessment({
          issues: [
            { kind: 'wrong_answer', run_id: 'r1-0000000000', note: 'The total was wrong.' },
            { kind: 'frustration', run_id: null, note: 'The user gave up.' },
            { kind: 'tone', run_id: 'gone', note: 'On a run no longer listed.' },
          ],
          ...assessment,
        }),
      };
    }

    it('says when the conversation has not been analysed, and offers an owner to analyse it', async () => {
      agentService.getSessionDetails.and.returnValue(of(details));
      await render();
      expect(text('assessment-none')).toContain('has not been analysed');
      expect(query('assessment-none')!.querySelector('a')!.getAttribute('href')).toBe('/settings');
      expect(text('analyse')).toBe('Analyse');
      expect(projectService.getAll).toHaveBeenCalled();
    });

    it('shows the sentiment, score, outcome, summary, issues and the model', async () => {
      agentService.getSessionDetails.and.returnValue(of(analysed()));
      await render();
      expect(text('assessment-sentiment')).toBe('Negative');
      expect(query('assessment-sentiment')!.classList).toContain('ui-badge-error');
      expect(text('assessment-score')).toBe('−0.60');
      expect(text('assessment-outcome')).toBe('Unresolved');
      expect(text('assessment-summary')).toContain('wrong total');
      const issues = all('assessment-issue');
      expect(issues.map(parts)).toEqual([
        ['Wrong answer', 'Run 1', 'The total was wrong.'],
        ['Frustration', 'The user gave up.'],
        ['Tone', 'On a run no longer listed.'],
      ]);
      expect(text('assessment-source')).toMatch(/^By openai\/gpt-5-mini, low effort, .*2026/);
      expect(text('analyse')).toBe('Analyse again');
    });

    it('shows an issue under the run it names', async () => {
      agentService.getSessionDetails.and.returnValue(of(analysed()));
      await render();
      const runs = all('run');
      expect(runs[0].id).toBe('run-r1-0000000000');
      expect(Array.from(query('run-issues', runs[0])!.querySelectorAll('li')).map(parts)).toEqual([
        ['Wrong answer', 'The total was wrong.'],
      ]);
      expect(query('run-issues', runs[1])).toBeNull();
    });

    it('brings the run of an issue into view', async () => {
      agentService.getSessionDetails.and.returnValue(of(analysed()));
      await render();
      const scroll = spyOn(Element.prototype, 'scrollIntoView');
      query<HTMLButtonElement>('issue-run')!.click();
      expect(scroll).toHaveBeenCalledTimes(1);
      expect(scroll.calls.mostRecent().object).toBe(all('run')[0]);
    });

    it('words an assessment without a score, effort, issues or update time', async () => {
      agentService.getSessionDetails.and.returnValue(
        of(analysed({ score: null, reasoning_effort: null, issues: [], summary: null, updated_at: null }))
      );
      await render();
      expect(query('assessment-score')).toBeNull();
      expect(query('assessment-summary')).toBeNull();
      expect(text('assessment-no-issues')).toBe('The analysis found no issue.');
      expect(text('assessment-source')).toMatch(/^By openai\/gpt-5-mini, Nov 24, 2026/);
    });

    it('analyses the conversation again and shows the new assessment', async () => {
      agentService.getSessionDetails.and.returnValue(of(analysed()));
      const answer = new Subject<SessionAssessment>();
      analysisService.analyseSession.and.returnValue(answer);
      await render();
      query<HTMLButtonElement>('analyse')!.click();
      await settle(fixture);
      expect(analysisService.analyseSession).toHaveBeenCalledOnceWith('p1', 's1-abcdefghij');
      expect(query<HTMLButtonElement>('analyse')!.disabled).toBeTrue();
      expect(query('analyse')!.querySelector('ui-spinner')).not.toBeNull();

      answer.next(makeAssessment({ sentiment: 'positive', score: 0.5, outcome: 'resolved', issues: [] }));
      await settle(fixture);
      expect(text('assessment-sentiment')).toBe('Positive');
      expect(text('assessment-score')).toBe('+0.50');
      expect(query<HTMLButtonElement>('analyse')!.disabled).toBeFalse();
      expect(all('run-issues').length).toBe(0);
    });

    it("shows the server's refusal to analyse", async () => {
      agentService.getSessionDetails.and.returnValue(of(details));
      analysisService.analyseSession.and.returnValue(
        throwError(() => new HttpErrorResponse({ status: 400, error: { detail: 'Choose a model first.' } }))
      );
      await render();
      query<HTMLButtonElement>('analyse')!.click();
      await settle(fixture);
      expect(text('analyse-error')).toBe('Choose a model first.');
      expect(text('assessment-none')).toContain('has not been analysed');
    });

    it('lets an administrator analyse without asking for the role', async () => {
      agentService.getSessionDetails.and.returnValue(of(details));
      await render('p1', 'admin');
      expect(query('analyse')).not.toBeNull();
      expect(projectService.getAll).not.toHaveBeenCalled();
    });

    it('shows a viewer the assessment without the button', async () => {
      agentService.getSessionDetails.and.returnValue(of(analysed()));
      await render('p1', 'viewer');
      expect(text('assessment-sentiment')).toBe('Negative');
      expect(query('analyse')).toBeNull();
    });

    it('hides the button when the role cannot be read', async () => {
      agentService.getSessionDetails.and.returnValue(of(details));
      projectService.getAll.and.returnValue(throwError(() => new HttpErrorResponse({ status: 500 })));
      TestBed.overrideProvider(UserService, { useValue: signedInAs('owner', { active_project_id: 'p1' }) });
      fixture = TestBed.createComponent(SessionDetailPage);
      el = fixture.nativeElement;
      fixture.detectChanges();
      await settle(fixture);
      expect(query('assessment')).not.toBeNull();
      expect(query('analyse')).toBeNull();
    });

    it('does nothing while an analysis runs', async () => {
      agentService.getSessionDetails.and.returnValue(of(details));
      analysisService.analyseSession.and.returnValue(new Subject<SessionAssessment>());
      await render();
      fixture.componentInstance.analyse();
      fixture.componentInstance.analyse();
      expect(analysisService.analyseSession).toHaveBeenCalledTimes(1);
    });
  });
});
