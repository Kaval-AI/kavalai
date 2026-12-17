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
import { NEVER, Subject, of, throwError } from 'rxjs';
import { AnalysisOverview } from '../../models/analysis';
import { AnalysisService } from '../../services/analysis-service';
import { ToastService } from '../../services/toast-service';
import { makeAnalysisOverview, settle } from '../../../testing';
import { AnalysisSettingsCard } from './analysis-settings';

describe('AnalysisSettingsCard', () => {
  let fixture: ComponentFixture<AnalysisSettingsCard>;
  let el: HTMLElement;
  let service: jasmine.SpyObj<AnalysisService>;
  let toast: jasmine.SpyObj<ToastService>;

  function query<T extends Element = HTMLElement>(testId: string): T | null {
    return el.querySelector<T>(`[data-testid="${testId}"]`);
  }

  function text(testId: string): string {
    return query(testId)?.textContent?.replace(/\s+/g, ' ').trim() ?? '';
  }

  function input(testId: string): HTMLInputElement {
    return query<HTMLInputElement>(testId)!;
  }

  async function type(testId: string, value: string): Promise<void> {
    const control = query<HTMLInputElement | HTMLTextAreaElement>(testId)!;
    control.value = value;
    control.dispatchEvent(new Event('input'));
    control.dispatchEvent(new Event('blur'));
    await settle(fixture);
  }

  async function check(testId: string, checked: boolean): Promise<void> {
    const box = input(testId);
    box.checked = checked;
    box.dispatchEvent(new Event('change'));
    box.dispatchEvent(new Event('blur'));
    await settle(fixture);
  }

  async function choose(testId: string, value: string): Promise<void> {
    const select = query<HTMLSelectElement>(testId)!;
    select.value = value;
    select.dispatchEvent(new Event('change'));
    await settle(fixture);
  }

  async function save(): Promise<void> {
    query<HTMLButtonElement>('analysis-save')!.click();
    await settle(fixture);
  }

  async function render(options: { canEdit?: boolean; overview?: AnalysisOverview } = {}): Promise<void> {
    if (options.overview) service.getOverview.and.returnValue(of(options.overview));
    fixture = TestBed.createComponent(AnalysisSettingsCard);
    fixture.componentRef.setInput('projectId', 'p1');
    fixture.componentRef.setInput('canEdit', options.canEdit ?? true);
    el = fixture.nativeElement;
    fixture.detectChanges();
    await settle(fixture);
  }

  beforeEach(async () => {
    service = jasmine.createSpyObj<AnalysisService>('AnalysisService', ['getOverview', 'saveSettings']);
    service.getOverview.and.returnValue(of(makeAnalysisOverview()));
    toast = jasmine.createSpyObj<ToastService>('ToastService', ['success', 'error']);
    await TestBed.configureTestingModule({
      imports: [AnalysisSettingsCard],
      providers: [
        { provide: AnalysisService, useValue: service },
        { provide: ToastService, useValue: toast },
      ],
    }).compileComponents();
  });

  it('shows a spinner while the settings load', async () => {
    service.getOverview.and.returnValue(NEVER);
    await render();
    expect(query('analysis-loading')).not.toBeNull();
  });

  it('shows the server error with a Retry that loads again', async () => {
    service.getOverview.and.returnValue(
      throwError(() => new HttpErrorResponse({ status: 403, error: { detail: 'Not a member' } }))
    );
    await render();
    expect(text('analysis-error')).toContain('Not a member');
    service.getOverview.and.returnValue(of(makeAnalysisOverview()));
    query<HTMLButtonElement>('analysis-retry')!.click();
    await settle(fixture);
    expect(query('analysis-error')).toBeNull();
    expect(input('analysis-model').value).toBe('openai/gpt-5-mini');
  });

  it('shows the settings, the worker and the last pass', async () => {
    await render();
    expect(input('analysis-enabled').checked).toBeTrue();
    expect(input('analysis-model').value).toBe('openai/gpt-5-mini');
    expect(query<HTMLSelectElement>('analysis-effort')!.value).toBe('');
    expect(Array.from(query<HTMLSelectElement>('analysis-effort')!.options).map((o) => o.text)).toEqual([
      'Provider default',
      'Minimal',
      'Low',
      'Medium',
      'High',
    ]);
    expect(input('analysis-idle').value).toBe('30');
    expect(input('analysis-per-pass').value).toBe('50');
    expect(input('analysis-daily').value).toBe('');
    expect(input('analysis-exclude').value).toBe('eval:');
    expect(text('worker-on')).toBe('Runs in this backoffice');
    expect(text('analysis-not-running')).toBe('Idle');
    expect(text('last-pass')).toContain('3 conversations');
    expect(text('analysis-usage')).toBe('12 conversations · 24,000 input and 1,800 output tokens');
    expect(text('analysis-changed')).toContain('by ada@example.com');
    expect(query('analysis-last-error')).toBeNull();
  });

  it('says when this process runs no worker, a pass is running, and the last pass failed', async () => {
    const overview = makeAnalysisOverview({
      worker_enabled: false,
      state: {
        running: true,
        last_pass_at: '2026-11-24T10:00:00Z',
        last_pass_sessions: 1,
        last_error: 'Incorrect API key provided',
        last_error_at: '2026-11-24T10:00:00Z',
      },
      usage: { sessions: 1, prompt_tokens: 10, completion_tokens: 2 },
    });
    overview.settings.updated_by = null;
    await render({ overview });
    expect(text('worker-off')).toContain('KAVALAI_BO_ANALYSIS_WORKER');
    expect(query('analysis-running')).not.toBeNull();
    expect(text('last-pass')).toContain('1 conversation');
    expect(text('analysis-usage')).toContain('1 conversation ·');
    expect(text('analysis-last-error')).toContain('Incorrect API key provided');
    expect(text('analysis-changed')).not.toContain(' by ');
  });

  it('says when there has been no pass and nothing was changed', async () => {
    const overview = makeAnalysisOverview({
      state: { running: false, last_pass_at: null, last_pass_sessions: null, last_error: null, last_error_at: null },
    });
    overview.settings = { ...overview.settings, updated_at: null, enabled: false, model: null, exclude_external_id_prefix: null };
    await render({ overview });
    expect(text('last-pass')).toBe('None yet');
    expect(query('analysis-changed')).toBeNull();
    expect(input('analysis-model').value).toBe('');
  });

  it('saves the settings, blanks as null, and shows what the server answers', async () => {
    const answer = makeAnalysisOverview();
    answer.settings = { ...answer.settings, model: 'anthropic/claude-haiku-4-5', reasoning_effort: 'low' };
    service.saveSettings.and.returnValue(of(answer));
    await render();
    await type('analysis-model', ' anthropic/claude-haiku-4-5 ');
    await choose('analysis-effort', 'low');
    await type('analysis-daily', '200');
    await type('analysis-instructions', '  A refund promise is resolved.  ');
    await type('analysis-exclude', '  ');
    await save();
    expect(service.saveSettings).toHaveBeenCalledOnceWith('p1', {
      enabled: true,
      model: 'anthropic/claude-haiku-4-5',
      reasoning_effort: 'low',
      idle_minutes: 30,
      max_sessions_per_pass: 50,
      daily_session_limit: 200,
      instructions: 'A refund promise is resolved.',
      exclude_external_id_prefix: null,
    });
    expect(toast.success).toHaveBeenCalledWith('Saved');
    expect(input('analysis-model').value).toBe('anthropic/claude-haiku-4-5');
  });

  it('sends an emptied daily limit as none', async () => {
    const overview = makeAnalysisOverview();
    overview.settings.daily_session_limit = 100;
    service.saveSettings.and.returnValue(of(overview));
    await render({ overview });
    await type('analysis-daily', '');
    await save();
    expect(service.saveSettings.calls.mostRecent().args[1].daily_session_limit).toBeNull();
  });

  it('refuses to switch the analysis on without a model', async () => {
    const overview = makeAnalysisOverview();
    overview.settings = { ...overview.settings, enabled: false, model: null };
    await render({ overview });
    await check('analysis-enabled', true);
    expect(el.textContent).toContain('Choose a model before switching the analysis on.');
    await save();
    expect(service.saveSettings).not.toHaveBeenCalled();
  });

  it('refuses a model not named provider/model, and numbers out of range', async () => {
    await render();
    await type('analysis-model', 'gpt-5-mini');
    await type('analysis-idle', '0');
    await type('analysis-per-pass', '');
    await type('analysis-instructions', 'x'.repeat(4001));
    await save();
    expect(el.textContent).toContain('Name the model as provider/model, e.g. openai/gpt-5.6-luna.');
    expect(el.textContent).toContain('The number is out of range.');
    expect(el.textContent).toContain('A number is required.');
    expect(el.textContent).toContain('At most 4000 characters.');
    expect(service.saveSettings).not.toHaveBeenCalled();
  });

  it('shows the button busy while it saves', async () => {
    service.saveSettings.and.returnValue(new Subject<AnalysisOverview>());
    await render();
    await save();
    const button = query<HTMLButtonElement>('analysis-save')!;
    expect(button.disabled).toBeTrue();
    expect(button.querySelector('ui-spinner')).not.toBeNull();
  });

  it("shows the server's refusal, worded as a sentence", async () => {
    service.saveSettings.and.returnValue(
      throwError(
        () =>
          new HttpErrorResponse({
            status: 422,
            error: { detail: [{ loc: ['body', 'model'], msg: "Value error, unknown provider 'acme'" }] },
          })
      )
    );
    await render();
    await save();
    expect(text('analysis-save-error')).toBe("model: unknown provider 'acme'");
  });

  it('shows a viewer the settings read-only', async () => {
    await render({ canEdit: false });
    expect(input('analysis-enabled').disabled).toBeTrue();
    expect(input('analysis-model').disabled).toBeTrue();
    expect(query('analysis-save')).toBeNull();
    expect(text('analysis-usage')).toContain('12 conversations');
  });
});
