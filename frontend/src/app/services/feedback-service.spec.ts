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

import { TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { FeedbackService } from './feedback-service';
import { makeFeedback, makeFeedbackSummary } from '../../testing';

describe('FeedbackService', () => {
  let service: FeedbackService;
  let http: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({ providers: [provideHttpClient(), provideHttpClientTesting()] });
    service = TestBed.inject(FeedbackService);
    http = TestBed.inject(HttpTestingController);
  });

  afterEach(() => http.verify());

  it('fetches the summary without filters', () => {
    const summary = makeFeedbackSummary();
    service.getSummary('p1').subscribe((answer) => expect(answer).toEqual(summary));
    const req = http.expectOne((r) => r.url === '/api/projects/p1/feedback/summary');
    expect(req.request.method).toBe('GET');
    expect(req.request.params.keys()).toEqual([]);
    req.flush(summary);
  });

  it('narrows the summary by agent and time, and asks for evaluation runs only when told', () => {
    service
      .getSummary('p1', { agentId: 'a1', start: '2026-11-01T00:00:00.000Z', end: '2026-11-30T00:00:00.000Z', includeEval: true })
      .subscribe();
    const req = http.expectOne((r) => r.url === '/api/projects/p1/feedback/summary');
    expect(req.request.params.get('agent_id')).toBe('a1');
    expect(req.request.params.get('start_date')).toBe('2026-11-01T00:00:00.000Z');
    expect(req.request.params.get('end_date')).toBe('2026-11-30T00:00:00.000Z');
    expect(req.request.params.get('include_eval')).toBe('true');
    req.flush(makeFeedbackSummary());
  });

  it('lists a page of feedback, leaving the unset filters out', () => {
    service.list('p1').subscribe((page) => expect(page.total_count).toBe(1));
    const req = http.expectOne((r) => r.url === '/api/projects/p1/feedback');
    expect(req.request.method).toBe('GET');
    expect(req.request.params.keys().sort()).toEqual(['limit', 'offset']);
    expect(req.request.params.get('limit')).toBe('50');
    expect(req.request.params.get('offset')).toBe('0');
    req.flush({ items: [makeFeedback()], total_count: 1 });
  });

  it('repeats the vote and sends every other filter', () => {
    service
      .list(
        'p1',
        {
          agentId: 'a1',
          sessionId: 's1',
          runId: 'r1',
          votes: ['up', 'down'],
          rating: 4,
          hasComment: true,
          hasAttachments: false,
          tag: 'wrong-answer',
          search: 'opening hours',
          start: '2026-11-01T00:00:00.000Z',
          includeEval: false,
        },
        20,
        40
      )
      .subscribe();
    const req = http.expectOne((r) => r.url === '/api/projects/p1/feedback');
    const params = req.request.params;
    expect(params.getAll('vote')).toEqual(['up', 'down']);
    expect(params.get('agent_id')).toBe('a1');
    expect(params.get('session_id')).toBe('s1');
    expect(params.get('run_id')).toBe('r1');
    expect(params.get('rating')).toBe('4');
    expect(params.get('has_comment')).toBe('true');
    expect(params.get('has_attachments')).toBe('false');
    expect(params.get('tag')).toBe('wrong-answer');
    expect(params.get('search')).toBe('opening hours');
    expect(params.get('start_date')).toBe('2026-11-01T00:00:00.000Z');
    expect(params.has('end_date')).toBeFalse();
    expect(params.has('include_eval')).toBeFalse();
    expect(params.get('limit')).toBe('20');
    expect(params.get('offset')).toBe('40');
    req.flush({ items: [], total_count: 0 });
  });

  it('leaves an empty search out', () => {
    service.list('p1', { search: '' }).subscribe();
    const req = http.expectOne((r) => r.url === '/api/projects/p1/feedback');
    expect(req.request.params.has('search')).toBeFalse();
    req.flush({ items: [], total_count: 0 });
  });

  it('addresses an attachment under its project', () => {
    expect(service.attachmentUrl('p1', 'att-1')).toBe('/api/projects/p1/feedback/attachments/att-1');
  });
});
