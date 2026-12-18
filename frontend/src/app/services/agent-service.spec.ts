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
import { HttpClientTestingModule, HttpTestingController } from '@angular/common/http/testing';
import { AgentService } from './agent-service';
import { Agent } from '../models/agent';

describe('AgentService', () => {
  let service: AgentService;
  let httpMock: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      imports: [HttpClientTestingModule],
      providers: [AgentService]
    });
    service = TestBed.inject(AgentService);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('should be created', () => {
    expect(service).toBeTruthy();
  });

  it('should fetch agents by project id', () => {
    const mockAgents: Agent[] = [
      { id: '1', name: 'Agent 1' } as Agent,
      { id: '2', name: 'Agent 2' } as Agent
    ];
    const projectId = 'proj123';

    service.getAgentsByProject(projectId).subscribe(agents => {
      expect(agents.length).toBe(2);
      expect(agents).toEqual(mockAgents);
    });

    const req = httpMock.expectOne(`/api/agents/all/${projectId}`);
    expect(req.request.method).toBe('GET');
    req.flush(mockAgents);
  });

  it('should fetch model calls, leaving the unset filters out', () => {
    service.getLLMCallStats('proj123').subscribe((calls) => expect(calls).toEqual([]));
    const req = httpMock.expectOne((r) => r.url === '/api/projects/proj123/llm-call-stats');
    expect(req.request.method).toBe('GET');
    expect(req.request.params.keys().sort()).toEqual(['limit', 'offset']);
    expect(req.request.params.get('limit')).toBe('50');
    req.flush([]);
  });

  it('should fetch model calls of one agent, conversation and run, by text and time', () => {
    service
      .getLLMCallStats('proj123', 'llm', 20, 40, {
        agentId: 'a1',
        sessionId: 's1',
        runId: 'r1',
        search: 'claims',
        start: '2026-11-23T00:00:00.000Z',
        end: '2026-11-24T23:59:00.000Z',
      })
      .subscribe((calls) => expect(calls).toEqual([]));
    const req = httpMock.expectOne((r) => r.url === '/api/projects/proj123/llm-call-stats');
    const params = req.request.params;
    expect(params.get('limit')).toBe('20');
    expect(params.get('offset')).toBe('40');
    expect(params.get('call_type')).toBe('llm');
    expect(params.get('agent_id')).toBe('a1');
    expect(params.get('session_id')).toBe('s1');
    expect(params.get('run_id')).toBe('r1');
    expect(params.get('search')).toBe('claims');
    expect(params.get('start_date')).toBe('2026-11-23T00:00:00.000Z');
    expect(params.get('end_date')).toBe('2026-11-24T23:59:00.000Z');
    req.flush([]);
  });

  it('should fetch the token usage summary with the same filters', () => {
    const summary = { totals: { calls: 1 }, by_model: [], by_day: [] };
    service
      .getLLMCallSummary('proj123', 'embedding', { search: 'x' })
      .subscribe((s) => expect(s as unknown).toEqual(summary));
    const req = httpMock.expectOne((r) => r.url === '/api/projects/proj123/llm-call-stats/summary');
    expect(req.request.params.get('call_type')).toBe('embedding');
    expect(req.request.params.get('search')).toBe('x');
    expect(req.request.params.has('limit')).toBeFalse();
    req.flush(summary);
  });

  it('should fetch a page of sessions, leaving the unset filters out', () => {
    service.getSessions('proj123').subscribe();
    const req = httpMock.expectOne((r) => r.url.startsWith('/api/agents/sessions/proj123'));
    expect(req.request.method).toBe('GET');
    expect(req.request.url).toBe('/api/agents/sessions/proj123?limit=50&offset=0');
    req.flush({ sessions: [], total_count: 0 });
  });

  it('should fetch sessions by every filter, repeating the feedback conditions', () => {
    service
      .getSessions('proj123', 'a1', 'claims & co', '2026-11-23T00:00:00.000Z', '2026-11-24T23:59:00.000Z', 20, 40, 'eval:s:', {
        feedback: ['up', 'none'],
      })
      .subscribe();
    const req = httpMock.expectOne((r) => r.url.startsWith('/api/agents/sessions/proj123'));
    expect(req.request.url).toBe(
      '/api/agents/sessions/proj123?limit=20&offset=40&agent_id=a1&search=claims%20%26%20co' +
        '&external_id=eval%3As%3A&start_date=2026-11-23T00:00:00.000Z&end_date=2026-11-24T23:59:00.000Z' +
        '&feedback=up&feedback=none'
    );
    req.flush({ sessions: [], total_count: 0 });
  });

  it('should repeat the assessment conditions and send whether the conversation was analysed', () => {
    service
      .getSessions('proj123', undefined, undefined, undefined, undefined, 50, 0, undefined, {
        sentiment: ['negative', 'mixed'],
        outcome: ['unresolved'],
        issue: ['wrong_answer'],
        analysed: true,
      })
      .subscribe();
    const req = httpMock.expectOne(
      '/api/agents/sessions/proj123?limit=50&offset=0&sentiment=negative&sentiment=mixed' +
        '&outcome=unresolved&issue=wrong_answer&analysed=true'
    );
    expect(req.request.method).toBe('GET');
    req.flush({ sessions: [], total_count: 0 });
    service.getSessions('proj123', undefined, undefined, undefined, undefined, 50, 0, undefined, { analysed: false }).subscribe();
    httpMock.expectOne('/api/agents/sessions/proj123?limit=50&offset=0&analysed=false').flush({ sessions: [], total_count: 0 });

    service.getSessions('proj123', undefined, undefined, undefined, undefined, 50, 0, undefined, { cached: true }).subscribe();
    httpMock.expectOne('/api/agents/sessions/proj123?limit=50&offset=0&cached=true').flush({ sessions: [], total_count: 0 });
  });

  it('should render a workflow to SVG text', () => {
    service.renderWorkflowSvg({ nodes: [] }).subscribe((svg) => expect(svg).toBe('<svg/>'));
    const req = httpMock.expectOne('/api/workflows/render-svg');
    expect(req.request.method).toBe('POST');
    expect(req.request.body).toEqual({ workflow: { nodes: [] } });
    expect(req.request.responseType).toBe('text');
    req.flush('<svg/>');
  });

  it('should fetch the statistics of a project, or of one of its agents', () => {
    service.getAgentStats('proj123').subscribe();
    httpMock.expectOne('/api/agents/stats/proj123').flush({});
    service.getAgentStats('proj123', 'a1').subscribe();
    httpMock.expectOne('/api/agents/stats/proj123?agent_id=a1').flush({});

    service.getSummaryStats('proj123').subscribe();
    httpMock.expectOne('/api/agents/summary-stats/proj123').flush({});
    service.getSummaryStats('proj123', 'a1').subscribe();
    httpMock.expectOne('/api/agents/summary-stats/proj123?agent_id=a1').flush({});

    service.getDailyStats('proj123').subscribe();
    httpMock.expectOne('/api/agents/stats/proj123?days=7').flush({});
    service.getDailyStats('proj123', 30, 'a1').subscribe();
    httpMock.expectOne('/api/agents/stats/proj123?days=30&agent_id=a1').flush({});
  });

  it('should fetch the details of one session, its feedback included', () => {
    const details = { session_id: 's1', messages: [], runs: [], tasks: [], feedback: [], assessment: null };
    service.getSessionDetails('proj123', 's1').subscribe((d) => expect(d).toEqual(details));
    const req = httpMock.expectOne('/api/agents/sessions/proj123/s1/details');
    expect(req.request.method).toBe('GET');
    req.flush(details);
  });
});
