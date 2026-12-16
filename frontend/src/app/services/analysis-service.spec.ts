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
import { AnalysisService } from './analysis-service';
import { makeAnalysisOverview, makeAnalysisSummary, makeAssessment } from '../../testing';

describe('AnalysisService', () => {
  let service: AnalysisService;
  let http: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({ providers: [provideHttpClient(), provideHttpClientTesting()] });
    service = TestBed.inject(AnalysisService);
    http = TestBed.inject(HttpTestingController);
  });

  afterEach(() => http.verify());

  it('fetches the settings, the state and the usage', () => {
    const overview = makeAnalysisOverview();
    service.getOverview('p1').subscribe((answer) => expect(answer).toEqual(overview));
    const req = http.expectOne('/api/projects/p1/analysis');
    expect(req.request.method).toBe('GET');
    req.flush(overview);
  });

  it('saves the settings and answers with the overview', () => {
    const overview = makeAnalysisOverview();
    const { updated_at, updated_by, ...settings } = overview.settings;
    service.saveSettings('p1', settings).subscribe((answer) => expect(answer).toEqual(overview));
    const req = http.expectOne('/api/projects/p1/analysis');
    expect(req.request.method).toBe('PUT');
    expect(req.request.body).toEqual(settings);
    req.flush(overview);
  });

  it('analyses one conversation', () => {
    const assessment = makeAssessment();
    service.analyseSession('p1', 's1').subscribe((answer) => expect(answer).toEqual(assessment));
    const req = http.expectOne('/api/projects/p1/analysis/sessions/s1');
    expect(req.request.method).toBe('POST');
    req.flush(assessment);
  });

  it('fetches the summary, leaving the unset filters out', () => {
    service.getSummary('p1').subscribe();
    const bare = http.expectOne((r) => r.url === '/api/projects/p1/analysis/summary');
    expect(bare.request.params.keys()).toEqual([]);
    bare.flush(makeAnalysisSummary());

    service.getSummary('p1', { agentId: 'a1', start: '2026-11-01T00:00:00.000Z', end: '2026-11-30T00:00:00.000Z' }).subscribe();
    const req = http.expectOne((r) => r.url === '/api/projects/p1/analysis/summary');
    expect(req.request.params.get('agent_id')).toBe('a1');
    expect(req.request.params.get('start_date')).toBe('2026-11-01T00:00:00.000Z');
    expect(req.request.params.get('end_date')).toBe('2026-11-30T00:00:00.000Z');
    req.flush(makeAnalysisSummary());
  });
});
