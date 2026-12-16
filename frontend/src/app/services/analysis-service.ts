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

import { Injectable, inject } from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { Observable } from 'rxjs';
import {
  AnalysisOverview,
  AnalysisSettings,
  AnalysisSummary,
  AnalysisSummaryFilters,
  SessionAssessment,
} from '../models/analysis';

/**
 * The sentiment analysis of a project's conversations: its settings and the
 * worker's state, a summary of the assessments, and the analysis of one
 * conversation on demand.
 */
@Injectable({ providedIn: 'root' })
export class AnalysisService {
  private readonly http = inject(HttpClient);

  getOverview(projectId: string): Observable<AnalysisOverview> {
    return this.http.get<AnalysisOverview>(`/api/projects/${projectId}/analysis`);
  }

  /** Save the settings; the server answers with the overview as it now stands. */
  saveSettings(projectId: string, settings: AnalysisSettings): Observable<AnalysisOverview> {
    return this.http.put<AnalysisOverview>(`/api/projects/${projectId}/analysis`, settings);
  }

  /** Analyse one conversation now, whether or not the analysis is switched on. */
  analyseSession(projectId: string, sessionId: string): Observable<SessionAssessment> {
    return this.http.post<SessionAssessment>(`/api/projects/${projectId}/analysis/sessions/${sessionId}`, {});
  }

  getSummary(projectId: string, filters: AnalysisSummaryFilters = {}): Observable<AnalysisSummary> {
    let params = new HttpParams();
    if (filters.agentId) params = params.set('agent_id', filters.agentId);
    if (filters.start) params = params.set('start_date', filters.start);
    if (filters.end) params = params.set('end_date', filters.end);
    return this.http.get<AnalysisSummary>(`/api/projects/${projectId}/analysis/summary`, { params });
  }
}
