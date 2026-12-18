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

import { Injectable } from '@angular/core';
import { HttpClient, HttpParams } from '@angular/common/http';
import { Observable } from 'rxjs';
import { Agent } from '../models/agent';
import { SessionFilters, SessionSummary, SessionDetails } from '../models/session';
import { ChatMessage } from '../models/chat-message';
import { LLMCallStat, LLMCallStatFilters, LLMCallSummary } from '../models/llm-call-stat';

/** The query of the model call list and its summary; empty filters are left out. */
function modelCallParams(callType: string | undefined, filters: LLMCallStatFilters): HttpParams {
  const values: Record<string, string | undefined> = {
    call_type: callType,
    agent_id: filters.agentId,
    session_id: filters.sessionId,
    run_id: filters.runId,
    search: filters.search,
    start_date: filters.start,
    end_date: filters.end,
  };
  let params = new HttpParams();
  for (const [key, value] of Object.entries(values)) {
    if (value) params = params.set(key, value);
  }
  return params;
}

@Injectable({
  providedIn: 'root'
})
export class AgentService {
  constructor(private http: HttpClient) {}

  getAgentsByProject(projectId: string): Observable<Agent[]> {
    return this.http.get<Agent[]>(`/api/agents/all/${projectId}`);
  }

  /** Render a workflow graph to an SVG diagram on the backend. */
  renderWorkflowSvg(workflow: any): Observable<string> {
    return this.http.post('/api/workflows/render-svg', { workflow }, {
      responseType: 'text',
    });
  }

  getAgentStats(projectId: string, agentId?: string): Observable<any> {
    let url = `/api/agents/stats/${projectId}`;
    if (agentId) {
      url += `?agent_id=${agentId}`;
    }
    return this.http.get<any>(url);
  }

  getSummaryStats(projectId: string, agentId?: string): Observable<any> {
    let url = `/api/agents/summary-stats/${projectId}`;
    if (agentId) {
      url += `?agent_id=${agentId}`;
    }
    return this.http.get<any>(url);
  }

  getDailyStats(projectId: string, days: number = 7, agentId?: string): Observable<any> {
    let url = `/api/agents/stats/${projectId}?days=${days}`;
    if (agentId) {
      url += `&agent_id=${agentId}`;
    }
    return this.http.get<any>(url);
  }

  /**
   * List conversations. `search` matches message content; `externalId` matches
   * the session's caller-supplied key as a prefix — paste
   * `eval:my-suite:pr-412:` to see one experiment's runs, or a full id from a
   * failing case to land on the exact conversation that produced it.
   * `filters.feedback` keeps the sessions whose feedback matches any of its
   * conditions, sent as a repeated `feedback` parameter.
   */
  getSessions(
    projectId: string,
    agentId?: string,
    search?: string,
    startDate?: string,
    endDate?: string,
    limit: number = 50,
    offset: number = 0,
    externalId?: string,
    filters: SessionFilters = {}
  ): Observable<any> {
    let url = `/api/agents/sessions/${projectId}?limit=${limit}&offset=${offset}`;
    if (agentId) {
      url += `&agent_id=${agentId}`;
    }
    if (search) {
      url += `&search=${encodeURIComponent(search)}`;
    }
    if (externalId) {
      url += `&external_id=${encodeURIComponent(externalId)}`;
    }
    if (startDate) {
      url += `&start_date=${startDate}`;
    }
    if (endDate) {
      url += `&end_date=${endDate}`;
    }
    const lists = { feedback: filters.feedback, sentiment: filters.sentiment, outcome: filters.outcome, issue: filters.issue };
    for (const [name, values] of Object.entries(lists)) {
      for (const value of values ?? []) {
        url += `&${name}=${encodeURIComponent(value)}`;
      }
    }
    if (filters.analysed !== undefined) {
      url += `&analysed=${filters.analysed}`;
    }
    if (filters.cached !== undefined) {
      url += `&cached=${filters.cached}`;
    }
    return this.http.get<any>(url);
  }

  getSessionDetails(projectId: string, sessionId: string): Observable<SessionDetails> {
    return this.http.get<SessionDetails>(`/api/agents/sessions/${projectId}/${sessionId}/details`);
  }

  getLLMCallStats(
    projectId: string,
    callType?: string,
    limit: number = 50,
    offset: number = 0,
    filters: LLMCallStatFilters = {}
  ): Observable<LLMCallStat[]> {
    const params = modelCallParams(callType, filters).set('limit', limit).set('offset', offset);
    return this.http.get<LLMCallStat[]>(`/api/projects/${projectId}/llm-call-stats`, { params });
  }

  /** The token usage of every call the same filters select, not one page. */
  getLLMCallSummary(
    projectId: string,
    callType?: string,
    filters: LLMCallStatFilters = {}
  ): Observable<LLMCallSummary> {
    return this.http.get<LLMCallSummary>(`/api/projects/${projectId}/llm-call-stats/summary`, {
      params: modelCallParams(callType, filters),
    });
  }
}
