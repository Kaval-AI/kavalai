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
import { FeedbackFilters, FeedbackPage, FeedbackSummary, FeedbackSummaryFilters } from '../models/feedback';

/** The query shared by the summary and the list; unset filters are left out. */
function summaryParams(filters: FeedbackSummaryFilters): HttpParams {
  let params = new HttpParams();
  if (filters.agentId) params = params.set('agent_id', filters.agentId);
  if (filters.start) params = params.set('start_date', filters.start);
  if (filters.end) params = params.set('end_date', filters.end);
  if (filters.includeEval) params = params.set('include_eval', 'true');
  return params;
}

function listParams(filters: FeedbackFilters): HttpParams {
  let params = summaryParams(filters);
  const values: Record<string, string | number | boolean | undefined> = {
    session_id: filters.sessionId,
    run_id: filters.runId,
    rating: filters.rating,
    has_comment: filters.hasComment,
    has_attachments: filters.hasAttachments,
    tag: filters.tag,
    search: filters.search,
  };
  for (const [key, value] of Object.entries(values)) {
    if (value !== undefined && value !== '') params = params.set(key, String(value));
  }
  for (const vote of filters.votes ?? []) {
    params = params.append('vote', vote);
  }
  return params;
}

/**
 * The feedback people reported on a project's conversations: the list, its
 * summary, and the address of an attachment's bytes. Attachments are served
 * same-origin with the session cookie, so the address is an `<img src>`.
 */
@Injectable({ providedIn: 'root' })
export class FeedbackService {
  private readonly http = inject(HttpClient);

  getSummary(projectId: string, filters: FeedbackSummaryFilters = {}): Observable<FeedbackSummary> {
    return this.http.get<FeedbackSummary>(`/api/projects/${projectId}/feedback/summary`, {
      params: summaryParams(filters),
    });
  }

  /** One page of feedback, newest first; `total_count` counts every match. */
  list(projectId: string, filters: FeedbackFilters = {}, limit = 50, offset = 0): Observable<FeedbackPage> {
    const params = listParams(filters).set('limit', limit).set('offset', offset);
    return this.http.get<FeedbackPage>(`/api/projects/${projectId}/feedback`, { params });
  }

  attachmentUrl(projectId: string, attachmentId: string): string {
    return `/api/projects/${encodeURIComponent(projectId)}/feedback/attachments/${encodeURIComponent(attachmentId)}`;
  }
}
