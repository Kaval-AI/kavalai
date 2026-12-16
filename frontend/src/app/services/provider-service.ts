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
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import { ProviderUpdate, ProvidersOverview } from '../models/provider';

/**
 * The model providers of a project: the keys and settings the backoffice
 * uses for the project's own model calls (the sentiment analysis). A key is
 * write-only — it is sent, never received.
 */
@Injectable({ providedIn: 'root' })
export class ProviderService {
  private readonly http = inject(HttpClient);

  list(projectId: string): Observable<ProvidersOverview> {
    return this.http.get<ProvidersOverview>(`/api/projects/${projectId}/providers`);
  }

  save(projectId: string, provider: string, update: ProviderUpdate): Observable<{ status: string }> {
    return this.http.put<{ status: string }>(
      `/api/projects/${projectId}/providers/${encodeURIComponent(provider)}`,
      update
    );
  }

  /** Remove the stored key and settings; the provider falls back to the environment. */
  remove(projectId: string, provider: string): Observable<{ status: 'removed' | 'unchanged' }> {
    return this.http.delete<{ status: 'removed' | 'unchanged' }>(
      `/api/projects/${projectId}/providers/${encodeURIComponent(provider)}`
    );
  }
}
