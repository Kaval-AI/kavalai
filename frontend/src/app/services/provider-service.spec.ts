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
import { ProviderService } from './provider-service';
import { makeProvidersOverview } from '../../testing';

describe('ProviderService', () => {
  let service: ProviderService;
  let http: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({ providers: [provideHttpClient(), provideHttpClientTesting()] });
    service = TestBed.inject(ProviderService);
    http = TestBed.inject(HttpTestingController);
  });

  afterEach(() => http.verify());

  it('lists the providers of a project', () => {
    const overview = makeProvidersOverview();
    service.list('p1').subscribe((answer) => expect(answer).toEqual(overview));
    const req = http.expectOne('/api/projects/p1/providers');
    expect(req.request.method).toBe('GET');
    req.flush(overview);
  });

  it('stores a key and settings', () => {
    service.save('p1', 'openai', { api_key: 'sk-1', options: { base_url: null } }).subscribe((answer) =>
      expect(answer.status).toBe('stored')
    );
    const req = http.expectOne('/api/projects/p1/providers/openai');
    expect(req.request.method).toBe('PUT');
    expect(req.request.body).toEqual({ api_key: 'sk-1', options: { base_url: null } });
    req.flush({ status: 'stored' });
  });

  it('removes what a project stores', () => {
    service.remove('p1', 'scaleway').subscribe((answer) => expect(answer.status).toBe('removed'));
    const req = http.expectOne('/api/projects/p1/providers/scaleway');
    expect(req.request.method).toBe('DELETE');
    req.flush({ status: 'removed' });
  });
});
