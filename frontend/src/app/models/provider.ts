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

/** A setting of a provider that is not secret, such as a base URL or a host. */
export interface ProviderOptionStatus {
  name: string;
  label: string;
  /** The value the project stores, or `null` when it stores none. */
  value: string | null;
  /** Whether the backoffice's environment sets it (used when nothing is stored). */
  from_environment: boolean;
  /** An address the key is sent to: only an administrator may set it. */
  admin_only: boolean;
}

/** Where a provider's key comes from: the project, the environment, or nowhere (`null`). */
export type KeySource = 'stored' | 'environment' | null;

/**
 * A model provider of a project as `GET /projects/{id}/providers` lists it.
 * The key itself never leaves the server; `has_key` and `key_source` say
 * whether there is one and where it comes from.
 */
export interface ProviderStatus {
  provider: string;
  label: string;
  /** False for a provider that takes no key (Ollama). */
  needs_key: boolean;
  has_key: boolean;
  key_source: KeySource;
  /** The environment variable the backoffice falls back to. */
  key_env: string | null;
  options: ProviderOptionStatus[];
  updated_at: string | null;
  /** The e-mail address of who last changed it. */
  updated_by: string | null;
}

/** The project's providers, and whether this backoffice can store keys at all. */
export interface ProvidersOverview {
  /** False until `KAVALAI_BO_ENCRYPTION_KEY` is set on the backoffice. */
  encryption_configured: boolean;
  providers: ProviderStatus[];
}

/**
 * What `PUT /projects/{id}/providers/{provider}` takes: an empty or missing
 * `api_key` keeps the stored key; an option set to `null` or `''` is cleared,
 * an option left out is kept.
 */
export interface ProviderUpdate {
  api_key?: string;
  options?: Record<string, string | null>;
}
