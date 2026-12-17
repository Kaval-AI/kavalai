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

export interface Project {
  id: string;
  name: string;
  description?: string;
  db_type?: 'postgresql' | 'sqlite';
  db_host?: string;
  db_port?: number;
  db_user?: string;
  /**
   * Write-only: sent to set or replace the password, never returned. An empty
   * value keeps the stored password; `has_password` says whether there is one.
   */
  db_password?: string;
  has_password?: boolean;
  db_name?: string;
  db_schema?: string;
  rag_schema?: string;
  read_only?: boolean;
  created_at?: string;
  updated_at?: string;
  role?: 'owner' | 'viewer';
}

/**
 * Whether a project's agent database is at the revision the backoffice
 * reads. `message` says what to do, and is `null` when the two agree.
 */
export interface SchemaStatus {
  state: 'current' | 'behind' | 'ahead' | 'unmigrated';
  revision: string | null;
  expected: string;
  message: string | null;
}
