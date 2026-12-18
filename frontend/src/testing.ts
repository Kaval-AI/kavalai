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

/**
 * Shared spec helpers: `settle` to let a fixture finish its work, builders
 * for the records the API returns (each taking overrides), and a signed-in
 * `UserService` double per role. Specs import from here rather than writing
 * their fixtures inline; excluded from the application build.
 */
import { ComponentFixture } from '@angular/core/testing';
import { BehaviorSubject, of } from 'rxjs';
import { AnalysisOverview, AnalysisSummary, SessionAssessment } from './app/models/analysis';
import { ChatMessage } from './app/models/chat-message';
import { FeedbackRecord, FeedbackSummary } from './app/models/feedback';
import { LLMCallStat } from './app/models/llm-call-stat';
import { Project } from './app/models/project';
import { ProviderStatus, ProvidersOverview } from './app/models/provider';
import { Run } from './app/models/run';
import { SessionSummary } from './app/models/session';
import { Task } from './app/models/task';
import { UserDetails } from './app/models/user-details';
import { UserService } from './app/services/user-service';

const CREATED = '2026-11-24T10:00:00Z';

/** Let pending promises and HTTP callbacks settle, then re-render. */
export async function settle(fixture: ComponentFixture<unknown>): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, 0));
  await fixture.whenStable();
  fixture.detectChanges();
}

export function makeUser(overrides: Partial<UserDetails> = {}): UserDetails {
  return {
    id: 'u1',
    email: 'ada@example.com',
    name: 'Ada Lovelace',
    is_admin: false,
    picture: '',
    active_project_id: 'p1',
    has_password: true,
    ...overrides,
  };
}

export function makeProject(overrides: Partial<Project> = {}): Project {
  return {
    id: 'p1',
    name: 'Pulse local',
    description: 'Runs recorded by the local Pulse API.',
    db_type: 'postgresql',
    db_host: 'localhost',
    db_port: 6543,
    db_user: 'kavalai_dev',
    db_name: 'kavalai_dev',
    db_schema: 'pulse',
    rag_schema: undefined,
    read_only: true,
    has_password: true,
    role: 'owner',
    created_at: CREATED,
    updated_at: CREATED,
    ...overrides,
  };
}

/** A project member as `GET /projects/{id}/members` lists them. */
export interface Member {
  id: string;
  name: string;
  email: string;
  picture: string | null;
  role: 'owner' | 'viewer';
}

export function makeMember(overrides: Partial<Member> = {}): Member {
  return {
    id: 'u1',
    name: 'Ada Lovelace',
    email: 'ada@example.com',
    picture: null,
    role: 'owner',
    ...overrides,
  };
}

export function makeSession(overrides: Partial<SessionSummary> = {}): SessionSummary {
  return {
    session_id: 's1',
    agent_id: 'a1',
    agent_name: 'pulse_answer',
    external_id: null,
    runs_count: 1,
    cached_runs_count: 0,
    tasks_count: 3,
    messages_count: 2,
    errors_count: 0,
    first_message: 'How many new claims did we get last month?',
    last_message: '{"cards": []}',
    created_at: CREATED,
    updated_at: CREATED,
    votes_up: 0,
    votes_down: 0,
    feedback_count: 0,
    assessment: null,
    ...overrides,
  };
}

export function makeRun(overrides: Partial<Run> = {}): Run {
  return {
    id: 'r1',
    session_id: 's1',
    input_data: { question: 'How many new claims did we get last month?' },
    output_data: { cards: [] },
    context: null,
    tasks_count: 3,
    duration_seconds: 4.2,
    cached: false,
    cache_source_run_id: null,
    created_at: CREATED,
    updated_at: CREATED,
    ...overrides,
  };
}

export function makeTask(overrides: Partial<Task> = {}): Task {
  return {
    id: 't1',
    agent_id: 'a1',
    session_id: 's1',
    run_id: 'r1',
    inputs: null,
    output: null,
    name: 'fetch',
    node_type: 'agent',
    prompt: null,
    errors: null,
    duration_seconds: 1.5,
    seq: 1,
    parent_task_name: null,
    tool_uri: null,
    created_at: CREATED,
    updated_at: CREATED,
    ...overrides,
  };
}

export function makeMessage(overrides: Partial<ChatMessage> = {}): ChatMessage {
  return {
    id: 'm1',
    agent_id: 'a1',
    session_id: 's1',
    run_id: 'r1',
    role: 'user',
    content: 'How many new claims did we get last month?',
    created_at: CREATED,
    updated_at: CREATED,
    ...overrides,
  };
}

export function makeModelCall(overrides: Partial<LLMCallStat> = {}): LLMCallStat {
  return {
    id: 'c1',
    call_type: 'llm',
    model: 'scaleway/glm-5.3',
    agent_id: 'a1',
    session_id: 's1',
    run_id: 'r1',
    response_code: 200,
    prompt_tokens: 861,
    completion_tokens: 189,
    total_tokens: 1050,
    cached_prompt_tokens: 0,
    cache_write_prompt_tokens: 0,
    reasoning_tokens: 31,
    duration_seconds: 2.489,
    request_data: { messages: [{ role: 'user', content: 'Hello' }] },
    response_data: { content: 'Hi' },
    created_at: CREATED,
    updated_at: CREATED,
    ...overrides,
  };
}

/** A thumbs-down report on run `r1` with a comment and nothing else. */
export function makeFeedback(overrides: Partial<FeedbackRecord> = {}): FeedbackRecord {
  return {
    id: 'f1',
    agent_id: 'a1',
    agent_name: 'pulse_answer',
    session_id: 's1',
    run_id: 'r1',
    external_id: null,
    vote: 'down',
    rating: null,
    comment: 'The total is **wrong**.',
    correction: null,
    tags: [],
    source: 'widget',
    author: null,
    metadata: null,
    attachments: [],
    created_at: CREATED,
    updated_at: CREATED,
    ...overrides,
  };
}

/** Three up votes and one down over four rated conversations of twenty. */
export function makeFeedbackSummary(overrides: Partial<FeedbackSummary> = {}): FeedbackSummary {
  return {
    votes_up: 3,
    votes_down: 1,
    ratings: 2,
    rating_average: 4.5,
    rating_counts: [0, 0, 0, 1, 1],
    comments: 2,
    attachments: 1,
    sessions: { total: 20, rated: 4, positive: 3, negative: 1, mixed: 0 },
    by_day: [{ date: '2026-11-24', up: 3, down: 1 }],
    ...overrides,
  };
}

/** A negative, unresolved conversation with one wrong answer in run `r1`. */
export function makeAssessment(overrides: Partial<SessionAssessment> = {}): SessionAssessment {
  return {
    session_id: 's1',
    agent_id: 'a1',
    sentiment: 'negative',
    score: -0.6,
    outcome: 'unresolved',
    issues: [{ kind: 'wrong_answer', run_id: 'r1', note: 'The total of claims was wrong.' }],
    summary: 'The user asked for last month\'s claims and got a wrong total.',
    model: 'openai/gpt-5-mini',
    reasoning_effort: 'low',
    prompt_version: 1,
    analysed_until: CREATED,
    prompt_tokens: 1200,
    completion_tokens: 150,
    updated_at: CREATED,
    ...overrides,
  };
}

/** The analysis switched on with `openai/gpt-5-mini`, after a quiet pass of three conversations. */
export function makeAnalysisOverview(overrides: Partial<AnalysisOverview> = {}): AnalysisOverview {
  return {
    settings: {
      enabled: true,
      model: 'openai/gpt-5-mini',
      reasoning_effort: null,
      idle_minutes: 30,
      max_sessions_per_pass: 50,
      daily_session_limit: null,
      instructions: null,
      exclude_external_id_prefix: 'eval:',
      updated_at: CREATED,
      updated_by: 'ada@example.com',
    },
    state: {
      running: false,
      last_pass_at: CREATED,
      last_pass_sessions: 3,
      last_error: null,
      last_error_at: null,
    },
    usage: { sessions: 12, prompt_tokens: 24000, completion_tokens: 1800 },
    worker_enabled: true,
    choices: {
      sentiments: ['positive', 'neutral', 'negative', 'mixed'],
      outcomes: ['resolved', 'partially_resolved', 'unresolved', 'abandoned', 'unclear'],
      issue_kinds: ['wrong_answer', 'incomplete', 'misunderstood', 'refused', 'tone', 'error', 'frustration', 'other'],
      reasoning_efforts: ['minimal', 'low', 'medium', 'high'],
    },
    ...overrides,
  };
}

/** Ten assessed conversations: six positive, three negative, one mixed; four voted, three agreeing. */
export function makeAnalysisSummary(overrides: Partial<AnalysisSummary> = {}): AnalysisSummary {
  return {
    assessed: 10,
    average_score: 0.25,
    sentiments: { positive: 6, negative: 3, mixed: 1 },
    outcomes: { resolved: 6, unresolved: 3, abandoned: 1 },
    issues: { wrong_answer: 2, incomplete: 1, tone: 1 },
    agreement: { voted: 4, agreeing: 3, up: { positive: 2, mixed: 1 }, down: { negative: 1 } },
    ...overrides,
  };
}

/** OpenAI with its key from the environment and no stored setting. */
export function makeProviderStatus(overrides: Partial<ProviderStatus> = {}): ProviderStatus {
  return {
    provider: 'openai',
    label: 'OpenAI',
    needs_key: true,
    has_key: true,
    key_source: 'environment',
    key_env: 'OPENAI_API_KEY',
    options: [{ name: 'base_url', label: 'Base URL', value: null, from_environment: false, admin_only: true }],
    updated_at: null,
    updated_by: null,
    ...overrides,
  };
}

/**
 * OpenAI (from the environment), Scaleway (stored), Ollama (no key, host from
 * the environment) and Gemini (not configured), with encryption configured.
 */
export function makeProvidersOverview(overrides: Partial<ProvidersOverview> = {}): ProvidersOverview {
  return {
    encryption_configured: true,
    providers: [
      makeProviderStatus(),
      makeProviderStatus({
        provider: 'scaleway',
        label: 'Scaleway',
        key_source: 'stored',
        key_env: 'SCW_SECRET_KEY',
        options: [
          { name: 'project_id', label: 'Project ID', value: 'proj-42', from_environment: false, admin_only: false },
          { name: 'base_url', label: 'Base URL', value: null, from_environment: false, admin_only: true },
        ],
        updated_at: CREATED,
        updated_by: 'ada@example.com',
      }),
      makeProviderStatus({
        provider: 'ollama',
        label: 'Ollama',
        needs_key: false,
        has_key: false,
        key_source: null,
        key_env: null,
        options: [{ name: 'host', label: 'Host', value: null, from_environment: true, admin_only: true }],
      }),
      makeProviderStatus({
        provider: 'gemini',
        label: 'Google Gemini',
        has_key: false,
        key_source: null,
        key_env: 'GEMINI_API_KEY',
        options: [],
      }),
    ],
    ...overrides,
  };
}

export type Role = 'admin' | 'owner' | 'viewer';

/**
 * A `UserService` double for a signed-in user. `admin` is an administrator;
 * `owner` and `viewer` are not, and differ only in the role their projects
 * carry (`makeProject({ role })`). `userDetails` emits the user, and the
 * spies answer from it.
 */
export function signedInAs(
  role: Role = 'owner',
  overrides: Partial<UserDetails> = {}
): jasmine.SpyObj<UserService> {
  const user = makeUser({ is_admin: role === 'admin', ...overrides });
  const details = new BehaviorSubject<UserDetails | null>(user);
  const spy = jasmine.createSpyObj<UserService>(
    'UserService',
    [
      'getIsAdmin',
      'getIsLoggedIn',
      'getUserDetailsValue',
      'getActiveProjectId',
      'setActiveProject',
      'updateUserDetails',
      'getUsers',
      'logout',
      'getAuthMethods',
      'loginWithPassword',
      'login',
      'createUser',
      'updateUser',
      'deleteUser',
      'getMe',
      'updateProfile',
      'changePassword',
    ],
    { userDetails: details.asObservable() }
  );
  spy.getIsAdmin.and.callFake(() => !!details.value?.is_admin);
  spy.getIsLoggedIn.and.callFake(() => details.value !== null);
  spy.getUserDetailsValue.and.callFake(() => details.value);
  spy.getActiveProjectId.and.callFake(() => details.value?.active_project_id ?? null);
  spy.getUsers.and.returnValue(of([user]));
  spy.getAuthMethods.and.returnValue(of({ password: true, google: false }));
  spy.getMe.and.callFake(() => of(details.value ?? user));
  return spy;
}
