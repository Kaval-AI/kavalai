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

export type Sentiment = 'positive' | 'neutral' | 'negative' | 'mixed';
export type Outcome = 'resolved' | 'partially_resolved' | 'unresolved' | 'abandoned' | 'unclear';
export type IssueKind =
  | 'wrong_answer'
  | 'incomplete'
  | 'misunderstood'
  | 'refused'
  | 'tone'
  | 'error'
  | 'frustration'
  | 'other';

/** A problem the judge found; `run_id` is the run of the turn it concerns. */
export interface AssessmentIssue {
  kind: string;
  run_id: string | null;
  note: string;
}

/**
 * What the judge model recorded about a conversation. `score` runs from -1
 * (very negative) to 1 (very positive); `analysed_until` is the last activity
 * the analysis saw, so later activity makes it due again.
 */
export interface SessionAssessment {
  session_id: string;
  agent_id: string | null;
  sentiment: string;
  score: number | null;
  outcome: string;
  issues: AssessmentIssue[];
  summary: string | null;
  model: string;
  reasoning_effort: string | null;
  prompt_version: number;
  analysed_until: string;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  updated_at: string | null;
}

/** The analysis settings an owner saves (`PUT /projects/{id}/analysis`). */
export interface AnalysisSettings {
  enabled: boolean;
  /** `provider/model`, e.g. `openai/gpt-5.6-luna`; required to switch it on. */
  model: string | null;
  /** `null` leaves the provider's default. */
  reasoning_effort: string | null;
  idle_minutes: number;
  max_sessions_per_pass: number;
  daily_session_limit: number | null;
  instructions: string | null;
  /** Sessions whose external id starts with it are left out (`eval:` by default). */
  exclude_external_id_prefix: string | null;
}

export interface AnalysisSettingsOut extends AnalysisSettings {
  updated_at: string | null;
  updated_by: string | null;
}

/** The worker's last pass over the project; `running` while it holds the lease. */
export interface AnalysisState {
  running: boolean;
  last_pass_at: string | null;
  last_pass_sessions: number | null;
  last_error: string | null;
  last_error_at: string | null;
}

/** Conversations analysed and the judge's tokens over the last 30 days. */
export interface AnalysisUsage {
  sessions: number;
  prompt_tokens: number;
  completion_tokens: number;
}

/** The values the server accepts, so the page offers no other. */
export interface AnalysisChoices {
  sentiments: string[];
  outcomes: string[];
  issue_kinds: string[];
  reasoning_efforts: string[];
}

/** What `GET /projects/{id}/analysis` answers: the Settings page's card. */
export interface AnalysisOverview {
  settings: AnalysisSettingsOut;
  state: AnalysisState;
  usage: AnalysisUsage;
  /** Whether this backoffice process runs the worker (`KAVALAI_BO_ANALYSIS_WORKER`). */
  worker_enabled: boolean;
  choices: AnalysisChoices;
}

/**
 * How the inferred sentiment compares with people's votes. `voted` counts
 * the assessed conversations whose votes all point one way, `agreeing` those
 * whose sentiment points the same way; `up` and `down` count the sentiments
 * of the up- and down-voted ones.
 */
export interface VoteAgreement {
  voted: number;
  agreeing: number;
  up: Record<string, number>;
  down: Record<string, number>;
}

/** The assessments of the conversations started in a range (`/analysis/summary`). */
export interface AnalysisSummary {
  assessed: number;
  average_score: number | null;
  sentiments: Record<string, number>;
  outcomes: Record<string, number>;
  issues: Record<string, number>;
  agreement: VoteAgreement;
}

export interface AnalysisSummaryFilters {
  agentId?: string;
  start?: string;
  end?: string;
}
