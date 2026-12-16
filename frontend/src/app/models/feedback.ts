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

export type FeedbackVote = 'up' | 'down';

/** An image sent with a feedback report; its bytes are served by their own endpoint. */
export interface FeedbackAttachment {
  id: string;
  media_type: string;
  name: string | null;
  size_bytes: number;
}

/**
 * One feedback report, as `GET /projects/{id}/feedback` lists it. `run_id` is
 * `null` for feedback on the whole conversation. `comment` and `correction`
 * (what the answer should have been) are markdown written by whoever could
 * reach the chat, so they are rendered through `ui-markdown` only.
 */
export interface FeedbackRecord {
  id: string;
  agent_id: string;
  agent_name: string | null;
  session_id: string;
  run_id: string | null;
  external_id: string | null;
  vote: FeedbackVote | null;
  rating: number | null;
  comment: string | null;
  correction: string | null;
  tags: string[];
  source: string | null;
  author: string | null;
  metadata: Record<string, unknown> | null;
  attachments: FeedbackAttachment[];
  created_at: string;
  updated_at: string;
}

export interface FeedbackPage {
  items: FeedbackRecord[];
  total_count: number;
}

/** One day with votes, `YYYY-MM-DD`; days without a vote are absent. */
export interface FeedbackDay {
  date: string;
  up: number;
  down: number;
}

/**
 * The conversations of the range: `total` started in it, `rated` with at least
 * one vote, of which `positive` only up votes, `negative` only down votes and
 * `mixed` both.
 */
export interface FeedbackSessionCounts {
  total: number;
  rated: number;
  positive: number;
  negative: number;
  mixed: number;
}

/** `GET /projects/{id}/feedback/summary`; `rating_counts` holds 1 to 5 stars, in order. */
export interface FeedbackSummary {
  votes_up: number;
  votes_down: number;
  ratings: number;
  rating_average: number | null;
  rating_counts: number[];
  comments: number;
  attachments: number;
  sessions: FeedbackSessionCounts;
  by_day: FeedbackDay[];
}

/**
 * What the summary is narrowed by. Sessions recorded by evaluation runs
 * (external id `eval:`) are left out unless `includeEval`.
 */
export interface FeedbackSummaryFilters {
  agentId?: string;
  /** Feedback recorded at or after this time, ISO 8601. */
  start?: string;
  /** Feedback recorded at or before this time, ISO 8601. */
  end?: string;
  includeEval?: boolean;
}

/** What the feedback list is narrowed by; unset filters are left out of the request. */
export interface FeedbackFilters extends FeedbackSummaryFilters {
  sessionId?: string;
  runId?: string;
  /** Any of these votes. */
  votes?: FeedbackVote[];
  /** Exactly this many stars, 1 to 5. */
  rating?: number;
  hasComment?: boolean;
  hasAttachments?: boolean;
  tag?: string;
  /** Case-insensitive text in the comment or the correction. */
  search?: string;
}
