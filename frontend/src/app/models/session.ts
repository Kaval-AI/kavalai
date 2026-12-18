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

import { IssueKind, Outcome, Sentiment, SessionAssessment } from './analysis';
import { ChatMessage } from './chat-message';
import { FeedbackRecord } from './feedback';
import { Run } from './run';
import { Task } from './task';

export interface SessionSummary {
  session_id: string;
  agent_id: string;
  agent_name: string;
  /** Caller-supplied key. Evaluation runs use `eval:{suite}:{tag}:{case}:{repeat}`. */
  external_id: string | null;
  runs_count: number;
  /** How many of the runs were served from the answer cache. */
  cached_runs_count: number;
  tasks_count: number;
  messages_count: number;
  errors_count: number;
  first_message: string | null;
  last_message: string | null;
  created_at: string;
  /** Last activity: moved by every run, and the order of the conversation list. */
  updated_at: string;
  votes_up: number;
  votes_down: number;
  /** Every feedback report on the session, with or without a vote. */
  feedback_count: number;
  /** The sentiment analysis of the conversation, or `null` when it has none. */
  assessment: SessionAssessment | null;
}

/**
 * A condition on a session's feedback: a vote, any or no feedback at all, a
 * comment or an attachment.
 */
export type SessionFeedbackCondition = 'up' | 'down' | 'any' | 'none' | 'comment' | 'attachment';

/**
 * The conversation list's filters beyond the positional ones of
 * `AgentService.getSessions`. A list holds conditions of which any may match;
 * the groups must all match. `analysed: false` keeps the conversations
 * without an assessment and cannot be combined with `sentiment`, `outcome`
 * or `issue`, which select analysed ones. `cached` keeps the conversations
 * with (`true`) or without (`false`) an answer served from the answer cache.
 */
export interface SessionFilters {
  feedback?: SessionFeedbackCondition[];
  sentiment?: Sentiment[];
  outcome?: Outcome[];
  issue?: IssueKind[];
  analysed?: boolean;
  cached?: boolean;
}

export interface SessionDetails {
  session_id: string;
  messages: ChatMessage[];
  runs: Run[];
  tasks: Task[];
  /** The session's feedback, oldest first. */
  feedback: FeedbackRecord[];
  /** The sentiment analysis of the conversation, or `null` when it has none. */
  assessment: SessionAssessment | null;
}
