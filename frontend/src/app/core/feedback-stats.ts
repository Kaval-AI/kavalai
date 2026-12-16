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
import { FeedbackSummary } from '../models/feedback';
import { ChartBar, ChartSeries, fillDays } from '../ui';
import { CHART_COLORS } from './daily-stats';

/** Up votes at the bottom of each bar, down votes above them. */
export const FEEDBACK_SERIES: ChartSeries[] = [
  { label: 'Thumbs up', color: CHART_COLORS.verdigris },
  { label: 'Thumbs down', color: CHART_COLORS.raspberry },
];

/** The share of up votes among all votes, 0 to 1, or `null` without votes. */
export function satisfaction(summary: FeedbackSummary): number | null {
  const votes = summary.votes_up + summary.votes_down;
  return votes ? summary.votes_up / votes : null;
}

/** A share as a whole percentage, `82 %`, or a dash for none. */
export function percent(share: number | null): string {
  return share === null ? '—' : `${Math.round(share * 100)} %`;
}

/** `41 votes`, `1 vote`. */
export function votesLabel(summary: FeedbackSummary): string {
  const votes = summary.votes_up + summary.votes_down;
  return `${votes} ${votes === 1 ? 'vote' : 'votes'}`;
}

/** The share of the range's conversations with at least one vote, or `null` with none. */
export function coverage(summary: FeedbackSummary): number | null {
  return summary.sessions.total ? summary.sessions.rated / summary.sessions.total : null;
}

/**
 * Up and down votes per day over the `days` days ending on `today` (UTC
 * dates, as the summary groups them), a quiet day as a bar of nothing.
 */
export function voteBars(summary: FeedbackSummary, days: number, today: Date = new Date()): ChartBar[] {
  const end = new Date(Date.UTC(today.getUTCFullYear(), today.getUTCMonth(), today.getUTCDate()));
  const start = new Date(end);
  start.setUTCDate(start.getUTCDate() - (days - 1));
  const rows = summary.by_day.map((d) => ({ day: d.date.slice(0, 10), values: [d.up, d.down] }));
  return fillDays(rows, start, end, () => ({ day: '', values: [0, 0] }));
}
