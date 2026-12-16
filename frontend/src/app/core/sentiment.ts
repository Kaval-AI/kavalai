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

import { BadgeTone } from '../ui';

/** The values of an assessment, in the order the server's choices list them. */
export const SENTIMENTS = ['positive', 'neutral', 'negative', 'mixed'] as const;
export const OUTCOMES = ['resolved', 'partially_resolved', 'unresolved', 'abandoned', 'unclear'] as const;
export const ISSUE_KINDS = [
  'wrong_answer',
  'incomplete',
  'misunderstood',
  'refused',
  'tone',
  'error',
  'frustration',
  'other',
] as const;

/** A value of the API as a label: `partially_resolved` → `Partially resolved`. */
export function humanise(value: string): string {
  const words = value.replace(/_/g, ' ');
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/** The badge tone of a sentiment; an unknown one is neutral. */
export function sentimentTone(sentiment: string): BadgeTone {
  switch (sentiment) {
    case 'positive':
      return 'success';
    case 'negative':
      return 'error';
    case 'mixed':
      return 'warning';
    case 'neutral':
      return 'muted';
    default:
      return 'neutral';
  }
}

/** A score from -1 to 1 with its sign, e.g. `+0.40`, `−0.75`, or `—` without one. */
export function formatScore(score: number | null | undefined): string {
  if (score === null || score === undefined) return '—';
  const fixed = Math.abs(score).toFixed(2);
  if (score > 0) return `+${fixed}`;
  if (score < 0) return `−${fixed}`;
  return fixed;
}

/** The entries of a count map, largest first, then by name. */
export function rankCounts(counts: Record<string, number>): { name: string; count: number }[] {
  return Object.entries(counts)
    .map(([name, count]) => ({ name, count }))
    .sort((a, b) => b.count - a.count || a.name.localeCompare(b.name));
}

/** A sentiment's part of the assessed conversations: its count and its fraction of them. */
export interface SentimentShare {
  name: string;
  label: string;
  count: number;
  share: number;
}

/**
 * Every sentiment with its count and share, in the order of `SENTIMENTS` (a
 * sentiment the server adds later comes last), zeros included.
 */
export function sentimentShares(counts: Record<string, number>): SentimentShare[] {
  const total = Object.values(counts).reduce((sum, n) => sum + n, 0);
  const known: readonly string[] = SENTIMENTS;
  const names = [...known, ...Object.keys(counts).filter((name) => !known.includes(name))];
  return names.map((name) => {
    const count = counts[name] ?? 0;
    return { name, label: humanise(name), count, share: total ? count / total : 0 };
  });
}
