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
import { makeFeedbackSummary } from '../../testing';
import { FEEDBACK_SERIES, coverage, percent, satisfaction, voteBars, votesLabel } from './feedback-stats';

describe('feedback stats', () => {
  it('names the two series, up votes first', () => {
    expect(FEEDBACK_SERIES.map((s) => s.label)).toEqual(['Thumbs up', 'Thumbs down']);
  });

  it('computes satisfaction as the share of up votes, and none without votes', () => {
    expect(satisfaction(makeFeedbackSummary({ votes_up: 41, votes_down: 9 }))).toBe(0.82);
    expect(satisfaction(makeFeedbackSummary({ votes_up: 0, votes_down: 0 }))).toBeNull();
  });

  it('writes a share as a whole percentage, or a dash', () => {
    expect(percent(0.8249)).toBe('82 %');
    expect(percent(1)).toBe('100 %');
    expect(percent(null)).toBe('—');
  });

  it('counts the votes in words', () => {
    expect(votesLabel(makeFeedbackSummary({ votes_up: 40, votes_down: 1 }))).toBe('41 votes');
    expect(votesLabel(makeFeedbackSummary({ votes_up: 1, votes_down: 0 }))).toBe('1 vote');
  });

  it('computes the share of conversations with a vote', () => {
    expect(coverage(makeFeedbackSummary())).toBe(0.2);
    const none = makeFeedbackSummary({ sessions: { total: 0, rated: 0, positive: 0, negative: 0, mixed: 0 } });
    expect(coverage(none)).toBeNull();
  });

  it('fills the last days with the votes of each, quiet days empty', () => {
    const summary = makeFeedbackSummary({
      by_day: [
        { date: '2026-11-10', up: 9, down: 9 },
        { date: '2026-11-22', up: 2, down: 0 },
        { date: '2026-11-24', up: 3, down: 1 },
      ],
    });
    const bars = voteBars(summary, 3, new Date('2026-11-24T22:00:00Z'));
    expect(bars).toEqual([
      { day: '2026-11-22', values: [2, 0] },
      { day: '2026-11-23', values: [0, 0] },
      { day: '2026-11-24', values: [3, 1] },
    ]);
    expect(voteBars(makeFeedbackSummary({ by_day: [] }), 7).length).toBe(7);
  });
});
