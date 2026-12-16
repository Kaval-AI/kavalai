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

import { formatScore, humanise, rankCounts, sentimentShares, sentimentTone } from './sentiment';

describe('sentiment helpers', () => {
  it('turns an API value into a label', () => {
    expect(humanise('partially_resolved')).toBe('Partially resolved');
    expect(humanise('tone')).toBe('Tone');
    expect(humanise('')).toBe('');
  });

  it('gives each sentiment the tone of its badge', () => {
    expect(sentimentTone('positive')).toBe('success');
    expect(sentimentTone('negative')).toBe('error');
    expect(sentimentTone('mixed')).toBe('warning');
    expect(sentimentTone('neutral')).toBe('muted');
    expect(sentimentTone('ecstatic')).toBe('neutral');
  });

  it('shows a score with its sign', () => {
    expect(formatScore(0.4)).toBe('+0.40');
    expect(formatScore(-0.75)).toBe('−0.75');
    expect(formatScore(0)).toBe('0.00');
    expect(formatScore(null)).toBe('—');
    expect(formatScore(undefined)).toBe('—');
  });

  it('ranks counts, largest first and then by name', () => {
    expect(rankCounts({ tone: 1, wrong_answer: 3, incomplete: 1 })).toEqual([
      { name: 'wrong_answer', count: 3 },
      { name: 'incomplete', count: 1 },
      { name: 'tone', count: 1 },
    ]);
    expect(rankCounts({})).toEqual([]);
  });

  it('shares out the sentiments in their order, zeros and unknown ones included', () => {
    expect(sentimentShares({ negative: 1, positive: 3, ecstatic: 0 })).toEqual([
      { name: 'positive', label: 'Positive', count: 3, share: 0.75 },
      { name: 'neutral', label: 'Neutral', count: 0, share: 0 },
      { name: 'negative', label: 'Negative', count: 1, share: 0.25 },
      { name: 'mixed', label: 'Mixed', count: 0, share: 0 },
      { name: 'ecstatic', label: 'Ecstatic', count: 0, share: 0 },
    ]);
    expect(sentimentShares({}).every((s) => s.share === 0)).toBeTrue();
  });
});
