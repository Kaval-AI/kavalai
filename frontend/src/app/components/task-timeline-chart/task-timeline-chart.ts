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

import { Component, computed, input } from '@angular/core';
import { LLMCallStat } from '../../models/llm-call-stat';
import { Task } from '../../models/task';
import { formatDuration } from '../../core/format';

/**
 * What a bar stands for, which decides its colour: a step that called a model
 * (lime), one model call of such a step (dark lime), a tool (slate), a step
 * of the graph's own control flow (granite), and any step or call that failed
 * (raspberry), whatever its kind.
 */
export type TaskKind = 'model' | 'call' | 'tool' | 'flow' | 'failed';

const MODEL_NODES = new Set(['llm', 'agent', 'rag_query']);
const TOOL_NODES = new Set(['function', 'tool_call']);

export function taskKind(task: Task): TaskKind {
  if (task.errors && task.errors.length > 0) return 'failed';
  if (task.tool_uri || TOOL_NODES.has(task.node_type ?? '')) return 'tool';
  if (MODEL_NODES.has(task.node_type ?? '')) return 'model';
  return 'flow';
}

export interface TaskBox {
  id: string;
  name: string;
  kind: TaskKind;
  /** A tool call or a model call, drawn under the step that made it. */
  nested: boolean;
  /** Percentages of the run's span. */
  left: number;
  width: number;
  duration: string;
  tooltip: string;
}

/** A row before it is scaled to the axis: times in milliseconds. */
interface Entry {
  id: string;
  name: string;
  kind: TaskKind;
  nested: boolean;
  seconds: number;
  start: number;
  end: number;
  tooltip: string;
  /** Whether the step is of a type that calls a model. */
  callsModel: boolean;
}

/** A step and the rows drawn under it. */
interface Group {
  head: Entry;
  children: Entry[];
}

/** Both a task and a model call are recorded when they end. */
function timing(createdAt: string, duration: number | null | undefined) {
  const seconds = duration ?? 0;
  const end = new Date(createdAt).getTime();
  return { seconds, start: end - seconds * 1000, end };
}

function taskEntry(task: Task): Entry {
  const name = task.name || task.id;
  const time = timing(task.created_at, task.duration_seconds);
  return {
    id: task.id,
    name,
    kind: taskKind(task),
    nested: !!task.parent_task_name,
    ...time,
    tooltip: `${name}${task.node_type ? ` (${task.node_type})` : ''}: ${formatDuration(time.seconds)}`,
    callsModel: MODEL_NODES.has(task.node_type ?? ''),
  };
}

function callEntry(call: LLMCallStat): Entry {
  const time = timing(call.created_at, call.duration_seconds);
  const code = call.response_code;
  const failed = code !== null && code !== undefined && (code < 200 || code >= 300);
  const tokens =
    call.prompt_tokens === null || call.prompt_tokens === undefined
      ? ''
      : `, ${call.prompt_tokens.toLocaleString('en-US')} in / ${(call.completion_tokens ?? 0).toLocaleString('en-US')} out`;
  return {
    id: call.id,
    name: call.model,
    kind: failed ? 'failed' : 'call',
    nested: true,
    ...time,
    tooltip: `${call.model} (${call.call_type} call): ${formatDuration(time.seconds)}${tokens}`,
    callsModel: false,
  };
}

/**
 * The step a model call belongs to. A call records its run but not its step,
 * so it is placed by time: the step whose span holds the call's midpoint, or
 * failing that the nearest one. Of several that hold it — a zero-length
 * control-flow step at the boundary, a parallel branch — a step that calls a
 * model wins, then the one whose span the call fills most closely, which
 * tells apart two branches that each made one call.
 */
function ownerOf(call: Entry, steps: Group[]): Group | undefined {
  const middle = (call.start + call.end) / 2;
  const distance = ({ head }: Group) => Math.max(head.start - middle, middle - head.end, 0);
  const fit = ({ head }: Group) => {
    const shared = Math.min(head.end, call.end) - Math.max(head.start, call.start);
    const covered = Math.max(head.end, call.end) - Math.min(head.start, call.start);
    return covered > 0 ? shared / covered : 0;
  };
  return [...steps].sort(
    (a, b) =>
      distance(a) - distance(b) || Number(b.head.callsModel) - Number(a.head.callsModel) || fit(b) - fit(a),
  )[0];
}

/**
 * The run's steps on one time axis, in execution order, each followed by the
 * tool calls and model calls it made, in the order they started. A row is
 * written when its step or call finishes, so a bar starts at `created_at`
 * less the duration and ends at `created_at`.
 */
@Component({
  selector: 'app-task-timeline-chart',
  standalone: true,
  templateUrl: './task-timeline-chart.html',
  styleUrl: './task-timeline-chart.css',
})
export class TaskTimelineChart {
  readonly tasks = input<Task[]>([]);
  /** The run's model calls; without them only the steps are drawn. */
  readonly calls = input<LLMCallStat[]>([]);

  private readonly entries = computed<Entry[]>(() => {
    const groups: Group[] = [];
    for (const task of this.tasks()) {
      const entry = taskEntry(task);
      const last = groups[groups.length - 1];
      if (entry.nested && last) last.children.push(entry);
      else groups.push({ head: entry, children: [] });
    }
    if (groups.length === 0) return [];
    const steps = groups.filter((g) => !g.head.nested);
    for (const call of this.calls()) {
      const entry = callEntry(call);
      const owner = ownerOf(entry, steps);
      if (owner) owner.children.push(entry);
      else groups.push({ head: entry, children: [] });
    }
    return groups.flatMap((g) => [g.head, ...g.children.sort((a, b) => a.start - b.start)]);
  });

  private readonly first = computed(() => Math.min(...this.entries().map((e) => e.start)));

  /** From the first bar's start to the last bar's end, in seconds. */
  readonly totalSeconds = computed(() => {
    const entries = this.entries();
    if (entries.length === 0) return 0;
    return (Math.max(...entries.map((e) => e.end)) - this.first()) / 1000;
  });

  readonly boxes = computed<TaskBox[]>(() => {
    const first = this.first();
    const total = this.totalSeconds() * 1000;
    return this.entries().map((entry) => ({
      id: entry.id,
      name: entry.name,
      kind: entry.kind,
      nested: entry.nested,
      left: total === 0 ? 0 : ((entry.start - first) / total) * 100,
      width: total === 0 ? 100 : ((entry.seconds * 1000) / total) * 100,
      duration: formatDuration(entry.seconds),
      tooltip: entry.tooltip,
    }));
  });

  /** The axis labels: the start, the midpoint and the end of the run. */
  readonly ticks = computed(() => {
    const total = this.totalSeconds();
    return [0, total / 2, total].map((s, i) => (i === 0 ? '0 s' : formatDuration(s)));
  });

  readonly kinds = computed(() => {
    const present = new Set(this.boxes().map((b) => b.kind));
    return LEGEND.filter((entry) => present.has(entry.kind));
  });
}

const LEGEND: { kind: TaskKind; label: string }[] = [
  { kind: 'model', label: 'Model step' },
  { kind: 'call', label: 'Model call' },
  { kind: 'tool', label: 'Tool' },
  { kind: 'flow', label: 'Control flow' },
  { kind: 'failed', label: 'Failed' },
];
