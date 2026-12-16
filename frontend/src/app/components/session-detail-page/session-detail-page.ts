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
import { formatDuration } from '../../core/format';
import { Component, DestroyRef, OnInit, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { DatePipe, DecimalPipe, NgTemplateOutlet } from '@angular/common';
import { ActivatedRoute, RouterLink } from '@angular/router';
import { AgentService } from '../../services/agent-service';
import { AnalysisService } from '../../services/analysis-service';
import { ProjectService } from '../../services/project-service';
import { UserService } from '../../services/user-service';
import { AssessmentIssue, SessionAssessment } from '../../models/analysis';
import { ChatMessage } from '../../models/chat-message';
import { FeedbackRecord } from '../../models/feedback';
import { LLMCallStat } from '../../models/llm-call-stat';
import { Run } from '../../models/run';
import { SessionDetails } from '../../models/session';
import { Task } from '../../models/task';
import { FeedbackItem } from '../feedback-item/feedback-item';
import { JsonTreeComponent } from '../json-tree/json-tree';
import { RunModelCalls } from '../run-model-calls/run-model-calls';
import { TasksList } from '../tasks-list/tasks-list';
import { TaskTimelineChart } from '../task-timeline-chart/task-timeline-chart';
import { errorMessage } from '../../core/http-error';
import { formatScore, humanise, sentimentTone } from '../../core/sentiment';
import {
  UiAlert,
  UiBadge,
  UiButton,
  UiCard,
  UiCopyButton,
  UiDialog,
  UiEmptyState,
  UiInfo,
  UiLoading,
  UiPageHeader,
  UiSpinner,
  UiStat,
  UiStats,
} from '../../ui';

/**
 * One run of the conversation as the page shows it: the run, its position
 * (1-based, in the order the runs started), the messages it recorded, the
 * names of the steps it ran (top-level tasks, in execution order), its tasks,
 * the number of errors they recorded and the feedback given on its answer.
 */
export interface RunBlock {
  run: Run;
  index: number;
  messages: ChatMessage[];
  steps: string[];
  tasks: Task[];
  errors: number;
  feedback: FeedbackRecord[];
}

/**
 * Up to this many runs, a conversation opens with every run's steps and model
 * calls shown; beyond it only the latest run's are, since each run's model
 * calls are a request of their own.
 */
export const OPEN_ALL_RUNS = 3;

/** The JSON shown in the dialog: which of a run's payloads, and the value. */
interface JsonView {
  title: string;
  data: unknown;
}

function byCreated(a: { created_at: string }, b: { created_at: string }): number {
  return new Date(a.created_at).getTime() - new Date(b.created_at).getTime();
}

function hasText(message: ChatMessage): boolean {
  return !!message.content && message.content.trim().length > 0;
}

const NO_ISSUES: AssessmentIssue[] = [];

/**
 * The transcript of one conversation, grouped by run. Each run is a card with
 * its metadata, the messages it recorded and the way to what lies behind it:
 * its tasks, its model calls and its input, output and context as JSON.
 *
 * The Assessment card above the runs is what the sentiment analysis recorded
 * about the conversation; an issue that names a run is also shown in that
 * run, beside its feedback. Owners and administrators may analyse the
 * conversation (again) on demand, which is a model call billed to the
 * project's key.
 */
@Component({
  selector: 'app-session-detail-page',
  imports: [
    DatePipe,
    DecimalPipe,
    NgTemplateOutlet,
    RouterLink,
    FeedbackItem,
    JsonTreeComponent,
    RunModelCalls,
    TasksList,
    TaskTimelineChart,
    UiAlert,
    UiBadge,
    UiButton,
    UiCard,
    UiCopyButton,
    UiDialog,
    UiEmptyState,
    UiInfo,
    UiLoading,
    UiPageHeader,
    UiSpinner,
    UiStat,
    UiStats,
  ],
  templateUrl: './session-detail-page.html',
  styleUrl: './session-detail-page.css',
})
export class SessionDetailPage implements OnInit {
  private readonly route = inject(ActivatedRoute);
  private readonly agentService = inject(AgentService);
  private readonly userService = inject(UserService);
  private readonly projectService = inject(ProjectService);
  private readonly analysisService = inject(AnalysisService);
  private readonly destroyRef = inject(DestroyRef);

  readonly sessionId = signal<string | null>(null);
  readonly projectId = signal<string | null>(null);
  readonly runs = signal<RunBlock[]>([]);
  /** The runs whose steps and model calls are shown. */
  readonly expanded = signal<ReadonlySet<string>>(new Set());
  /**
   * The model calls of the runs whose list has loaded, by run. The timeline
   * draws them, so a run that was never opened shows its steps alone.
   */
  readonly calls = signal<Readonly<Record<string, LLMCallStat[]>>>({});
  readonly unassigned = signal<ChatMessage[]>([]);
  /** Feedback on the whole conversation, or on a run the session no longer lists. */
  readonly conversationFeedback = signal<FeedbackRecord[]>([]);
  readonly loading = signal(false);
  readonly error = signal('');
  readonly json = signal<JsonView | null>(null);

  readonly assessment = signal<SessionAssessment | null>(null);
  /** Whether the user may analyse the conversation: an administrator or an owner of the project. */
  readonly canAnalyse = signal(false);
  readonly analysing = signal(false);
  readonly analyseError = signal('');
  /** The assessment's issues by the run they name. */
  readonly issuesByRun = computed(() => {
    const byRun: Record<string, AssessmentIssue[]> = {};
    for (const issue of this.assessment()?.issues ?? []) {
      if (issue.run_id) (byRun[issue.run_id] ??= []).push(issue);
    }
    return byRun;
  });
  readonly humanise = humanise;
  readonly sentimentTone = sentimentTone;
  readonly formatScore = formatScore;

  readonly shortId = computed(() => this.sessionId()?.slice(0, 8) ?? '');
  readonly empty = computed(
    () => this.runs().length === 0 && this.unassigned().length === 0 && this.conversationFeedback().length === 0
  );
  readonly formatDuration = formatDuration;

  ngOnInit(): void {
    this.route.paramMap.pipe(takeUntilDestroyed(this.destroyRef)).subscribe((params) => {
      this.sessionId.set(params.get('sessionId'));
      this.load();
    });

    this.userService.userDetails.pipe(takeUntilDestroyed(this.destroyRef)).subscribe((user) => {
      const id = user?.active_project_id && user.active_project_id !== 'None' ? user.active_project_id : null;
      if (id === this.projectId()) return;
      this.projectId.set(id);
      this.loadRole();
      this.load();
    });
  }

  /** Whether the user may analyse: administrators always, others when they own the project. */
  private loadRole(): void {
    const projectId = this.projectId();
    this.canAnalyse.set(this.userService.getIsAdmin());
    if (!projectId || this.canAnalyse()) return;
    this.projectService.getAll().subscribe({
      next: (projects) => this.canAnalyse.set(projects.find((p) => p.id === projectId)?.role === 'owner'),
      // The role is unknown, so the button stays hidden; the server would refuse a viewer anyway.
      error: () => this.canAnalyse.set(false),
    });
  }

  /** Analyse the conversation now and show the new assessment. */
  analyse(): void {
    const projectId = this.projectId();
    const sessionId = this.sessionId();
    if (!projectId || !sessionId || this.analysing()) return;
    this.analysing.set(true);
    this.analyseError.set('');
    this.analysisService.analyseSession(projectId, sessionId).subscribe({
      next: (assessment) => {
        this.analysing.set(false);
        this.assessment.set(assessment);
      },
      error: (err) => {
        this.analysing.set(false);
        this.analyseError.set(errorMessage(err, 'The conversation could not be analysed.'));
      },
    });
  }

  issuesOf(runId: string): AssessmentIssue[] {
    return this.issuesByRun()[runId] ?? NO_ISSUES;
  }

  /** The position of a run on the page, or `null` when the session no longer lists it. */
  runIndex(runId: string): number | null {
    return this.runs().find((b) => b.run.id === runId)?.index ?? null;
  }

  /** Bring a run's card into view, from an issue that names it. */
  scrollToRun(runId: string): void {
    document.getElementById(`run-${runId}`)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  load(): void {
    const projectId = this.projectId();
    const sessionId = this.sessionId();
    if (!projectId || !sessionId) return;
    this.loading.set(true);
    this.error.set('');
    this.agentService.getSessionDetails(projectId, sessionId).subscribe({
      next: (details) => {
        this.group(details);
        this.loading.set(false);
      },
      error: (err) => {
        this.error.set(errorMessage(err, 'The conversation could not be loaded.'));
        this.loading.set(false);
      },
    });
  }

  showJson(title: string, data: unknown): void {
    this.json.set({ title, data });
  }

  closeJson(): void {
    this.json.set(null);
  }

  /**
   * A message's content as indented JSON when it is a JSON object or array
   * (a workflow's structured answer), otherwise `null`.
   */
  prettyJson(content: string): string | null {
    const text = content.trim();
    if (!text.startsWith('{') && !text.startsWith('[')) return null;
    try {
      return JSON.stringify(JSON.parse(text), null, 2);
    } catch {
      return null;
    }
  }

  private group(details: SessionDetails): void {
    this.assessment.set(details.assessment ?? null);
    this.analyseError.set('');
    const runIds = new Set(details.runs.map((r) => r.id));
    const messages = details.messages.filter(hasText).sort(byCreated);
    const feedback = [...(details.feedback ?? [])].sort(byCreated);
    this.runs.set(
      [...details.runs].sort(byCreated).map((run, i) => {
        const tasks = details.tasks.filter((t) => t.run_id === run.id);
        return {
          run,
          index: i + 1,
          messages: messages.filter((m) => m.run_id === run.id),
          steps: stepNames(tasks),
          tasks,
          errors: tasks.reduce((sum, t) => sum + (t.errors?.length ?? 0), 0),
          feedback: feedback.filter((f) => f.run_id === run.id),
        };
      })
    );
    this.unassigned.set(messages.filter((m) => !m.run_id || !runIds.has(m.run_id)));
    this.conversationFeedback.set(feedback.filter((f) => !f.run_id || !runIds.has(f.run_id)));
    const blocks = this.runs();
    const open = blocks.length <= OPEN_ALL_RUNS ? blocks : blocks.slice(-1);
    this.expanded.set(new Set(open.map((b) => b.run.id)));
  }

  isExpanded(runId: string): boolean {
    return this.expanded().has(runId);
  }

  callsOf(runId: string): LLMCallStat[] {
    return this.calls()[runId] ?? NO_CALLS;
  }

  setCalls(runId: string, calls: LLMCallStat[]): void {
    this.calls.update((all) => ({ ...all, [runId]: calls }));
  }

  toggle(runId: string): void {
    const next = new Set(this.expanded());
    if (next.has(runId)) {
      next.delete(runId);
    } else {
      next.add(runId);
    }
    this.expanded.set(next);
  }
}

const NO_CALLS: LLMCallStat[] = [];

/** The distinct names of a run's top-level steps, in the order they ran. */
function stepNames(tasks: Task[]): string[] {
  const order = (t: Task) => t.seq ?? Number.MAX_SAFE_INTEGER;
  const names = tasks
    .filter((t) => !t.parent_task_name)
    .sort((a, b) => order(a) - order(b) || byCreated(a, b))
    .map((t) => t.name || t.id);
  return [...new Set(names)];
}
