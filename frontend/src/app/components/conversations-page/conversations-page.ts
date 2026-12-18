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
import { Component, DestroyRef, OnInit, WritableSignal, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { DatePipe, DecimalPipe } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { ActivatedRoute, Router } from '@angular/router';
import { AgentService } from '../../services/agent-service';
import { UserService } from '../../services/user-service';
import { SessionFeedbackCondition, SessionFilters, SessionSummary } from '../../models/session';
import { IssueKind, Outcome, Sentiment } from '../../models/analysis';
import { Agent } from '../../models/agent';
import { errorMessage } from '../../core/http-error';
import { humanise, sentimentTone } from '../../core/sentiment';
import {
  UiAlert,
  UiBadge,
  UiButton,
  UiCard,
  UiChip,
  UiCopyButton,
  UiEmptyState,
  UiField,
  UiLoading,
  UiPageHeader,
  UiSpinner,
  UiTable,
  UiToolbar,
} from '../../ui';

/** Sessions fetched per request; "Load more" asks for the next page. */
const PAGE_SIZE = 20;

/** A `datetime-local` value (local time, minutes) for `date`. */
function toLocalInput(date: Date): string {
  const offset = date.getTimezoneOffset() * 60000;
  return new Date(date.getTime() - offset).toISOString().slice(0, 16);
}

/** The default window: from the start of the day a week ago to the end of today. */
function defaultWindow(): { start: string; end: string } {
  const start = new Date();
  start.setDate(start.getDate() - 7);
  start.setHours(0, 0, 0, 0);
  const end = new Date();
  end.setHours(23, 59, 59, 999);
  return { start: toLocalInput(start), end: toLocalInput(end) };
}

/** A condition of the "More filters" panel: its query value, its words and its icon. */
export interface FilterOption<T extends string> {
  value: T;
  label: string;
  icon: string;
}

/** The feedback conditions the "More filters" panel offers, in its order. */
export const FEEDBACK_OPTIONS: FilterOption<SessionFeedbackCondition>[] = [
  { value: 'up', label: 'Thumbs up', icon: 'fa-solid fa-thumbs-up' },
  { value: 'down', label: 'Thumbs down', icon: 'fa-solid fa-thumbs-down' },
  { value: 'any', label: 'Any feedback', icon: 'fa-solid fa-comment-dots' },
  { value: 'none', label: 'No feedback', icon: 'fa-regular fa-comment' },
  { value: 'comment', label: 'With comment', icon: 'fa-solid fa-comment' },
  { value: 'attachment', label: 'With screenshot', icon: 'fa-solid fa-image' },
];

/** The sentiments the Sentiment group offers. */
export const SENTIMENT_OPTIONS: FilterOption<Sentiment>[] = [
  { value: 'positive', label: 'Positive', icon: 'fa-regular fa-face-smile' },
  { value: 'neutral', label: 'Neutral', icon: 'fa-regular fa-face-meh' },
  { value: 'negative', label: 'Negative', icon: 'fa-regular fa-face-frown' },
  { value: 'mixed', label: 'Mixed', icon: 'fa-solid fa-scale-balanced' },
];

/** The outcomes the Sentiment group offers. */
export const OUTCOME_OPTIONS: FilterOption<Outcome>[] = [
  { value: 'resolved', label: 'Resolved', icon: 'fa-solid fa-circle-check' },
  { value: 'partially_resolved', label: 'Partially resolved', icon: 'fa-solid fa-circle-half-stroke' },
  { value: 'unresolved', label: 'Unresolved', icon: 'fa-solid fa-circle-xmark' },
  { value: 'abandoned', label: 'Abandoned', icon: 'fa-solid fa-person-walking-arrow-right' },
  { value: 'unclear', label: 'Unclear', icon: 'fa-solid fa-circle-question' },
];

/** The kinds of issue the Sentiment group offers. */
export const ISSUE_OPTIONS: FilterOption<IssueKind>[] = [
  { value: 'wrong_answer', label: 'Wrong answer', icon: 'fa-solid fa-xmark' },
  { value: 'incomplete', label: 'Incomplete', icon: 'fa-solid fa-ellipsis' },
  { value: 'misunderstood', label: 'Misunderstood', icon: 'fa-solid fa-question' },
  { value: 'refused', label: 'Refused', icon: 'fa-solid fa-ban' },
  { value: 'tone', label: 'Tone', icon: 'fa-solid fa-volume-high' },
  { value: 'error', label: 'Error', icon: 'fa-solid fa-bug' },
  { value: 'frustration', label: 'Frustration', icon: 'fa-solid fa-face-angry' },
  { value: 'other', label: 'Other', icon: 'fa-solid fa-tag' },
];

/** Whether a conversation has an assessment: either (`null`), analysed, or not. */
export const ANALYSED_OPTIONS: { value: boolean | null; label: string; testid: string }[] = [
  { value: null, label: 'Any', testid: 'analysed-any' },
  { value: true, label: 'Analysed', testid: 'analysed-yes' },
  { value: false, label: 'Not analysed', testid: 'analysed-no' },
];

/** Whether a conversation has an answer served from the answer cache: either (`null`), with, or without. */
export const CACHED_OPTIONS: { value: boolean | null; label: string; testid: string }[] = [
  { value: null, label: 'Any', testid: 'cached-any' },
  { value: true, label: 'Served from cache', testid: 'cached-yes' },
  { value: false, label: 'Never from cache', testid: 'cached-no' },
];

/**
 * The values of a comma-separated query value (`up,none`) that `options`
 * offers, in their order; unknown and repeated values are dropped.
 */
export function parseListParam<T extends string>(value: string | null | undefined, options: FilterOption<T>[]): T[] {
  const given = new Set((value ?? '').split(',').map((v) => v.trim()));
  return options.map((o) => o.value).filter((v) => given.has(v));
}

/** The feedback conditions of a `feedback` query value (`down`, `up,none`). */
export function parseFeedbackParam(value: string | null | undefined): SessionFeedbackCondition[] {
  return parseListParam(value, FEEDBACK_OPTIONS);
}

/** An `analysed` or `cached` query value: `true`, `false`, or anything else for either. */
export function parseAnalysedParam(value: string | null | undefined): boolean | null {
  return value === 'true' ? true : value === 'false' ? false : null;
}

/** The groups of the "More filters" panel that are lists of conditions, any of which matches. */
type ListGroup = 'feedback' | 'sentiment' | 'outcome' | 'issue';

/** A list of the panel's conditions; the value type is erased so the lists share one loop. */
interface ConditionList {
  values: WritableSignal<string[]>;
  options: FilterOption<string>[];
  name: string;
}

/** An active condition of the panel, shown as a removable chip. */
export interface FilterChip {
  group: string;
  label: string;
  remove: () => void;
}

/**
 * The conversations of the active project, latest activity first. The filters
 * narrow the list on the server; a row opens its conversation.
 *
 * The toolbar holds the everyday filters, each applied as it changes (the
 * text ones on Enter or Search). **More filters** shows a panel of further
 * conditions beneath the toolbar — Feedback, and the lists of the sentiment
 * analysis — whose checked conditions are OR-combined within a list and
 * AND-combined across lists, and are shown as removable chips. Each list is
 * a `fieldset`, a column of the panel.
 *
 * The conditions are kept in the address, comma-separated:
 * `?feedback=up,none` (any of `up`, `down`, `any`, `none`, `comment`,
 * `attachment`), `?sentiment=negative,mixed`, `?outcome=unresolved`,
 * `?issue=wrong_answer` and `?analysed=true|false`, so the Overview and the
 * Feedback page link straight to a filtered list. Changing them replaces the
 * address rather than adding a history entry. "Not analysed" excludes the
 * sentiment, outcome and issue conditions, which select analysed
 * conversations, so choosing either clears the other.
 *
 * The list endpoint has no total for the current page window, so paging is
 * "Load more": a page shorter than `PAGE_SIZE` is the last one.
 */
@Component({
  selector: 'app-conversations-page',
  imports: [
    DatePipe,
    DecimalPipe,
    FormsModule,
    UiAlert,
    UiBadge,
    UiButton,
    UiCard,
    UiChip,
    UiCopyButton,
    UiEmptyState,
    UiField,
    UiLoading,
    UiPageHeader,
    UiSpinner,
    UiTable,
    UiToolbar,
  ],
  templateUrl: './conversations-page.html',
  styleUrl: './conversations-page.css',
})
export class ConversationsPage implements OnInit {
  private readonly agentService = inject(AgentService);
  private readonly userService = inject(UserService);
  private readonly route = inject(ActivatedRoute);
  private readonly router = inject(Router);
  private readonly destroyRef = inject(DestroyRef);

  readonly projectId = signal<string | null>(null);
  readonly agents = signal<Agent[]>([]);
  readonly agentsError = signal('');
  readonly sessions = signal<SessionSummary[]>([]);
  readonly total = signal(0);
  readonly loading = signal(false);
  readonly error = signal('');
  readonly hasMore = signal(false);

  /** The agent the list is narrowed to, shown as a chip in the header. */
  readonly agent = computed(() => {
    const id = this.agentFilter();
    return id ? (this.agents().find((a) => a.id === id) ?? null) : null;
  });

  agentId = '';
  search = '';
  /** Prefix match on the session's external id — the click-through from an eval result. */
  externalId = '';
  startDate = '';
  endDate = '';
  private readonly agentFilter = signal('');
  private offset = 0;

  readonly feedbackOptions = FEEDBACK_OPTIONS;
  readonly sentimentOptions = SENTIMENT_OPTIONS;
  readonly outcomeOptions = OUTCOME_OPTIONS;
  readonly issueOptions = ISSUE_OPTIONS;
  readonly analysedOptions = ANALYSED_OPTIONS;
  readonly cachedOptions = CACHED_OPTIONS;
  readonly sentimentTone = sentimentTone;
  readonly humanise = humanise;

  /** The conditions the list is narrowed to; within a list any matches. */
  readonly feedback = signal<SessionFeedbackCondition[]>([]);
  readonly sentiment = signal<Sentiment[]>([]);
  readonly outcome = signal<Outcome[]>([]);
  readonly issue = signal<IssueKind[]>([]);
  /** Whether the conversations have an assessment; `null` for either. */
  readonly analysed = signal<boolean | null>(null);
  /** Whether the conversations have an answer served from the answer cache; `null` for either. */
  readonly cached = signal<boolean | null>(null);
  /** Each list of conditions: its values, the options it offers, and its name on a chip. */
  private readonly lists = {
    feedback: { values: this.feedback, options: FEEDBACK_OPTIONS, name: 'Feedback' },
    sentiment: { values: this.sentiment, options: SENTIMENT_OPTIONS, name: 'Sentiment' },
    outcome: { values: this.outcome, options: OUTCOME_OPTIONS, name: 'Outcome' },
    issue: { values: this.issue, options: ISSUE_OPTIONS, name: 'Issue' },
  } as Record<ListGroup, ConditionList>;

  readonly moreOpen = signal(false);
  /** The panel's active conditions, in its order. */
  readonly chips = computed<FilterChip[]>(() => {
    const chips: FilterChip[] = [];
    for (const [group, list] of Object.entries(this.lists) as [ListGroup, ConditionList][]) {
      for (const option of list.options.filter((o) => list.values().includes(o.value))) {
        chips.push({ group: list.name, label: option.label, remove: () => this.toggle(group, option.value, false) });
      }
    }
    const analysed = this.analysed();
    if (analysed !== null) {
      chips.push({ group: 'Sentiment', label: analysed ? 'Analysed' : 'Not analysed', remove: () => this.setAnalysed(null) });
    }
    const cached = this.cached();
    if (cached !== null) {
      chips.push({ group: 'Cache', label: cached ? 'Served from cache' : 'Never from cache', remove: () => this.setCached(null) });
    }
    return chips;
  });
  /** How many conditions the "More filters" panel holds, shown on its button. */
  readonly extraCount = computed(() => this.chips().length);

  constructor() {
    const window = defaultWindow();
    this.startDate = window.start;
    this.endDate = window.end;
  }

  ngOnInit(): void {
    this.route.queryParams.pipe(takeUntilDestroyed(this.destroyRef)).subscribe((params) => {
      if (params['agentId']) this.agentId = params['agentId'];
      if (params['externalId']) this.externalId = params['externalId'];
      this.agentFilter.set(this.agentId);
      const before = this.queryOf();
      for (const [group, list] of Object.entries(this.lists)) list.values.set(parseListParam(params[group], list.options));
      this.analysed.set(parseAnalysedParam(params['analysed']));
      this.cached.set(parseAnalysedParam(params['cached']));
      if (JSON.stringify(this.queryOf()) !== JSON.stringify(before)) this.load();
    });

    this.userService.userDetails.pipe(takeUntilDestroyed(this.destroyRef)).subscribe((user) => {
      const id = user?.active_project_id && user.active_project_id !== 'None' ? user.active_project_id : null;
      if (id === this.projectId()) return;
      this.projectId.set(id);
      if (id) {
        this.loadAgents();
        this.load();
      }
    });
  }

  loadAgents(): void {
    const projectId = this.projectId();
    if (!projectId) return;
    this.agentsError.set('');
    this.agentService.getAgentsByProject(projectId).subscribe({
      next: (agents) => this.agents.set(agents),
      error: (err) => this.agentsError.set(errorMessage(err, 'The agents could not be loaded.')),
    });
  }

  /** Load the first page (`reset`) or append the next one. */
  load(reset = true): void {
    const projectId = this.projectId();
    if (!projectId) return;
    if (reset) {
      this.offset = 0;
    }
    this.agentFilter.set(this.agentId);
    this.loading.set(true);
    this.error.set('');
    this.agentService
      .getSessions(
        projectId,
        this.agentId || undefined,
        this.search.trim() || undefined,
        this.startDate ? new Date(this.startDate).toISOString() : undefined,
        this.endDate ? new Date(this.endDate).toISOString() : undefined,
        PAGE_SIZE,
        this.offset,
        this.externalId.trim() || undefined,
        this.extraFilters()
      )
      .subscribe({
        next: (data: { sessions: SessionSummary[]; total_count: number }) => {
          this.sessions.set(reset ? data.sessions : [...this.sessions(), ...data.sessions]);
          this.total.set(data.total_count);
          this.hasMore.set(data.sessions.length >= PAGE_SIZE);
          this.loading.set(false);
        },
        error: (err) => {
          this.error.set(errorMessage(err, 'The conversations could not be loaded.'));
          this.loading.set(false);
        },
      });
  }

  /** Retry what failed: the first page, or the page "Load more" asked for. */
  retry(): void {
    this.load(this.offset === 0);
  }

  loadMore(): void {
    if (this.loading() || !this.hasMore()) return;
    this.offset += PAGE_SIZE;
    this.load(false);
  }

  clearFilters(): void {
    const window = defaultWindow();
    this.agentId = '';
    this.search = '';
    this.externalId = '';
    this.startDate = window.start;
    this.endDate = window.end;
    if (this.extraCount()) {
      this.resetMore();
      this.writeQuery();
    }
    this.load();
  }

  /** The filters of the "More filters" panel, as the API takes them; empty lists are left out. */
  private extraFilters(): SessionFilters {
    const filters: SessionFilters = {};
    if (this.feedback().length) filters.feedback = this.feedback();
    if (this.sentiment().length) filters.sentiment = this.sentiment();
    if (this.outcome().length) filters.outcome = this.outcome();
    if (this.issue().length) filters.issue = this.issue();
    const analysed = this.analysed();
    if (analysed !== null) filters.analysed = analysed;
    const cached = this.cached();
    if (cached !== null) filters.cached = cached;
    return filters;
  }

  toggleMore(): void {
    this.moreOpen.update((open) => !open);
  }

  /**
   * Check or uncheck a condition of a list, keeping the panel's order. A
   * sentiment, outcome or issue selects analysed conversations, so it clears
   * "Not analysed".
   */
  toggle(group: ListGroup, value: string, checked: boolean): void {
    const list = this.lists[group];
    const others = list.values().filter((v) => v !== value);
    list.values.set(parseListParam((checked ? [...others, value] : others).join(','), list.options));
    if (checked && group !== 'feedback' && this.analysed() === false) this.analysed.set(null);
    this.apply();
  }

  /** Choose analysed, not analysed (which clears the sentiment, outcome and issue conditions) or either. */
  setAnalysed(value: boolean | null): void {
    this.analysed.set(value);
    if (value === false) {
      this.sentiment.set([]);
      this.outcome.set([]);
      this.issue.set([]);
    }
    this.apply();
  }

  /** Choose conversations with an answer served from the answer cache, without one, or either. */
  setCached(value: boolean | null): void {
    this.cached.set(value);
    this.apply();
  }

  /** Clear every condition of the panel. */
  clearMore(): void {
    this.resetMore();
    this.apply();
  }

  private resetMore(): void {
    for (const list of Object.values(this.lists)) list.values.set([]);
    this.analysed.set(null);
    this.cached.set(null);
  }

  /** Put the panel's conditions into the address, then reload the list. */
  private apply(): void {
    this.writeQuery();
    this.load();
  }

  /** The panel's conditions as query values: comma-separated lists, `null` for an unset one. */
  private queryOf(): Record<string, string | null> {
    const query: Record<string, string | null> = {};
    for (const [group, list] of Object.entries(this.lists)) query[group] = list.values().join(',') || null;
    const analysed = this.analysed();
    query['analysed'] = analysed === null ? null : String(analysed);
    const cached = this.cached();
    query['cached'] = cached === null ? null : String(cached);
    return query;
  }

  private writeQuery(): void {
    this.router.navigate([], {
      relativeTo: this.route,
      queryParams: this.queryOf(),
      queryParamsHandling: 'merge',
      replaceUrl: true,
    });
  }

  open(session: SessionSummary): void {
    this.router.navigate(['/conversations', session.session_id]);
  }

  /** Whether a conversation came from an evaluation run rather than a real user. */
  isEval(session: SessionSummary): boolean {
    return !!session.external_id?.startsWith('eval:');
  }
}
