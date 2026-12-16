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
import { Component, DestroyRef, ElementRef, OnInit, computed, inject, signal, viewChild } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { DatePipe, DecimalPipe } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { ActivatedRoute, Router } from '@angular/router';
import { AgentService } from '../../services/agent-service';
import { UserService } from '../../services/user-service';
import { SessionFeedbackCondition, SessionFilters, SessionSummary } from '../../models/session';
import { Agent } from '../../models/agent';
import { errorMessage } from '../../core/http-error';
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
  UiMenu,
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

/**
 * The feedback conditions of a `feedback` query value (`down`, `up,none`), in
 * the panel's order; unknown and repeated values are dropped.
 */
export function parseFeedbackParam(value: string | null | undefined): SessionFeedbackCondition[] {
  const given = new Set((value ?? '').split(',').map((v) => v.trim()));
  return FEEDBACK_OPTIONS.map((o) => o.value).filter((v) => given.has(v));
}

/**
 * The conversations of the active project, latest activity first. The filters
 * narrow the list on the server; a row opens its conversation.
 *
 * The toolbar holds the everyday filters, each applied as it changes (the
 * text ones on Enter or Search). **More filters** opens a panel of further
 * groups — today one, Feedback — whose checked conditions are OR-combined
 * within a group and are shown as removable chips under the toolbar. A
 * group is a `fieldset` of its own in the panel's grid, so another group sits
 * beside it without changing the rest.
 *
 * The feedback conditions are kept in the address as `?feedback=up,none`
 * (comma-separated, any of `up`, `down`, `any`, `none`, `comment`,
 * `attachment`), so the Overview and the Feedback page link straight to a
 * filtered list. Changing them replaces the address rather than adding a
 * history entry.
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
    UiMenu,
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
  /** The feedback conditions the list is narrowed to, any of which matches. */
  readonly feedback = signal<SessionFeedbackCondition[]>([]);
  readonly moreOpen = signal(false);
  /** How many conditions the "More filters" panel holds, shown on its button. */
  readonly extraCount = computed(() => this.feedback().length);
  readonly activeFeedback = computed(() => FEEDBACK_OPTIONS.filter((o) => this.feedback().includes(o.value)));
  private readonly moreButton = viewChild<ElementRef<HTMLButtonElement>>('moreButton');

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
      const feedback = parseFeedbackParam(params['feedback']);
      if (feedback.join(',') !== this.feedback().join(',')) {
        this.feedback.set(feedback);
        this.load();
      }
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
    if (this.feedback().length) {
      this.feedback.set([]);
      this.writeQuery();
    }
    this.load();
  }

  /** The filters of the "More filters" panel, as the API takes them. */
  private extraFilters(): SessionFilters {
    const feedback = this.feedback();
    return feedback.length ? { feedback } : {};
  }

  toggleMore(): void {
    this.moreOpen.update((open) => !open);
  }

  /** Close the panel; after Escape, focus returns to its button. */
  closeMore(refocus = false): void {
    if (!this.moreOpen()) return;
    this.moreOpen.set(false);
    if (refocus) this.moreButton()?.nativeElement.focus();
  }

  /** Close the panel when focus leaves the element that holds it and its button. */
  closeOnFocusOut(event: FocusEvent): void {
    const container = event.currentTarget as HTMLElement;
    if (!container.contains(event.relatedTarget as Node | null)) this.closeMore();
  }

  toggleFeedback(condition: SessionFeedbackCondition, checked: boolean): void {
    const others = this.feedback().filter((v) => v !== condition);
    this.setFeedback(checked ? [...others, condition] : others);
  }

  removeFeedback(condition: SessionFeedbackCondition): void {
    this.setFeedback(this.feedback().filter((v) => v !== condition));
  }

  clearFeedback(): void {
    this.setFeedback([]);
  }

  /** Apply feedback conditions: in the panel's order, into the address, then the list. */
  private setFeedback(conditions: SessionFeedbackCondition[]): void {
    this.feedback.set(parseFeedbackParam(conditions.join(',')));
    this.writeQuery();
    this.load();
  }

  private writeQuery(): void {
    const feedback = this.feedback().join(',');
    this.router.navigate([], {
      relativeTo: this.route,
      queryParams: { feedback: feedback || null },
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
