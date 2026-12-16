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
import { DecimalPipe } from '@angular/common';
import { Component, DestroyRef, OnInit, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { FormsModule } from '@angular/forms';
import { Subscription } from 'rxjs';
import { coverage, percent, satisfaction, votesLabel } from '../../core/feedback-stats';
import { errorMessage } from '../../core/http-error';
import { Agent } from '../../models/agent';
import { FeedbackFilters, FeedbackRecord, FeedbackSummary, FeedbackSummaryFilters, FeedbackVote } from '../../models/feedback';
import { AgentService } from '../../services/agent-service';
import { FeedbackService } from '../../services/feedback-service';
import { UserService } from '../../services/user-service';
import {
  UiAlert,
  UiButton,
  UiCard,
  UiChip,
  UiEmptyState,
  UiField,
  UiLoading,
  UiPageHeader,
  UiSpinner,
  UiStat,
  UiStats,
  UiToolbar,
} from '../../ui';
import { FeedbackItem } from '../feedback-item/feedback-item';

/** Reports fetched per request; "Load more" asks for the next page. */
const PAGE_SIZE = 20;

/** The default window, in days: feedback is sparse, so a month rather than the conversations' week. */
export const FEEDBACK_WINDOW_DAYS = 30;

/** A `datetime-local` value (local time, minutes) for `date`. */
function toLocalInput(date: Date): string {
  const offset = date.getTimezoneOffset() * 60000;
  return new Date(date.getTime() - offset).toISOString().slice(0, 16);
}

/** From the start of the day `FEEDBACK_WINDOW_DAYS` ago to the end of today. */
function defaultWindow(): { start: string; end: string } {
  const start = new Date();
  start.setDate(start.getDate() - FEEDBACK_WINDOW_DAYS);
  start.setHours(0, 0, 0, 0);
  const end = new Date();
  end.setHours(23, 59, 59, 999);
  return { start: toLocalInput(start), end: toLocalInput(end) };
}

function isoOrUndefined(local: string): string | undefined {
  return local ? new Date(local).toISOString() : undefined;
}

/**
 * The feedback people reported about the active project's conversations,
 * newest first, with the figures of the same agent and time window above the
 * list. Agent and dates narrow both; the vote, comment, screenshot and text
 * filters narrow the list only, since the figures count every report. Paging
 * is "Load more", as on the conversations page.
 *
 * Reports from evaluation runs (`eval:` sessions) are left out, as the API
 * does by default: they grade the agent, they are not what people said.
 */
@Component({
  selector: 'app-feedback-page',
  imports: [
    DecimalPipe,
    FormsModule,
    FeedbackItem,
    UiAlert,
    UiButton,
    UiCard,
    UiChip,
    UiEmptyState,
    UiField,
    UiLoading,
    UiPageHeader,
    UiSpinner,
    UiStat,
    UiStats,
    UiToolbar,
  ],
  templateUrl: './feedback-page.html',
  styleUrl: './feedback-page.css',
})
export class FeedbackPage implements OnInit {
  private readonly agentService = inject(AgentService);
  private readonly feedbackService = inject(FeedbackService);
  private readonly userService = inject(UserService);
  private readonly destroyRef = inject(DestroyRef);

  readonly projectId = signal<string | null>(null);
  readonly agents = signal<Agent[]>([]);
  readonly agentsError = signal('');

  readonly items = signal<FeedbackRecord[]>([]);
  readonly total = signal(0);
  readonly loading = signal(false);
  readonly error = signal('');
  readonly hasMore = computed(() => this.items().length < this.total());

  readonly summary = signal<FeedbackSummary | null>(null);
  readonly summaryLoading = signal(false);
  readonly summaryError = signal('');

  readonly satisfaction = computed(() => {
    const summary = this.summary();
    return summary ? percent(satisfaction(summary)) : '';
  });
  readonly votes = computed(() => {
    const summary = this.summary();
    return summary ? votesLabel(summary) : '';
  });
  readonly coverage = computed(() => {
    const summary = this.summary();
    return summary ? `of ${summary.sessions.total} conversations, ${percent(coverage(summary))}` : '';
  });

  /** The agent the page is narrowed to, shown as a chip in the header. */
  readonly agent = computed(() => {
    const id = this.agentFilter();
    return id ? (this.agents().find((a) => a.id === id) ?? null) : null;
  });

  agentId = '';
  startDate = '';
  endDate = '';
  vote: '' | FeedbackVote = '';
  withComment = false;
  withScreenshot = false;
  search = '';
  private readonly agentFilter = signal('');
  private offset = 0;
  private listSubscription: Subscription | null = null;
  private summarySubscription: Subscription | null = null;

  constructor() {
    const window = defaultWindow();
    this.startDate = window.start;
    this.endDate = window.end;
  }

  ngOnInit(): void {
    this.userService.userDetails.pipe(takeUntilDestroyed(this.destroyRef)).subscribe((user) => {
      const id = user?.active_project_id && user.active_project_id !== 'None' ? user.active_project_id : null;
      if (id === this.projectId()) return;
      this.projectId.set(id);
      if (id) {
        this.loadAgents();
        this.applyRange();
      }
    });
    this.destroyRef.onDestroy(() => {
      this.listSubscription?.unsubscribe();
      this.summarySubscription?.unsubscribe();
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

  /** The agent or the dates changed: both the figures and the list follow. */
  applyRange(): void {
    this.agentFilter.set(this.agentId);
    this.loadSummary();
    this.load();
  }

  private rangeFilters(): FeedbackSummaryFilters {
    return {
      agentId: this.agentId || undefined,
      start: isoOrUndefined(this.startDate),
      end: isoOrUndefined(this.endDate),
    };
  }

  private listFilters(): FeedbackFilters {
    return {
      ...this.rangeFilters(),
      votes: this.vote ? [this.vote] : undefined,
      hasComment: this.withComment || undefined,
      hasAttachments: this.withScreenshot || undefined,
      search: this.search.trim() || undefined,
    };
  }

  loadSummary(): void {
    const projectId = this.projectId();
    if (!projectId) return;
    this.summarySubscription?.unsubscribe();
    this.summaryLoading.set(true);
    this.summaryError.set('');
    this.summarySubscription = this.feedbackService.getSummary(projectId, this.rangeFilters()).subscribe({
      next: (summary) => {
        this.summary.set(summary);
        this.summaryLoading.set(false);
      },
      error: (err) => {
        this.summary.set(null);
        this.summaryError.set(errorMessage(err, 'The feedback figures could not be loaded.'));
        this.summaryLoading.set(false);
      },
    });
  }

  /** Load the first page (`reset`) or append the next one. */
  load(reset = true): void {
    const projectId = this.projectId();
    if (!projectId) return;
    if (reset) this.offset = 0;
    this.listSubscription?.unsubscribe();
    this.loading.set(true);
    this.error.set('');
    this.listSubscription = this.feedbackService.list(projectId, this.listFilters(), PAGE_SIZE, this.offset).subscribe({
      next: (page) => {
        this.items.set(reset ? page.items : [...this.items(), ...page.items]);
        this.total.set(page.total_count);
        this.loading.set(false);
      },
      error: (err) => {
        if (reset) this.items.set([]);
        this.error.set(errorMessage(err, 'The feedback could not be loaded.'));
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
    this.startDate = window.start;
    this.endDate = window.end;
    this.vote = '';
    this.withComment = false;
    this.withScreenshot = false;
    this.search = '';
    this.applyRange();
  }
}
