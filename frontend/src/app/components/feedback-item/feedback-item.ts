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
import { DatePipe } from '@angular/common';
import { Component, booleanAttribute, computed, inject, input, signal } from '@angular/core';
import { RouterLink } from '@angular/router';
import { shortId } from '../../core/format';
import { FeedbackAttachment, FeedbackRecord } from '../../models/feedback';
import { FeedbackService } from '../../services/feedback-service';
import { UiBadge, UiButton, UiDialog, UiMarkdown } from '../../ui';

const STARS = [1, 2, 3, 4, 5];

/**
 * One feedback report as the Feedback page and a conversation show it: the
 * vote, the stars, when and where it came from, its tags, the comment and
 * the correction (markdown, through `ui-markdown`), the screenshots as
 * thumbnails that open full size, and the way to the conversation.
 *
 * `conversationLink` is off on the conversation's own page; `agent` is off
 * where every report belongs to one agent anyway.
 */
@Component({
  selector: 'app-feedback-item',
  imports: [DatePipe, RouterLink, UiBadge, UiButton, UiDialog, UiMarkdown],
  templateUrl: './feedback-item.html',
  styleUrl: './feedback-item.css',
})
export class FeedbackItem {
  private readonly feedbackService = inject(FeedbackService);

  readonly feedback = input.required<FeedbackRecord>();
  readonly projectId = input.required<string>();
  readonly conversationLink = input(true, { transform: booleanAttribute });
  readonly agent = input(true, { transform: booleanAttribute });

  readonly stars = STARS;
  readonly shortId = shortId;
  /** The attachment shown full size, if any. */
  readonly viewing = signal<FeedbackAttachment | null>(null);

  readonly isEval = computed(() => !!this.feedback().external_id?.startsWith('eval:'));
  readonly ratingLabel = computed(() => `${this.feedback().rating} of 5 stars`);

  url(attachment: FeedbackAttachment): string {
    return this.feedbackService.attachmentUrl(this.projectId(), attachment.id);
  }

  /** What an attachment is called: its name, or what it is. */
  nameOf(attachment: FeedbackAttachment): string {
    return attachment.name || 'Screenshot';
  }

  open(attachment: FeedbackAttachment): void {
    this.viewing.set(attachment);
  }

  close(): void {
    this.viewing.set(null);
  }
}
