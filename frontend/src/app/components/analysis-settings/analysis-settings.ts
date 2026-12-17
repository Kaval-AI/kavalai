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

import { DatePipe, DecimalPipe } from '@angular/common';
import { Component, OnChanges, SimpleChanges, booleanAttribute, inject, input, signal } from '@angular/core';
import { AbstractControl, FormBuilder, ReactiveFormsModule, ValidationErrors, Validators } from '@angular/forms';
import { errorMessage } from '../../core/http-error';
import { humanise } from '../../core/sentiment';
import { AnalysisOverview, AnalysisSettings } from '../../models/analysis';
import { AnalysisService } from '../../services/analysis-service';
import { ToastService } from '../../services/toast-service';
import { UiAlert, UiBadge, UiButton, UiCard, UiField, UiInfo, UiLoading, UiSpinner } from '../../ui';

/** The longest idle time the server accepts, a week in minutes. */
const MAX_IDLE_MINUTES = 7 * 24 * 60;

/** A model is named `provider/model`, as the server requires. */
function modelName(control: AbstractControl): ValidationErrors | null {
  const value = String(control.value ?? '').trim();
  return !value || /^[^/\s]+\/\S+$/.test(value) ? null : { modelName: true };
}

/** The analysis cannot be switched on without a model. */
function modelToEnable(group: AbstractControl): ValidationErrors | null {
  const { enabled, model } = group.value as { enabled: boolean; model: string };
  return enabled && !String(model ?? '').trim() ? { modelRequired: true } : null;
}

/**
 * The Settings page's Sentiment analysis card: the settings a judge model
 * reads the project's conversations with, and what the worker did with them
 * — whether it runs in this backoffice, its last pass and error, and the last
 * 30 days' conversations and tokens. Owners and administrators save the
 * settings; viewers see them read-only.
 */
@Component({
  selector: 'app-analysis-settings',
  imports: [DatePipe, DecimalPipe, ReactiveFormsModule, UiAlert, UiBadge, UiButton, UiCard, UiField, UiInfo, UiLoading, UiSpinner],
  templateUrl: './analysis-settings.html',
  styleUrl: './analysis-settings.css',
})
export class AnalysisSettingsCard implements OnChanges {
  private readonly service = inject(AnalysisService);
  private readonly toast = inject(ToastService);
  private readonly fb = inject(FormBuilder);

  readonly projectId = input.required<string>();
  /** Owners and administrators change the settings. */
  readonly canEdit = input(false, { transform: booleanAttribute });

  readonly loading = signal(true);
  readonly loadError = signal('');
  readonly overview = signal<AnalysisOverview | null>(null);
  readonly saving = signal(false);
  readonly saveError = signal('');

  readonly humanise = humanise;

  readonly form = this.fb.nonNullable.group(
    {
      enabled: [false],
      model: ['', [modelName]],
      reasoning_effort: [''],
      idle_minutes: [30, [Validators.required, Validators.min(1), Validators.max(MAX_IDLE_MINUTES)]],
      max_sessions_per_pass: [50, [Validators.required, Validators.min(1), Validators.max(1000)]],
      daily_session_limit: this.fb.control<number | null>(null, [Validators.min(1)]),
      instructions: ['', [Validators.maxLength(4000)]],
      exclude_external_id_prefix: [''],
    },
    { validators: [modelToEnable] }
  );

  ngOnChanges(changes: SimpleChanges): void {
    if (changes['projectId']) this.load();
  }

  load(): void {
    this.loading.set(true);
    this.loadError.set('');
    this.service.getOverview(this.projectId()).subscribe({
      next: (overview) => {
        this.loading.set(false);
        this.show(overview);
      },
      error: (err) => {
        this.loading.set(false);
        this.loadError.set(errorMessage(err, 'The analysis settings could not be loaded.'));
      },
    });
  }

  private show(overview: AnalysisOverview): void {
    this.overview.set(overview);
    const s = overview.settings;
    this.form.reset({
      enabled: s.enabled,
      model: s.model ?? '',
      reasoning_effort: s.reasoning_effort ?? '',
      idle_minutes: s.idle_minutes,
      max_sessions_per_pass: s.max_sessions_per_pass,
      daily_session_limit: s.daily_session_limit,
      instructions: s.instructions ?? '',
      exclude_external_id_prefix: s.exclude_external_id_prefix ?? '',
    });
    if (this.canEdit()) this.form.enable();
    else this.form.disable();
  }

  /** Why a control is refused, once the user has touched it. */
  fieldError(name: 'model' | 'idle_minutes' | 'max_sessions_per_pass' | 'daily_session_limit' | 'instructions'): string {
    const control = this.form.controls[name];
    if (name === 'model' && this.form.hasError('modelRequired') && (control.touched || this.form.controls.enabled.touched)) {
      return 'Choose a model before switching the analysis on.';
    }
    if (!control.touched || control.valid) return '';
    if (control.hasError('modelName')) return 'Name the model as provider/model, e.g. openai/gpt-5.6-luna.';
    if (control.hasError('maxlength')) return 'At most 4000 characters.';
    if (control.hasError('required')) return 'A number is required.';
    return 'The number is out of range.';
  }

  /** The settings as the API takes them; blanks are `null`. */
  private body(): AnalysisSettings {
    const v = this.form.getRawValue();
    const limit = v.daily_session_limit;
    return {
      enabled: v.enabled,
      model: v.model.trim() || null,
      reasoning_effort: v.reasoning_effort || null,
      idle_minutes: Number(v.idle_minutes),
      max_sessions_per_pass: Number(v.max_sessions_per_pass),
      daily_session_limit: limit === null || String(limit) === '' ? null : Number(limit),
      instructions: v.instructions.trim() || null,
      exclude_external_id_prefix: v.exclude_external_id_prefix.trim() || null,
    };
  }

  save(): void {
    this.form.markAllAsTouched();
    if (this.form.invalid) return;
    this.saving.set(true);
    this.saveError.set('');
    this.service.saveSettings(this.projectId(), this.body()).subscribe({
      next: (overview) => {
        this.saving.set(false);
        this.show(overview);
        this.toast.success('Saved');
      },
      error: (err) => {
        this.saving.set(false);
        this.saveError.set(errorMessage(err, 'The analysis settings could not be saved.'));
      },
    });
  }
}
