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
import { Component, OnChanges, SimpleChanges, booleanAttribute, inject, input, signal, computed } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { Observable } from 'rxjs';
import { errorMessage } from '../../core/http-error';
import { ProviderOptionStatus, ProviderStatus, ProviderUpdate } from '../../models/provider';
import { ProviderService } from '../../services/provider-service';
import { ToastService } from '../../services/toast-service';
import { BadgeTone, UiAlert, UiBadge, UiButton, UiCard, UiField, UiLoading, UiSpinner } from '../../ui';

/** What is typed into a provider's form: the key (empty keeps the stored one) and the settings. */
interface Draft {
  key: string;
  options: Record<string, string>;
}

/** How a provider's key status reads, and the tone of its badge. */
export interface KeyStatus {
  text: string;
  tone: BadgeTone;
}

/** The key status of a provider as the card words it. */
export function keyStatus(provider: ProviderStatus): KeyStatus {
  if (!provider.needs_key) return { text: 'No key needed', tone: 'muted' };
  if (provider.key_source === 'stored') return { text: 'Stored in the backoffice', tone: 'success' };
  if (provider.key_source === 'environment') {
    return { text: `From the environment (${provider.key_env})`, tone: 'info' };
  }
  return { text: 'Not set', tone: 'muted' };
}

/** Whether a provider can be used: a key from either source, or a setting stored or set by the environment. */
export function configured(provider: ProviderStatus): boolean {
  return provider.has_key || provider.options.some((o) => o.value !== null || o.from_environment);
}

/**
 * The Settings page's Model providers card: the providers that are
 * configured — a key stored for the project or held by the backoffice's
 * environment — each a line saying where its key comes from. **Edit** opens
 * a provider's form, one at a time, and **Add** opens it for a provider that
 * is not configured yet.
 *
 * A stored key is write-only: the input is always empty and typing replaces
 * the key. An address the key is sent to (`admin_only`) is changed by
 * administrators only, since whoever sets it could send the key elsewhere.
 * Without an encryption key on the backoffice no key can be stored, though
 * the other settings still can. Viewers see the status only.
 */
@Component({
  selector: 'app-provider-settings',
  imports: [DatePipe, FormsModule, UiAlert, UiBadge, UiButton, UiCard, UiField, UiLoading, UiSpinner],
  templateUrl: './provider-settings.html',
  styleUrl: './provider-settings.css',
})
export class ProviderSettingsCard implements OnChanges {
  private readonly service = inject(ProviderService);
  private readonly toast = inject(ToastService);

  readonly projectId = input.required<string>();
  /** Owners and administrators store keys and settings. */
  readonly canEdit = input(false, { transform: booleanAttribute });
  readonly isAdmin = input(false, { transform: booleanAttribute });

  readonly loading = signal(true);
  readonly loadError = signal('');
  readonly encryption = signal(true);
  readonly providers = signal<ProviderStatus[]>([]);
  drafts: Record<string, Draft> = {};

  /** The provider being saved or removed. */
  readonly busy = signal<string | null>(null);
  /** The provider whose Remove waits for a second click. */
  readonly confirming = signal<string | null>(null);
  /** What the server said when it refused a provider's change. */
  readonly errors = signal<Record<string, string>>({});

  /** The provider whose form is open. */
  readonly editing = signal<string | null>(null);
  /** The provider chosen in the Add select. */
  adding = '';

  /** The configured providers, and the one being added. */
  readonly shown = computed(() => this.providers().filter((p) => configured(p) || p.provider === this.editing()));
  readonly addable = computed(() => this.providers().filter((p) => !configured(p) && p.provider !== this.editing()));

  readonly keyStatus = keyStatus;

  ngOnChanges(changes: SimpleChanges): void {
    if (changes['projectId']) this.load();
  }

  load(): void {
    this.loading.set(true);
    this.loadError.set('');
    this.service.list(this.projectId()).subscribe({
      next: (overview) => {
        this.loading.set(false);
        this.show(overview.encryption_configured, overview.providers);
      },
      error: (err) => {
        this.loading.set(false);
        this.loadError.set(errorMessage(err, 'The providers could not be loaded.'));
      },
    });
  }

  /** Show the providers and empty their forms back to what is stored. */
  private show(encryption: boolean, providers: ProviderStatus[]): void {
    this.encryption.set(encryption);
    this.providers.set(providers);
    this.drafts = Object.fromEntries(
      providers.map((p) => [p.provider, { key: '', options: Object.fromEntries(p.options.map((o) => [o.name, o.value ?? ''])) }])
    );
  }

  edit(provider: string): void {
    this.editing.set(provider);
    this.confirming.set(null);
  }

  /** Open the form of the provider chosen in the Add select. */
  add(): void {
    this.edit(this.adding);
    this.adding = '';
  }

  close(): void {
    this.editing.set(null);
    this.confirming.set(null);
  }

  /** Whether the user may change this setting. */
  editable(option: ProviderOptionStatus): boolean {
    return this.canEdit() && (!option.admin_only || this.isAdmin());
  }

  /** What an empty setting means: the environment's value, or the provider's default. */
  placeholder(option: ProviderOptionStatus): string {
    return option.from_environment ? 'Set by the environment' : 'Provider default';
  }

  /** Whether the project stores anything for this provider, so Remove has something to remove. */
  stored(provider: ProviderStatus): boolean {
    return provider.key_source === 'stored' || provider.options.some((o) => o.value !== null);
  }

  /**
   * The change as the API takes it, or `null` when nothing changed: the key
   * only when typed, and only the settings the user may change and changed
   * (an emptied one as `null`, which clears it).
   */
  update(provider: ProviderStatus): ProviderUpdate | null {
    const draft = this.drafts[provider.provider];
    const body: ProviderUpdate = {};
    const key = draft.key.trim();
    if (key) body.api_key = key;
    const options: Record<string, string | null> = {};
    for (const option of provider.options) {
      const value = draft.options[option.name].trim();
      if (this.editable(option) && value !== (option.value ?? '')) options[option.name] = value || null;
    }
    if (Object.keys(options).length) body.options = options;
    return Object.keys(body).length ? body : null;
  }

  save(provider: ProviderStatus): void {
    const body = this.update(provider);
    if (!body) return;
    this.run(provider, this.service.save(this.projectId(), provider.provider, body), 'Saved', 'The change could not be saved.');
  }

  /** The first click asks; the second removes the stored key and settings. */
  remove(provider: ProviderStatus): void {
    if (this.confirming() !== provider.provider) {
      this.confirming.set(provider.provider);
      return;
    }
    this.run(provider, this.service.remove(this.projectId(), provider.provider), 'Removed', 'The provider could not be cleared.');
  }

  cancelRemove(): void {
    this.confirming.set(null);
  }

  private run(
    provider: ProviderStatus,
    request: Observable<unknown>,
    done: string,
    fallback: string
  ): void {
    const name = provider.provider;
    this.busy.set(name);
    this.setError(name, '');
    request.subscribe({
      next: () => {
        this.busy.set(null);
        this.close();
        this.toast.success(done);
        this.service.list(this.projectId()).subscribe({
          next: (overview) => this.show(overview.encryption_configured, overview.providers),
          error: (err) => this.loadError.set(errorMessage(err, 'The providers could not be loaded.')),
        });
      },
      error: (err) => {
        this.busy.set(null);
        this.confirming.set(null);
        this.setError(name, errorMessage(err, fallback));
      },
    });
  }

  private setError(provider: string, message: string): void {
    this.errors.update((errors) => ({ ...errors, [provider]: message }));
  }
}
