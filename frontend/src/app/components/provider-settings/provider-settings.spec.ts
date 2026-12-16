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
import { HttpErrorResponse } from '@angular/common/http';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { NEVER, Subject, of, throwError } from 'rxjs';
import { ProvidersOverview } from '../../models/provider';
import { ProviderService } from '../../services/provider-service';
import { ToastService } from '../../services/toast-service';
import { makeProviderStatus, makeProvidersOverview, settle } from '../../../testing';
import { ProviderSettingsCard, configured, keyStatus } from './provider-settings';

function refusal(detail: string): HttpErrorResponse {
  return new HttpErrorResponse({ status: 400, error: { detail } });
}

describe('ProviderSettingsCard', () => {
  let fixture: ComponentFixture<ProviderSettingsCard>;
  let el: HTMLElement;
  let service: jasmine.SpyObj<ProviderService>;
  let toast: jasmine.SpyObj<ToastService>;

  function query<T extends Element = HTMLElement>(testId: string, root: ParentNode = el): T | null {
    return root.querySelector<T>(`[data-testid="${testId}"]`);
  }

  function text(testId: string, root: ParentNode = el): string {
    return query(testId, root)?.textContent?.replace(/\s+/g, ' ').trim() ?? '';
  }

  function provider(name: string): HTMLElement {
    return query(`provider-${name}`)!;
  }

  async function type(root: ParentNode, testId: string, value: string): Promise<void> {
    const input = query<HTMLInputElement>(testId, root)!;
    input.value = value;
    input.dispatchEvent(new Event('input'));
    await settle(fixture);
  }

  async function click(root: ParentNode, testId: string): Promise<void> {
    query<HTMLButtonElement>(testId, root)!.click();
    await settle(fixture);
  }

  /** Open a listed provider's form. */
  async function edit(name: string): Promise<HTMLElement> {
    await click(provider(name), 'provider-edit');
    return provider(name);
  }

  async function render(
    options: { canEdit?: boolean; isAdmin?: boolean; overview?: ProvidersOverview } = {}
  ): Promise<void> {
    if (options.overview) service.list.and.returnValue(of(options.overview));
    fixture = TestBed.createComponent(ProviderSettingsCard);
    fixture.componentRef.setInput('projectId', 'p1');
    fixture.componentRef.setInput('canEdit', options.canEdit ?? true);
    fixture.componentRef.setInput('isAdmin', options.isAdmin ?? false);
    el = fixture.nativeElement;
    fixture.detectChanges();
    await settle(fixture);
  }

  beforeEach(async () => {
    service = jasmine.createSpyObj<ProviderService>('ProviderService', ['list', 'save', 'remove']);
    service.list.and.returnValue(of(makeProvidersOverview()));
    toast = jasmine.createSpyObj<ToastService>('ToastService', ['success', 'error']);
    await TestBed.configureTestingModule({
      imports: [ProviderSettingsCard],
      providers: [
        { provide: ProviderService, useValue: service },
        { provide: ToastService, useValue: toast },
      ],
    }).compileComponents();
  });

  it('words where a key comes from', () => {
    expect(keyStatus(makeProviderStatus({ key_source: 'stored' }))).toEqual({
      text: 'Stored in the backoffice',
      tone: 'success',
    });
    expect(keyStatus(makeProviderStatus()).text).toBe('From the environment (OPENAI_API_KEY)');
    expect(keyStatus(makeProviderStatus({ has_key: false, key_source: null })).text).toBe('Not set');
    expect(keyStatus(makeProviderStatus({ needs_key: false })).text).toBe('No key needed');
  });

  it('shows a spinner while the providers load', async () => {
    service.list.and.returnValue(NEVER);
    await render();
    expect(query('providers-loading')).not.toBeNull();
  });

  it('shows the server error with a Retry that loads again', async () => {
    service.list.and.returnValue(throwError(() => refusal('Not a member')));
    await render();
    expect(text('providers-error')).toContain('Not a member');
    service.list.and.returnValue(of(makeProvidersOverview()));
    await click(el, 'providers-retry');
    expect(query('providers-error')).toBeNull();
    expect(provider('openai')).not.toBeNull();
  });

  describe('for an owner', () => {
    beforeEach(async () => render());

    it('lists only the configured providers, each a line with where its key comes from', () => {
      expect(Array.from(el.querySelectorAll('.provider h3')).map((h) => h.textContent)).toEqual([
        'OpenAI',
        'Scaleway',
        'Ollama',
      ]);
      expect(text('key-status', provider('openai'))).toBe('From the environment (OPENAI_API_KEY)');
      expect(text('key-status', provider('scaleway'))).toBe('Stored in the backoffice');
      expect(text('key-status', provider('ollama'))).toBe('No key needed');
      expect(text('provider-changed', provider('scaleway'))).toContain('by ada@example.com');
      expect(query('provider-changed', provider('openai'))).toBeNull();
      expect(query('provider-key')).toBeNull();
      expect(query('no-encryption')).toBeNull();
    });

    it('opens one form at a time, and Cancel closes it', async () => {
      await edit('scaleway');
      expect(query('provider-key', provider('scaleway'))).not.toBeNull();
      expect(query('provider-edit', provider('scaleway'))).toBeNull();
      await edit('openai');
      expect(query('provider-key', provider('scaleway'))).toBeNull();
      await click(provider('openai'), 'provider-close');
      expect(query('provider-key')).toBeNull();
    });

    it('adds a provider that is not configured yet', async () => {
      service.save.and.returnValue(of({ status: 'stored' }));
      const select = query<HTMLSelectElement>('provider-add-select')!;
      expect(Array.from(select.options).map((o) => o.textContent)).toEqual(['Add a provider…', 'Google Gemini']);
      expect(query<HTMLButtonElement>('provider-add')!.disabled).toBeTrue();
      expect(query('provider-gemini')).toBeNull();

      select.value = 'gemini';
      select.dispatchEvent(new Event('change'));
      await settle(fixture);
      await click(el, 'provider-add');
      expect(text('key-status', provider('gemini'))).toBe('Not set');
      expect(query('provider-add-select')).toBeNull();

      await type(provider('gemini'), 'provider-key', 'g-key');
      await click(provider('gemini'), 'provider-save');
      expect(service.save).toHaveBeenCalledOnceWith('p1', 'gemini', { api_key: 'g-key' });
    });

    it('never shows a stored key, and says typing replaces it', async () => {
      const key = query<HTMLInputElement>('provider-key', await edit('scaleway'))!;
      expect(key.type).toBe('password');
      expect(key.value).toBe('');
      expect(key.placeholder).toBe('Stored — type to replace');
      expect(query<HTMLInputElement>('provider-key', await edit('openai'))!.placeholder).toBe('Type the key to store it');
    });

    it('leaves the addresses to administrators, and says why', async () => {
      const openai = await edit('openai');
      expect(query<HTMLInputElement>('provider-option-base_url', openai)!.disabled).toBeTrue();
      expect(openai.textContent).toContain('Only an administrator can change it');
      const scaleway = await edit('scaleway');
      expect(query<HTMLInputElement>('provider-option-project_id', scaleway)!.disabled).toBeFalse();
      expect(query<HTMLInputElement>('provider-option-project_id', scaleway)!.value).toBe('proj-42');
      expect(query<HTMLInputElement>('provider-option-host', await edit('ollama'))!.placeholder).toBe('Set by the environment');
    });

    it('saves nothing until something is typed', async () => {
      expect(query<HTMLButtonElement>('provider-save', await edit('openai'))!.disabled).toBeTrue();
      fixture.componentInstance.save(fixture.componentInstance.providers()[0]);
      expect(service.save).not.toHaveBeenCalled();
    });

    it('stores a typed key, closes the form and reloads the status', async () => {
      service.save.and.returnValue(of({ status: 'stored' }));
      const openai = await edit('openai');
      await type(openai, 'provider-key', '  sk-new  ');
      expect(query<HTMLButtonElement>('provider-save', openai)!.disabled).toBeFalse();
      await click(openai, 'provider-save');
      expect(service.save).toHaveBeenCalledOnceWith('p1', 'openai', { api_key: 'sk-new' });
      expect(toast.success).toHaveBeenCalledWith('Saved');
      expect(service.list).toHaveBeenCalledTimes(2);
      expect(query('provider-key')).toBeNull();
      expect(query<HTMLInputElement>('provider-key', await edit('openai'))!.value).toBe('');
    });

    it('clears an emptied setting', async () => {
      service.save.and.returnValue(of({ status: 'stored' }));
      const scaleway = await edit('scaleway');
      await type(scaleway, 'provider-option-project_id', '  ');
      await click(scaleway, 'provider-save');
      expect(service.save).toHaveBeenCalledOnceWith('p1', 'scaleway', { options: { project_id: null } });
    });

    it('shows the button busy while it saves', async () => {
      service.save.and.returnValue(new Subject<{ status: string }>());
      const openai = await edit('openai');
      await type(openai, 'provider-key', 'sk-new');
      await click(openai, 'provider-save');
      const save = query<HTMLButtonElement>('provider-save', openai)!;
      expect(save.disabled).toBeTrue();
      expect(save.querySelector('ui-spinner')).not.toBeNull();
    });

    it("shows the server's refusal in the provider, keeping its form open", async () => {
      service.save.and.returnValue(throwError(() => refusal('API keys cannot be stored: set KAVALAI_BO_ENCRYPTION_KEY')));
      const openai = await edit('openai');
      await type(openai, 'provider-key', 'sk-new');
      await click(openai, 'provider-save');
      expect(text('provider-save-error', openai)).toContain('KAVALAI_BO_ENCRYPTION_KEY');
      expect(query('provider-key', openai)).not.toBeNull();
    });

    it('shows a failed reload after a save', async () => {
      service.save.and.returnValue(of({ status: 'stored' }));
      const openai = await edit('openai');
      service.list.and.returnValue(throwError(() => refusal('Database gone')));
      await type(openai, 'provider-key', 'sk-new');
      await click(openai, 'provider-save');
      expect(text('providers-error')).toContain('Database gone');
    });

    it('offers Remove only where something is stored', async () => {
      expect(query('provider-remove', await edit('scaleway'))).not.toBeNull();
      expect(query('provider-remove', await edit('openai'))).toBeNull();
      expect(query('provider-remove', await edit('ollama'))).toBeNull();
    });

    it('removes on a second click, and a Cancel keeps it', async () => {
      service.remove.and.returnValue(of({ status: 'removed' }));
      const scaleway = await edit('scaleway');
      await click(scaleway, 'provider-remove');
      expect(service.remove).not.toHaveBeenCalled();
      await click(scaleway, 'provider-cancel-remove');
      expect(query('provider-confirm-remove', scaleway)).toBeNull();

      await click(scaleway, 'provider-remove');
      expect(text('provider-confirm-remove', scaleway)).toBe('Remove the stored key and settings');
      await click(scaleway, 'provider-confirm-remove');
      expect(service.remove).toHaveBeenCalledOnceWith('p1', 'scaleway');
      expect(toast.success).toHaveBeenCalledWith('Removed');
    });

    it('shows a refused removal', async () => {
      service.remove.and.returnValue(throwError(() => refusal('Not an owner')));
      const scaleway = await edit('scaleway');
      await click(scaleway, 'provider-remove');
      await click(scaleway, 'provider-confirm-remove');
      expect(text('provider-save-error', scaleway)).toContain('Not an owner');
      expect(query('provider-confirm-remove', scaleway)).toBeNull();
    });

    it('shows the removal busy', async () => {
      service.remove.and.returnValue(new Subject<{ status: 'removed' | 'unchanged' }>());
      const scaleway = await edit('scaleway');
      await click(scaleway, 'provider-remove');
      await click(scaleway, 'provider-confirm-remove');
      const confirm = query<HTMLButtonElement>('provider-confirm-remove', scaleway)!;
      expect(confirm.disabled).toBeTrue();
      expect(confirm.querySelector('ui-spinner')).not.toBeNull();
    });
  });

  it('counts a provider as configured by its key or a setting', () => {
    expect(configured(makeProviderStatus())).toBeTrue();
    expect(configured(makeProviderStatus({ has_key: false, key_source: null }))).toBeFalse();
    const option = { name: 'host', label: 'Host', value: null, from_environment: false, admin_only: true };
    expect(configured(makeProviderStatus({ has_key: false, options: [{ ...option, value: 'http://h' }] }))).toBeTrue();
    expect(configured(makeProviderStatus({ has_key: false, options: [{ ...option, from_environment: true }] }))).toBeTrue();
  });

  it('says so when no provider is configured, and still offers to add one', async () => {
    await render({
      overview: makeProvidersOverview({ providers: [makeProviderStatus({ has_key: false, key_source: null })] }),
    });
    expect(text('no-providers')).toContain('No provider is configured');
    expect(query('provider-add-select')).not.toBeNull();
  });

  it('lets an administrator set the addresses', async () => {
    service.save.and.returnValue(of({ status: 'stored' }));
    await render({ isAdmin: true });
    const host = query<HTMLInputElement>('provider-option-host', await edit('ollama'))!;
    expect(host.disabled).toBeFalse();
    expect(provider('ollama').textContent).not.toContain('Only an administrator');
    await type(provider('ollama'), 'provider-option-host', 'http://ollama:11434');
    await click(provider('ollama'), 'provider-save');
    expect(service.save).toHaveBeenCalledOnceWith('p1', 'ollama', { options: { host: 'http://ollama:11434' } });
  });

  it('disables the keys without an encryption key, but not the other settings', async () => {
    await render({ overview: makeProvidersOverview({ encryption_configured: false }) });
    expect(text('no-encryption')).toContain('KAVALAI_BO_ENCRYPTION_KEY');
    expect(query<HTMLInputElement>('provider-key', await edit('openai'))!.disabled).toBeTrue();
    expect(query<HTMLInputElement>('provider-option-project_id', await edit('scaleway'))!.disabled).toBeFalse();
  });

  it('shows a viewer the status and the settings, without a form', async () => {
    await render({ canEdit: false });
    expect(text('key-status', provider('scaleway'))).toBe('Stored in the backoffice');
    expect(query('provider-key')).toBeNull();
    expect(query('provider-save')).toBeNull();
    expect(query('provider-edit')).toBeNull();
    expect(query('provider-add-select')).toBeNull();
    const settings = (name: string) =>
      Array.from(query('provider-options', provider(name))!.querySelectorAll('div')).map((row) =>
        [row.querySelector('dt')!.textContent!.trim(), row.querySelector('dd')!.textContent!.trim()].join(': ')
      );
    expect(settings('scaleway')).toEqual(['Project ID: proj-42', 'Base URL: Provider default']);
    expect(settings('ollama')).toEqual(['Host: Set by the environment']);
  });

  it('shows a viewer no settings list for a provider without settings', async () => {
    await render({
      canEdit: false,
      overview: makeProvidersOverview({ providers: [makeProviderStatus({ provider: 'gemini', label: 'Google Gemini', options: [] })] }),
    });
    expect(query('provider-options', provider('gemini'))).toBeNull();
  });
});
