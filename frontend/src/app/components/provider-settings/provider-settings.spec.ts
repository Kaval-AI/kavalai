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
import { ProviderSettingsCard, keyStatus } from './provider-settings';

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

    it('shows each provider, where its key comes from and who changed it', () => {
      expect(text('key-status', provider('openai'))).toBe('From the environment (OPENAI_API_KEY)');
      expect(text('key-status', provider('scaleway'))).toBe('Stored in the backoffice');
      expect(text('key-status', provider('ollama'))).toBe('No key needed');
      expect(text('provider-changed', provider('scaleway'))).toContain('by ada@example.com');
      expect(query('provider-changed', provider('openai'))).toBeNull();
      expect(query('provider-key', provider('ollama'))).toBeNull();
      expect(query('no-encryption')).toBeNull();
    });

    it('never shows a stored key, and says typing replaces it', () => {
      const key = query<HTMLInputElement>('provider-key', provider('scaleway'))!;
      expect(key.type).toBe('password');
      expect(key.value).toBe('');
      expect(key.placeholder).toBe('Stored — type to replace');
      expect(query<HTMLInputElement>('provider-key', provider('openai'))!.placeholder).toBe('Type the key to store it');
    });

    it('leaves the addresses to administrators, and says why', () => {
      const baseUrl = query<HTMLInputElement>('provider-option-base_url', provider('openai'))!;
      expect(baseUrl.disabled).toBeTrue();
      expect(provider('openai').textContent).toContain('Only an administrator can change it');
      expect(query<HTMLInputElement>('provider-option-project_id', provider('scaleway'))!.disabled).toBeFalse();
      expect(query<HTMLInputElement>('provider-option-project_id', provider('scaleway'))!.value).toBe('proj-42');
      expect(query<HTMLInputElement>('provider-option-host', provider('ollama'))!.placeholder).toBe('Set by the environment');
    });

    it('saves nothing until something is typed', () => {
      expect(query<HTMLButtonElement>('provider-save', provider('openai'))!.disabled).toBeTrue();
      fixture.componentInstance.save(fixture.componentInstance.providers()[0]);
      expect(service.save).not.toHaveBeenCalled();
    });

    it('stores a typed key, keeps what is typed elsewhere, and reloads the status', async () => {
      service.save.and.returnValue(of({ status: 'stored' }));
      await type(provider('scaleway'), 'provider-option-project_id', 'proj-43');
      await type(provider('openai'), 'provider-key', '  sk-new  ');
      expect(query<HTMLButtonElement>('provider-save', provider('openai'))!.disabled).toBeFalse();
      await click(provider('openai'), 'provider-save');
      expect(service.save).toHaveBeenCalledOnceWith('p1', 'openai', { api_key: 'sk-new' });
      expect(toast.success).toHaveBeenCalledWith('Saved');
      expect(service.list).toHaveBeenCalledTimes(2);
      expect(query<HTMLInputElement>('provider-key', provider('openai'))!.value).toBe('');
      expect(query<HTMLInputElement>('provider-option-project_id', provider('scaleway'))!.value).toBe('proj-43');
    });

    it('clears an emptied setting', async () => {
      service.save.and.returnValue(of({ status: 'stored' }));
      await type(provider('scaleway'), 'provider-option-project_id', '  ');
      await click(provider('scaleway'), 'provider-save');
      expect(service.save).toHaveBeenCalledOnceWith('p1', 'scaleway', { options: { project_id: null } });
    });

    it('shows the button busy while it saves', async () => {
      service.save.and.returnValue(new Subject<{ status: string }>());
      await type(provider('openai'), 'provider-key', 'sk-new');
      await click(provider('openai'), 'provider-save');
      const save = query<HTMLButtonElement>('provider-save', provider('openai'))!;
      expect(save.disabled).toBeTrue();
      expect(save.querySelector('ui-spinner')).not.toBeNull();
    });

    it("shows the server's refusal in the provider", async () => {
      service.save.and.returnValue(throwError(() => refusal('API keys cannot be stored: set KAVALAI_BO_ENCRYPTION_KEY')));
      await type(provider('openai'), 'provider-key', 'sk-new');
      await click(provider('openai'), 'provider-save');
      expect(text('provider-save-error', provider('openai'))).toContain('KAVALAI_BO_ENCRYPTION_KEY');
      expect(query('provider-save-error', provider('scaleway'))).toBeNull();
    });

    it('shows a failed reload after a save', async () => {
      service.save.and.returnValue(of({ status: 'stored' }));
      service.list.and.returnValue(throwError(() => refusal('Database gone')));
      await type(provider('openai'), 'provider-key', 'sk-new');
      await click(provider('openai'), 'provider-save');
      expect(text('providers-error')).toContain('Database gone');
    });

    it('offers Remove only where something is stored', () => {
      expect(query('provider-remove', provider('scaleway'))).not.toBeNull();
      expect(query('provider-remove', provider('openai'))).toBeNull();
      expect(query('provider-remove', provider('ollama'))).toBeNull();
    });

    it('removes on a second click, and a Cancel keeps it', async () => {
      service.remove.and.returnValue(of({ status: 'removed' }));
      await click(provider('scaleway'), 'provider-remove');
      expect(service.remove).not.toHaveBeenCalled();
      await click(provider('scaleway'), 'provider-cancel-remove');
      expect(query('provider-confirm-remove', provider('scaleway'))).toBeNull();

      await click(provider('scaleway'), 'provider-remove');
      expect(text('provider-confirm-remove', provider('scaleway'))).toBe('Remove the stored key and settings');
      await click(provider('scaleway'), 'provider-confirm-remove');
      expect(service.remove).toHaveBeenCalledOnceWith('p1', 'scaleway');
      expect(toast.success).toHaveBeenCalledWith('Removed');
    });

    it('shows a refused removal', async () => {
      service.remove.and.returnValue(throwError(() => refusal('Not an owner')));
      await click(provider('scaleway'), 'provider-remove');
      await click(provider('scaleway'), 'provider-confirm-remove');
      expect(text('provider-save-error', provider('scaleway'))).toContain('Not an owner');
      expect(query('provider-confirm-remove', provider('scaleway'))).toBeNull();
    });

    it('shows the removal busy', async () => {
      service.remove.and.returnValue(new Subject<{ status: 'removed' | 'unchanged' }>());
      await click(provider('scaleway'), 'provider-remove');
      await click(provider('scaleway'), 'provider-confirm-remove');
      const confirm = query<HTMLButtonElement>('provider-confirm-remove', provider('scaleway'))!;
      expect(confirm.disabled).toBeTrue();
      expect(confirm.querySelector('ui-spinner')).not.toBeNull();
    });
  });

  it('lets an administrator set the addresses', async () => {
    service.save.and.returnValue(of({ status: 'stored' }));
    await render({ isAdmin: true });
    const host = query<HTMLInputElement>('provider-option-host', provider('ollama'))!;
    expect(host.disabled).toBeFalse();
    expect(provider('ollama').textContent).not.toContain('Only an administrator');
    await type(provider('ollama'), 'provider-option-host', 'http://ollama:11434');
    await click(provider('ollama'), 'provider-save');
    expect(service.save).toHaveBeenCalledOnceWith('p1', 'ollama', { options: { host: 'http://ollama:11434' } });
  });

  it('disables the keys without an encryption key, but not the other settings', async () => {
    await render({ overview: makeProvidersOverview({ encryption_configured: false }) });
    expect(text('no-encryption')).toContain('KAVALAI_BO_ENCRYPTION_KEY');
    expect(query<HTMLInputElement>('provider-key', provider('openai'))!.disabled).toBeTrue();
    expect(query<HTMLInputElement>('provider-option-project_id', provider('scaleway'))!.disabled).toBeFalse();
  });

  it('shows a viewer the status and the settings, without a form', async () => {
    await render({ canEdit: false });
    expect(text('key-status', provider('scaleway'))).toBe('Stored in the backoffice');
    expect(query('provider-key')).toBeNull();
    expect(query('provider-save')).toBeNull();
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
