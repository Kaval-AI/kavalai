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

/** The parts of a validation error's `loc` that name where, not which field. */
const LOCATIONS = new Set(['body', 'query', 'path', 'header', 'cookie']);

/**
 * One of Pydantic's field errors as a sentence: the field it names, if any,
 * and the message without Pydantic's `Value error, ` prefix (a validator's
 * own message is the readable part).
 */
function validationMessage(item: { loc?: unknown; msg?: unknown } | null | undefined): string {
  const message = String(item?.msg ?? '').replace(/^(Value|Assertion) error, /, '');
  if (!message) return '';
  const loc = Array.isArray(item?.loc) ? item.loc.filter((part) => !LOCATIONS.has(String(part))) : [];
  if (loc.length) return `${loc[loc.length - 1]}: ${message}`;
  return message.charAt(0).toUpperCase() + message.slice(1);
}

/**
 * A short human-readable message for an API failure.
 *
 * FastAPI puts the reason in `detail`: a string for an `HTTPException`, a
 * list of field errors for a request that failed validation — each named by
 * its field, one about the whole body by its message alone, joined with
 * `; `. Anything else falls back to `fallback`, with the status code so two
 * failures can be told apart.
 */
export function errorMessage(
  error: unknown,
  fallback = 'Something went wrong. Please try again.'
): string {
  if (error instanceof HttpErrorResponse) {
    const detail = error.error?.detail;
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail) && detail.length) {
      const messages = [...new Set(detail.map(validationMessage).filter(Boolean))];
      return messages.length ? messages.join('; ') : fallback;
    }
    if (error.status === 0) return 'Cannot reach the server.';
    return `${fallback} (HTTP ${error.status})`;
  }
  if (error instanceof Error && error.message) return error.message;
  return fallback;
}
