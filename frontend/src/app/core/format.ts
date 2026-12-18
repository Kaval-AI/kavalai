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

/** How the backoffice writes a duration, an identifier and a cache hint, on every page. */

/**
 * A duration in seconds as the backoffice writes it: milliseconds below a
 * second, seconds with one decimal below a minute, then minutes and whole
 * seconds. A missing value is a dash.
 */
export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || Number.isNaN(seconds)) return '—';
  if (seconds < 1) return `${Math.round(seconds * 1000)} ms`;
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  const minutes = Math.floor(seconds / 60);
  const rest = Math.round(seconds - minutes * 60);
  return `${minutes} min ${rest} s`;
}

/**
 * How much of a call's input went through the provider's prompt cache:
 * "512 cached · 64 written to cache". A part that is zero or unknown is left
 * out, and with neither the hint is empty.
 */
export function cacheHint(read: number | null | undefined, written: number | null | undefined): string {
  const parts: string[] = [];
  if (read) parts.push(`${read.toLocaleString('en-US')} cached`);
  if (written) parts.push(`${written.toLocaleString('en-US')} written to cache`);
  return parts.join(' · ');
}

/** The first eight characters of an identifier; the full value goes in `title`. */
export function shortId(id: string | null | undefined): string {
  return id ? id.slice(0, 8) : '';
}
