import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { runInNewContext } from 'node:vm';

const site = await readFile(new URL('../site.js', import.meta.url), 'utf8');
const biel = await readFile(new URL('../biel-local.js', import.meta.url), 'utf8');
const html = await readFile(new URL('../index.html', import.meta.url), 'utf8');
assert.match(html, /class="li-renew-access" href="\/access\.html"/);
assert.match(html, /class="li-signin" href="\/access\.html"/);
assert.match(html, /id="li-access-note"[^>]*role="alert"[^>]*hidden/);

const note = { hidden: true, textContent: '' };
const window = {};
let response;
let requestError;
const context = {
  $: id => { assert.equal(id, 'li-access-note'); return note; },
  document: { querySelectorAll: () => [] },
  location: { hash: '#/landscape-index' },
  sessionStorage: { setItem: () => {} },
  window,
  fetch: async () => { if (requestError) throw requestError; return response; },
  Error,
  Headers,
  controller: null,
  active: null,
};
const nationalFunctions = site.slice(site.indexOf('function indexAuthPrompt('), site.indexOf('function indexOpen()'));
const national = runInNewContext(`${nationalFunctions}\n({ indexApi, indexAuthClear })`, context);
const bielFunction = biel.slice(biel.indexOf('async function request('), biel.indexOf('async function json('));
const local = runInNewContext(`${bielFunction}\nrequest`, context);

response = new Response(JSON.stringify({ ok: true }), { headers: { 'Content-Type': 'application/json' } });
assert.equal((await national.indexApi('/api/summary')).ok, true);
assert.equal(note.hidden, true);

response = new Response(JSON.stringify({ error: 'expired' }), { status: 401, headers: { 'Content-Type': 'application/json' } });
await assert.rejects(national.indexApi('/api/summary'), /sign-in required/i);
assert.equal(note.hidden, false);
assert.match(note.textContent, /Sign in \/ renew access/);

note.hidden = true;
response = new Response('<html>Access login</html>', { headers: { 'Content-Type': 'text/html' } });
await assert.rejects(national.indexApi('/api/summary'), /sign-in required/i);
assert.equal(note.hidden, false);

note.hidden = true;
requestError = new TypeError('Failed to fetch');
await assert.rejects(national.indexApi('/api/summary'), /connection failed/i);
assert.equal(note.hidden, false);
requestError = null;

note.hidden = true;
response = new Response(JSON.stringify({ error: 'origin down' }), { status: 503, headers: { 'Content-Type': 'application/json' } });
await assert.rejects(national.indexApi('/api/summary'), /origin down/);
assert.equal(note.hidden, true);

response = new Response(JSON.stringify({ error: 'expired' }), { status: 401, headers: { 'Content-Type': 'application/json' } });
await assert.rejects(local('/jobs/test'), /sign-in required/i);
assert.equal(note.hidden, false);
note.hidden = true;
response = new Response(JSON.stringify({ ok: true }), { headers: { 'Content-Type': 'application/json' } });
assert.equal((await local('/health')).ok, true);
assert.equal(note.hidden, true);

console.log('National and Biel session renewal checks passed');
