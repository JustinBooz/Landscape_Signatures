import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { runInNewContext } from 'node:vm';

const source = await readFile(new URL('../access.js', import.meta.url), 'utf8');
const html = await readFile(new URL('../access.html', import.meta.url), 'utf8');
assert.match(html, /id="access-signin" href="\/api\/session"/);
assert.match(html, /id="access-return" href="\/#\/landscape-index"/);

async function visit({ response, query = '', saved, reject = false }) {
  const nodes = Object.fromEntries(['access-title', 'access-status', 'access-signin', 'access-return']
    .map(id => [id, { textContent: '', hidden: false, href: '/#/landscape-index' }]));
  const redirects = [];
  const context = {
    document: { getElementById: id => nodes[id] },
    sessionStorage: { getItem: () => saved },
    location: { search: query, replace: target => redirects.push(target) },
    fetch: async () => { if (reject) throw Error('offline'); return response; },
    URLSearchParams,
  };
  runInNewContext(source, context);
  await new Promise(resolve => setImmediate(resolve));
  return { nodes, redirects };
}

const active = await visit({
  response: new Response(JSON.stringify({ authenticated: true }), { headers: { 'Content-Type': 'application/json' } }),
  saved: '#/landscape-index?image=42',
});
assert.match(active.nodes['access-title'].textContent, /active/);
assert.equal(active.nodes['access-signin'].hidden, true);
assert.equal(active.nodes['access-return'].href, '/#/landscape-index?image=42');
assert.deepEqual(active.redirects, []);

const expired = await visit({ response: new Response(null, { status: 401 }) });
assert.deepEqual(expired.redirects, ['/api/session']);
const returnedExpired = await visit({ response: new Response(null, { status: 401 }), query: '?verified=1' });
assert.deepEqual(returnedExpired.redirects, []);
assert.match(returnedExpired.nodes['access-title'].textContent, /could not be confirmed/);
const offline = await visit({ reject: true, query: '?verified=1', saved: 'https://evil.example/' });
assert.deepEqual(offline.redirects, []);
assert.equal(offline.nodes['access-return'].href, '/#/landscape-index');
console.log('Access recovery handles active, expired, failed-return and offline states');
