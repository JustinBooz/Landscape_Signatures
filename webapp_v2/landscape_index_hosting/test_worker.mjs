import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const source = await readFile(new URL('./pages_worker.mjs', import.meta.url), 'utf8');
const worker = (await import('data:text/javascript;base64,' + Buffer.from(source).toString('base64'))).default;
const key = 's'.repeat(40);
const calls = [];
let simulateLimit = false;
globalThis.fetch = async (target, options) => {
  calls.push({ target: String(target), method: options.method, key: options.headers.get('X-Landscape-Origin-Key'),
    accessJwt: options.headers.get('X-Landscape-Access-Jwt'), nationalId: options.headers.get('X-Landscape-National-Upload-Id'), body: options.body?.byteLength || 0 });
  if (simulateLimit) return new Response(JSON.stringify({ error: 'Analysis is busy' }), { status: 429,
    headers: { 'Content-Type': 'application/json', 'Retry-After': '123', 'Set-Cookie': 'hidden=x' } });
  return new Response(JSON.stringify({ ok: true }), { status: 202, headers: { 'Content-Type': 'application/json', 'Set-Cookie': 'hidden=x' } });
};
const env = { ASSETS: { fetch: async () => new Response('static') }, LANDSCAPE_INDEX_PUBLIC_ENABLED: '1', LANDSCAPE_INDEX_ORIGIN_KEY: key };
const site = 'https://landscape-signatures.com';
const accessHeader = { 'Cf-Access-Jwt-Assertion': 'test-signed-token' };
assert.equal(await (await worker.fetch(new Request(site + '/atlas'), env)).text(), 'static');
const alternate = 'https://preview.swiss-landscape-signatures.pages.dev';
assert.equal((await worker.fetch(new Request(alternate + '/api/summary'), env)).status, 404);
assert.equal((await worker.fetch(new Request(alternate + '/api/uploads', { method: 'POST', body: 'x',
  headers: { Origin: alternate, 'Content-Type': 'image/jpeg' } }), env)).status, 404);
assert.equal(calls.length, 0);
assert.equal((await worker.fetch(new Request(site + '/api/summary'), env)).status, 401);
assert.equal((await worker.fetch(new Request(site + '/api/session'), env)).status, 401);
assert.equal(calls.length, 0);
assert.equal((await worker.fetch(new Request(site + '/api/summary', { headers: accessHeader }), { ASSETS: env.ASSETS })).status, 503);
assert.equal((await worker.fetch(new Request(site + '/api/predictor/status', { headers: accessHeader }), env)).status, 404);
const session = await worker.fetch(new Request(site + '/api/session', { headers: accessHeader }), env);
assert.equal(session.status, 302);
assert.equal(session.headers.get('Location'), '/access.html?verified=1');
const sessionCheck = await worker.fetch(new Request(site + '/api/session?check=1', { headers: accessHeader }), env);
assert.equal(sessionCheck.status, 200);
assert.deepEqual(await sessionCheck.json(), { authenticated: true });
assert.equal(sessionCheck.headers.get('Cache-Control'), 'no-store');
const summary = await worker.fetch(new Request(site + '/api/summary', { headers: accessHeader }), env);
assert.equal(summary.status, 202);
assert.equal(summary.headers.get('Set-Cookie'), null);
assert.equal(summary.headers.get('Cache-Control'), 'no-store');
assert.equal(calls.at(-1).target, 'https://index-api.landscape-signatures.com/api/summary');
assert.equal(calls.at(-1).accessJwt, 'test-signed-token');
const upload = new Request(site + '/api/uploads', { method: 'POST', body: new Uint8Array([1, 2, 3]),
  headers: { ...accessHeader, Origin: site, 'Content-Type': 'image/jpeg' } });
assert.equal((await worker.fetch(upload, env)).status, 202);
assert.equal(calls.at(-1).body, 3);
assert.equal(calls.at(-1).key, key);
const cross = new Request(site + '/api/uploads', { method: 'POST', body: 'x', headers: { ...accessHeader, Origin: 'https://external.example' } });
assert.equal((await worker.fetch(cross, env)).status, 403);
assert.equal((await worker.fetch(new Request(site + '/api/uploads', { method: 'POST', body: new Uint8Array(24 * 1024 * 1024 + 1),
  headers: { ...accessHeader, Origin: site, 'Content-Type': 'image/jpeg' } }), env)).status, 413);
console.log('Pages worker route, disabled state, upload and header checks pass');
const bielKey='k'.repeat(32);
const bielHeaders={...accessHeader,Origin:site,'Content-Type':'application/json','X-Upload-Key':bielKey};
const nationalId='a'.repeat(32);
const paired = new Request(site+'/api/biel/v1/uploads',{method:'POST',body:new Uint8Array([1,2,3]),
  headers:{...accessHeader,Origin:site,'Content-Type':'image/jpeg','X-Landscape-National-Upload-Id':nationalId}});
assert.equal((await worker.fetch(paired,env)).status,202);
assert.equal(calls.at(-1).nationalId,nationalId);
assert.equal((await worker.fetch(new Request(site+'/api/biel/v1/uploads',{method:'POST',body:'x',
  headers:{...accessHeader,Origin:site,'Content-Type':'image/jpeg','X-Landscape-National-Upload-Id':'bad'}}),env)).status,400);
simulateLimit=true;
const limited=await worker.fetch(new Request(site+'/api/summary',{headers:accessHeader}),env);
assert.equal(limited.status,429);assert.equal(limited.headers.get('Retry-After'),'123');assert.equal(limited.headers.get('Set-Cookie'),null);
simulateLimit=false;
assert.equal((await worker.fetch(new Request(site+'/api/biel/v1/search',{method:'POST',headers:bielHeaders,body:'{"query":{"upload":"x"}}'}),env)).status,202);
assert.equal(calls.at(-1).target,'https://index-api.landscape-signatures.com/api/biel/v1/search');
assert.equal((await worker.fetch(new Request(site+'/api/biel/v1/search',{method:'POST',headers:{...bielHeaders,Origin:'https://untrusted.example'},body:'{}'}),env)).status,403);
assert.equal((await worker.fetch(new Request(site+'/api/biel/v1/search',{method:'POST',headers:bielHeaders,body:'x'.repeat(16385)}),env)).status,413);
assert.equal((await worker.fetch(new Request(site+'/api/biel/v1/uploads/'+ 'a'.repeat(32)+'/crop.png',{headers:accessHeader}),env)).status,202);
assert.equal((await worker.fetch(new Request(site+'/api/biel/v1/jobs/'+ 'a'.repeat(32),{method:'DELETE',headers:bielHeaders}),env)).status,202);
assert.equal((await worker.fetch(new Request(site+'/api/biel/v1/admin',{headers:accessHeader}),env)).status,404);
console.log('Biel route bounds and shared Access gate pass');
