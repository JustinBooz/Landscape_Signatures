// Cloudflare Pages advanced-mode Function. Package as _worker.js only for a
// reviewed Landscape Index release. The default is deliberately unavailable.
const ORIGIN = 'https://index-api.landscape-signatures.com';
const API_GET = [
  /^\/api\/summary$/,
  /^\/api\/image\/[0-9]+$/,
  /^\/api\/uploads\/[0-9a-f]{32}$/,
  /^\/api\/relationships\/[0-9]+$/,
  /^\/api\/relationships\/(?:image\/[0-9]+|upload\/[0-9a-f]{32})$/,
  /^\/api\/geolocation\/(?:image\/[0-9]+|upload\/[0-9a-f]{32})$/,
  /^\/api\/atom\/a[0-9]{1,5}\/map$/,
  /^\/api\/map(?:\/photos)?$/,
  /^\/api\/photo\/[0-9]+$/,
  /^\/uploads\/[0-9a-f]{32}\/preview\.jpg$/,
  /^\/(?:photos|seed-photos)\/[0-9]+\.jpg$/,
];
const BIEL_GET = [
  /^\/api\/biel\/v1\/(?:health|ready|manifest|coverage)$/,
  /^\/api\/biel\/v1\/jobs\/[A-Za-z0-9_-]{32}$/,
  /^\/api\/biel\/v1\/uploads\/[A-Za-z0-9_-]{32}\/(?:graph|visualization|crop\.png|display\.jpg)$/,
  /^\/api\/biel\/v1\/images\/[0-9a-f]{64}\/(?:graph|visualization|crop\.jpg|original\.jpg)$/,
  /^\/api\/biel\/v1\/searches\/[A-Za-z0-9_-]{16,64}$/,
  /^\/api\/biel\/v1\/matches\/[A-Za-z0-9_-]{16,64}\/[0-9]{1,4}(?:\/fields)?$/,
  /^\/api\/biel\/v1\/evidence\/[A-Za-z0-9_-]{16,64}\.json$/,
];
const BIEL_JSON = new Set(['/api/biel/v1/search', '/api/biel/v1/map/observed', '/api/biel/v1/map/model']);
const JSON_HEADERS = { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' };
const MAX_UPLOAD = 24 * 1024 * 1024;
// Add the current site's credit when serving the frozen v1 archive without
// changing any archived file or its verified hash.
const ARCHIVE_CREDIT = '<footer id="ls-archive-credit" aria-label="Site credit" style="position:fixed;z-index:2147483647;left:0;right:0;bottom:0;box-sizing:border-box;min-height:30px;padding:5px 16px;border-top:1px solid #303034;background:#000;color:#b7b7b7;font:12px/20px Arial,sans-serif">© <a href="https://justinbooz.com/" target="_blank" rel="noopener noreferrer" style="color:#eee;text-decoration:none">Justin Booz</a> 2026</footer><script>if(self!==top){document.getElementById("ls-archive-credit").hidden=true}else if(location.pathname.endsWith("/field3d")||location.pathname.endsWith("/field3d.html")){for(const id of ["legend","hint"])document.getElementById(id)?.style.setProperty("bottom","54px","important")}</script>';

async function readUpload(request, max = MAX_UPLOAD) {
  const chunks = [];
  let size = 0;
  const reader = request.body?.getReader();
  if (!reader) return null;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > max) {
      await reader.cancel();
      return null;
    }
    chunks.push(value);
  }
  if (!size) return null;
  const data = new Uint8Array(size);
  let offset = 0;
  for (const part of chunks) { data.set(part, offset); offset += part.byteLength; }
  return data;
}

function error(status, message) {
  return new Response(JSON.stringify({ error: message }), { status, headers: JSON_HEADERS });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method === 'GET' && url.pathname.startsWith('/archive/v1/')) {
      const headers = new Headers(request.headers);
      headers.delete('If-None-Match');
      headers.delete('If-Modified-Since');
      const archived = await env.ASSETS.fetch(new Request(request, { headers }));
      if (archived.ok && archived.headers.get('Content-Type')?.includes('text/html')) {
        const rewritten = new HTMLRewriter().on('body', {
          element(element) { element.append(ARCHIVE_CREDIT, { html: true }); },
        }).transform(archived);
        const responseHeaders = new Headers(rewritten.headers);
        responseHeaders.delete('Content-Length');
        responseHeaders.delete('ETag');
        responseHeaders.set('Cache-Control', 'no-cache');
        return new Response(rewritten.body, { status: rewritten.status, headers: responseHeaders });
      }
      return archived;
    }
    const dynamic = url.pathname.startsWith('/api/') || url.pathname.startsWith('/uploads/') ||
      url.pathname.startsWith('/photos/') || url.pathname.startsWith('/seed-photos/');
    if (!dynamic) return env.ASSETS.fetch(request);
    // Only the canonical hostname can reach paid analysis. Pages deployment and
    // preview URLs must not bypass the student Access policy on that hostname.
    if (url.hostname !== 'landscape-signatures.com') return error(404, 'Not found.');
    // Cloudflare Access injects this signed application token after login. The
    // gateway validates its signature, audience and allowed email domain. In
    // particular, old immutable Pages deployments cannot forward this header.
    const accessJwt = request.headers.get('Cf-Access-Jwt-Assertion');
    if (!accessJwt || accessJwt.length > 16384) return error(401, 'Sign in with your USI or ETH email to use this service.');
    if (request.method === 'GET' && url.pathname === '/api/session') {
      if (url.searchParams.get('check') === '1') {
        return new Response(JSON.stringify({ authenticated: true }), { status: 200, headers: JSON_HEADERS });
      }
      return new Response(null, { status: 302, headers: { Location: '/access.html?verified=1', 'Cache-Control': 'no-store' } });
    }
    if (env.LANDSCAPE_INDEX_PUBLIC_ENABLED !== '1' ||
        typeof env.LANDSCAPE_INDEX_ORIGIN_KEY !== 'string' ||
        env.LANDSCAPE_INDEX_ORIGIN_KEY.length < 32) {
      return error(503, 'Landscape Index uploads are not available yet.');
    }
    if (url.search.length > 2048) return error(414, 'Request is too long.');
    const biel = url.pathname.startsWith('/api/biel/v1/');
    const get = request.method === 'GET' && [...API_GET,...BIEL_GET].some(pattern => pattern.test(url.pathname));
    const upload = request.method === 'POST' && ['/api/uploads','/api/biel/v1/uploads'].includes(url.pathname);
    const jsonPost = request.method === 'POST' && BIEL_JSON.has(url.pathname);
    const remove = request.method === 'DELETE' && /^\/api\/biel\/v1\/jobs\/[A-Za-z0-9_-]{32}$/.test(url.pathname);
    if (!get && !upload && !jsonPost && !remove) return error(404, 'Not found.');
    let body;
    if (upload || jsonPost || remove) {
      const origin = request.headers.get('Origin');
      if (origin && origin !== url.origin) return error(403, 'Only uploads from this website are accepted.');
    }
    if (upload) {
      const kind = request.headers.get('Content-Type');
      if (!['image/jpeg', 'image/png', 'image/webp'].includes(kind)) return error(415, 'Choose a JPEG, PNG or WebP image.');
      const length = Number(request.headers.get('Content-Length'));
      if (Number.isFinite(length) && length > (biel ? 20 * 1024 * 1024 : MAX_UPLOAD)) return error(413, 'Choose an image smaller than 24 MiB.');
      body = await readUpload(request, biel ? 20 * 1024 * 1024 : MAX_UPLOAD);
      if (!body) return error(413, 'Choose an image smaller than 24 MiB.');
    }
    if (jsonPost) {
      if (request.headers.get('Content-Type') !== 'application/json') return error(415, 'JSON required.');
      body = await readUpload(request, 16384);
      if (!body) return error(413, 'Request exceeds its bound.');
    }
    const target = new URL(url.pathname + url.search, ORIGIN);
    const headers = new Headers();
    headers.set('X-Landscape-Origin-Key', env.LANDSCAPE_INDEX_ORIGIN_KEY);
    headers.set('X-Landscape-Access-Jwt', accessJwt);
    headers.set('X-Landscape-Client-IP', request.headers.get('CF-Connecting-IP') || 'unknown');
    if (biel) {
      const key = request.headers.get('X-Upload-Key');
      if (key && !/^[A-Za-z0-9_-]{32}$/.test(key)) return error(400, 'Invalid upload key.');
      if (key) headers.set('X-Upload-Key',key);
      if (upload) {
        const nationalId = request.headers.get('X-Landscape-National-Upload-Id');
        if (nationalId && !/^[0-9a-f]{32}$/.test(nationalId)) return error(400, 'Invalid national upload ID.');
        if (nationalId) headers.set('X-Landscape-National-Upload-Id', nationalId);
      }
    }
    if (upload || jsonPost) headers.set('Content-Type', request.headers.get('Content-Type') || 'application/octet-stream');
    let upstream;
    try {
      upstream = await fetch(target, { method: request.method, headers, body, redirect: 'manual' });
    } catch (_) {
      return error(503, 'Landscape Index analysis is temporarily unavailable.');
    }
    const responseHeaders = new Headers({ 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
      'Referrer-Policy': 'no-referrer', 'Cross-Origin-Resource-Policy': 'same-origin' });
    const contentType = upstream.headers.get('Content-Type');
    if (contentType) responseHeaders.set('Content-Type', contentType);
    const retryAfter = upstream.headers.get('Retry-After');
    if (upstream.status === 429 && retryAfter && /^\d{1,5}$/.test(retryAfter)) responseHeaders.set('Retry-After', retryAfter);
    return new Response(upstream.body, { status: upstream.status, headers: responseHeaders });
  },
};
