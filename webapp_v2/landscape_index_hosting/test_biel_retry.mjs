import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { runInNewContext } from 'node:vm';

const source = await readFile(new URL('../biel-local.js', import.meta.url), 'utf8');
const tail = source.slice(source.indexOf('function reset(){'), source.lastIndexOf('})();'));
let click, submissions = 0, polls = 0, drawn = 0, notice = '';
const button = { disabled: false, setAttribute() {}, addEventListener(_name, handler) { click = handler; } };
const context = {
  button, window: { addEventListener() {} }, host: { hidden: true, scrollIntoView() {} }, root: { replaceChildren() {} },
  objectURLs: [], URL: { revokeObjectURL() {} }, AbortController, DOMException, epoch: 0, active: null,
  selected: { nationalUploadId: 'a'.repeat(32), getBlob: async () => ({ size: 3, type: 'image/jpeg' }) },
  controller: null, message: value => { notice = value; }, isCurrent: () => {},
  request: async (_path, options) => { submissions++; assert.equal(options.headers['X-Landscape-National-Upload-Id'], 'a'.repeat(32));
    return { json: async () => ({ job_id: 'j'.repeat(32), upload_key: 'k'.repeat(32) }) }; },
  json: async () => { polls++; if (polls === 1) throw Error('temporary comparison outage'); return { status: 'complete' }; },
  drawResults: async () => { drawn++; }, fetch: async () => { throw Error('Unexpected cancellation'); },
  setTimeout, Promise, Date, Error,
};
runInNewContext(tail, context);
await click();
assert.equal(submissions, 1);
assert.equal(context.active.id, 'j'.repeat(32));
assert.match(notice, /Retry continues the same upload/);
assert.equal(button.disabled, false);
await click();
assert.equal(submissions, 1, 'retry must reuse the accepted job');
assert.equal(drawn, 1);
assert.equal(button.disabled, true);
console.log('Biel retry reuses its accepted upload');
