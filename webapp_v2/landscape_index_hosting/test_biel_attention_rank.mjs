import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { runInNewContext } from 'node:vm';

const source = await readFile(new URL('../biel-local.js', import.meta.url), 'utf8');
const start = source.indexOf('function attentionRankings(');
const end = source.indexOf('\nfunction buildViewer(', start);
assert.ok(start >= 0 && end > start, 'the browser must expose the ranking calculation');
const calculate = runInNewContext(`${source.slice(start, end)}\nattentionRankings`);

// Unequal source areas distinguish patch-weighted incoming attention from a
// simple column sum. The self terms contribute to node rank but not link rank.
const nodes = [{ id: 'A', cells: 600 }, { id: 'B', cells: 300 }];
const rank = calculate(nodes, { mass: [[0.2, 0.7], [0.4, 0.3]] });
assert.deepEqual(Array.from(rank.nodes, n => n.id), ['B', 'A']);
assert.deepEqual(Array.from(rank.nodes, n => n.rank), [1, 2]);
assert.ok(Math.abs(rank.byNode.B.received - (2/3*0.7 + 1/3*0.3)) < 1e-12);
assert.ok(Math.abs(rank.byNode.A.received - (2/3*0.2 + 1/3*0.4)) < 1e-12);
assert.ok(Math.abs(rank.byNode.B.perPatch - rank.byNode.B.received/(300/1089)) < 1e-12);
assert.deepEqual(Array.from(rank.links, link => `${link.from}>${link.to}`), ['A>B', 'B>A']);
assert.deepEqual(Array.from(rank.links, link => link.rank), [1, 2]);
assert.ok(Math.abs(rank.byLink['A\u0000B'].flow - 2/3*0.7) < 1e-12);
assert.equal(rank.links.length, 2, 'self attention is not a directed inter-area link');

const changed = calculate(nodes, { mass: [[0.8, 0.1], [0.1, 0.8]] });
assert.equal(changed.nodes[0].id, 'A', 'a different model layer can change the rank');
assert.equal(calculate(nodes, null).nodes.length, 0, 'missing attention must not produce ranks');
assert.equal(calculate([{ id: 'A', cells: 0 }], { mass: [[1]] }).nodes.length, 0);
assert.match(source, /Position score share/);
assert.match(source, /p\.score_share!=null/);
const report = await readFile(new URL('../biel-report.js', import.meta.url), 'utf8');
const reportStart = report.indexOf('function regions(');
const reportEnd = report.indexOf('\n  function matches(', reportStart);
assert.ok(reportStart >= 0 && reportEnd > reportStart);
const written = [];
const reportRegions = runInNewContext(`${report.slice(reportStart, reportEnd)}\nregions`, {
  arr: value => Array.isArray(value) ? value : [],
  num: value => Number.isFinite(Number(value)) ? Number(value) : null,
  txt: value => String(value ?? ''),
  C: { dark: 'black', muted: 'grey', ink: 'ink' },
  paragraph() {},
  line: (_ctx, value) => written.push(value),
});
reportRegions({}, { x: 0, y: 0, w: 1000, h: 900 }, {
  levels: { '4': { nodes: [{ id: 'A', share: .5 }, { id: 'B', share: .25 }] } },
}, { level: 4, attentionRanks: rank.nodes });
assert.match(written[0], /B · attention #1 \(56\.7%\)/);
assert.match(written[2], /A · attention #2 \(26\.7%\)/);
console.log('Biel attention ranks: weighted incoming, directed flow, missing data and layer change pass');
