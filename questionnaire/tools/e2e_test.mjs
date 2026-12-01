// End-to-end check against a running `npm run dev` server (default http://localhost:8799).
// Fills in a whole questionnaire, including a spell without network, and verifies both databases.
// Needs Playwright (npm i -D playwright, or a global install with NODE_PATH set).
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)("playwright");
import assert from "node:assert/strict";

const base = process.env.QS_URL || "http://localhost:8799";
const admin = process.env.QS_ADMIN_TOKEN || "test-admin";
const studyKey = process.env.QS_STUDY_KEY || "test-study";
const shots = process.env.QS_SHOTS;
const code = "T" + Date.now().toString().slice(-6);

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1366, height: 1024 } });
page.on("dialog", (d) => d.accept());
page.on("pageerror", (e) => { console.error("PAGE ERROR", e); process.exitCode = 1; });
await page.goto(base);
await page.fill("input[type=text]", code);
await page.fill("input[type=password]", "wrong");
await page.click("text=Start questionnaire");
await page.waitForSelector("text=The access code is not correct.");
await page.fill("input[type=password]", studyKey);
await page.click("text=Start questionnaire");

let n = 0, offline = false;
const seen = {};
for (;;) {
  await page.waitForSelector("#next");
  const type = await page.evaluate(() => {
    const s = JSON.parse(localStorage.getItem("qs.session." + JSON.parse(localStorage.getItem("qs.current"))));
    return s.pages[s.page_index].type + ":" + s.pages[s.page_index].id;
  });
  const kind = type.split(":")[0];
  seen[kind] = (seen[kind] || 0) + 1;
  if (n === 12) { await page.route("**/api/save", (r) => r.abort()); offline = true; } // network drops
  if (n === 30) { await page.unroute("**/api/save"); offline = false; }                 // and returns
  // Answer: every radio group gets its 2nd option, text boxes get text, numbers a value.
  for (const g of await page.$$("[role=radiogroup]")) if (await g.isVisible()) await (await g.$$("button"))[1].click();
  for (const t of await page.$$("textarea")) if (await t.isVisible()) await t.fill(`Free text, with "quotes", commas\nand a new line (${type}).`);
  for (const i of await page.$$("input[type=number]")) await i.fill("27");
  for (const s of await page.$$("select")) await s.selectOption("CH-ZH");
  if (shots && seen[kind] === 1) await page.screenshot({ path: `${shots}/${kind}_${type.split(":")[1]}.png`, fullPage: true });
  if (kind === "describe" && seen[kind] === 2) { // leave one item unanswered: needs a second press
    await page.fill("textarea", "");
    await page.click("#next");
    await page.waitForSelector("text=not answered");
  }
  const last = (await page.textContent("#next")) === "Finish";
  await page.click("#next");
  n++;
  if (last) break;
}
assert.equal(offline, false);
await page.waitForSelector("text=Your responses have been saved.", { timeout: 60000 });
if (shots) await page.screenshot({ path: `${shots}/end.png` });

const data = await (await fetch(`${base}/api/admin/export`, { headers: { authorization: `Bearer ${admin}` } })).json();
const row = data.sessions.find((s) => s.participant_code === code);
const snap = data.backup_snapshots.find((s) => s.participant_code === code);
assert.ok(row && snap, "session present in both databases");
assert.equal(row.status, "completed");
assert.equal(row.revision, snap.revision);
assert.equal(row.state_json, snap.state_json);
const state = JSON.parse(row.state_json);
const answers = data.answers.filter((a) => a.session_id === row.session_id);
assert.equal(answers.length, Object.values(state.answers).length, "answers table matches the snapshot");
// 7 similarity + 9 descriptions (one skipped) + 60 qualities + 4 change + 8 familiarity + 3 + 8 + 2 (H1 = No hides H1_text)
const nonNull = answers.filter((a) => a.value !== null).length;
assert.equal(nonNull, 7 + 9 + 60 + 4 + 8 + 3 + 8 + 2, `answered items: ${nonNull}`);
assert.deepEqual(seen, { intro: 5, similarity: 7, describe: 10, qualities: 10, change: 2, familiarity: 8, form: 3 });
assert.equal((await fetch(`${base}/api/admin/export`)).status, 401);
assert.equal((await fetch(`${base}/api/save`, { method: "POST", body: "{}" })).status, 401);

if (shots) {
  await page.goto(`${base}/admin.html`);
  await page.fill("#token", admin);
  await page.click("#load");
  await page.waitForSelector("#rows tr");
  await page.screenshot({ path: `${shots}/admin.png`, fullPage: true });
}
await browser.close();
console.log(`OK: ${n} pages, ${nonNull} answers stored in both databases for ${code}`);
