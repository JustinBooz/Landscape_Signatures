#!/usr/bin/env node
// Keeps a continuously updated local copy of all questionnaire responses.
//
//   QS_URL=https://<your-worker-domain> QS_ADMIN_TOKEN=... node tools/sync_local.mjs
//   options: --once (single run)  --interval <seconds, default 20>  --out <folder, default ./local_data>
//
// The two variables can also be put in a file named .env next to package.json.
// Nothing is ever deleted locally: a session file is only replaced by a newer revision,
// so the local copy survives even if the online databases are emptied.
import { mkdirSync, writeFileSync, renameSync, readFileSync, readdirSync, existsSync, appendFileSync } from "node:fs";
import { join } from "node:path";
import { mergeSnapshots, longTable, wideTable, toCsv } from "../public/export_format.js";

const envFile = new URL("../.env", import.meta.url);
if (existsSync(envFile))
  for (const line of readFileSync(envFile, "utf8").split(/\r?\n/)) {
    const m = line.match(/^\s*([A-Z_]+)\s*=\s*(.*?)\s*$/);
    if (m && !(m[1] in process.env)) process.env[m[1]] = m[2].replace(/^["']|["']$/g, "");
  }
const arg = (name, fallback) => {
  const i = process.argv.indexOf(name);
  return i > -1 ? process.argv[i + 1] : fallback;
};
const once = process.argv.includes("--once");
const interval = Number(arg("--interval", 20)) * 1000;
const out = arg("--out", "local_data");
const base = (process.env.QS_URL || "").replace(/\/$/, "");
const token = process.env.QS_ADMIN_TOKEN;
if (!base || !token) { console.error("Set QS_URL and QS_ADMIN_TOKEN (environment or .env file)."); process.exit(2); }

for (const d of ["sessions", "archive"]) mkdirSync(join(out, d), { recursive: true });
const atomic = (file, text) => { writeFileSync(file + ".tmp", text); renameSync(file + ".tmp", file); };
const log = (msg) => {
  const line = `${new Date().toISOString()} ${msg}`;
  console.log(line);
  appendFileSync(join(out, "sync_log.txt"), line + "\n");
};
const safe = (s) => String(s).replace(/[^A-Za-z0-9_-]/g, "_");
let lastSummary = "";

async function run() {
  const res = await fetch(`${base}/api/admin/export`, { headers: { authorization: `Bearer ${token}` } });
  if (!res.ok) throw new Error(`export failed: HTTP ${res.status}`);
  const text = await res.text();
  const data = JSON.parse(text);

  // 1. Raw export exactly as received, plus one archived copy per day.
  atomic(join(out, "export_latest.json"), text);
  atomic(join(out, "archive", `export_${new Date().toISOString().slice(0, 10)}.json`), text);

  // 2. One file per session; only ever replaced by a newer revision.
  let updated = 0;
  for (const { state } of mergeSnapshots(data)) {
    const file = join(out, "sessions", `${safe(state.participant_code)}__${safe(state.session_id)}.json`);
    let have = -1;
    if (existsSync(file)) try { have = JSON.parse(readFileSync(file, "utf8")).revision ?? -1; } catch {}
    if ((state.revision ?? 0) > have) { atomic(file, JSON.stringify(state, null, 1)); updated++; }
  }

  // 3. Tables rebuilt from the local session files.
  const states = readdirSync(join(out, "sessions")).filter((f) => f.endsWith(".json"))
    .map((f) => JSON.parse(readFileSync(join(out, "sessions", f), "utf8")))
    .sort((a, b) => String(a.started_at).localeCompare(String(b.started_at)));
  atomic(join(out, "responses_wide.csv"), toCsv(wideTable(states)));
  atomic(join(out, "responses_long.csv"), toCsv(longTable(states)));

  const summary = `${states.length} sessions local (${states.filter((s) => s.status === "completed").length} completed), ` +
    `primary ${data.primary_ok ? "ok" : "UNAVAILABLE"}, backup ${data.backup_ok ? "ok" : "UNAVAILABLE"}`;
  if (updated || summary !== lastSummary) log(`${updated} session file(s) updated; ${summary}`);
  lastSummary = summary;
}

for (;;) {
  try { await run(); } catch (e) { log(`ERROR ${e.message}`); if (once) process.exit(1); }
  if (once) break;
  await new Promise((r) => setTimeout(r, interval));
}
