// Turns stored session snapshots into flat tables. Used by the admin page (browser)
// and by tools/sync_local.mjs (Node), so both produce identical files.
import { CODE_ORDER } from "./questionnaire.js";

/** Merge primary rows and backup snapshots: per session keep the copy with the highest revision. */
export function mergeSnapshots(exportData) {
  const best = new Map();
  const consider = (row, source) => {
    if (!row || !row.state_json) return;
    let state;
    try { state = JSON.parse(row.state_json); } catch { return; }
    const cur = best.get(row.session_id);
    if (!cur) best.set(row.session_id, { state, sources: [source], revisions: { [source]: row.revision } });
    else {
      cur.sources.push(source);
      cur.revisions[source] = row.revision;
      if ((state.revision ?? 0) > (cur.state.revision ?? 0)) cur.state = state;
    }
  };
  (exportData.sessions || []).forEach((r) => consider(r, "primary"));
  (exportData.backup_snapshots || []).forEach((r) => consider(r, "backup"));
  return [...best.values()].sort((a, b) => String(a.state.started_at).localeCompare(String(b.state.started_at)));
}

const csvCell = (v) => {
  if (v === null || v === undefined) return "";
  const s = String(v);
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};
export const toCsv = (rows) => "﻿" + rows.map((r) => r.map(csvCell).join(",")).join("\r\n") + "\r\n";

function keyOrder(a, b) {
  const [ca, ta = ""] = a.split("."), [cb, tb = ""] = b.split(".");
  const ia = CODE_ORDER.indexOf(ca), ib = CODE_ORDER.indexOf(cb);
  return (ia < 0 ? 999 : ia) - (ib < 0 ? 999 : ib) || ta.localeCompare(tb);
}

const answered = (a) => a && a.value !== null && a.value !== undefined && a.value !== "";

/** One row per answered item. */
export function longTable(states) {
  const rows = [["participant_code", "session_id", "session_status", "item_key", "code", "target",
    "value", "label", "answered_at", "rt_ms", "context"]];
  for (const s of states) {
    for (const key of Object.keys(s.answers || {}).sort(keyOrder)) {
      const a = s.answers[key];
      if (!answered(a)) continue;
      rows.push([s.participant_code, s.session_id, s.status, key, a.code, a.target, a.value, a.label,
        a.t, a.rt_ms, a.ctx ? JSON.stringify(a.ctx) : ""]);
    }
  }
  return rows;
}

/** One row per session, one column per item. */
export function wideTable(states) {
  const keys = new Set();
  states.forEach((s) => Object.entries(s.answers || {}).forEach(([k, a]) => answered(a) && keys.add(k)));
  const cols = [...keys].sort(keyOrder);
  const rows = [["participant_code", "session_id", "status", "started_at", "completed_at", "revision",
    "device_id", "seed", "app_version", "n_answered", ...cols]];
  for (const s of states) {
    const n = Object.values(s.answers || {}).filter(answered).length;
    rows.push([s.participant_code, s.session_id, s.status, s.started_at, s.completed_at, s.revision,
      s.device_id, s.seed, s.app_version, n, ...cols.map((k) => (answered(s.answers?.[k]) ? s.answers[k].value : ""))]);
  }
  return rows;
}
