// QUALISCAPES post-equipment questionnaire: API worker.
// Static files in ./public are served by the assets binding; this worker handles /api/*.
//
// Every save is written to two independent D1 databases (DB and DB_BACKUP).
// The browser keeps its own copy and re-sends until both report success.

const MAX_BODY = 512 * 1024;
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const CODE_RE = /^[A-Za-z0-9_-]{1,32}$/;
const KEY_RE = /^[A-Za-z0-9_.-]{1,64}$/;

const json = (data, status = 200) =>
  new Response(JSON.stringify(data), {
    status,
    headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" },
  });

async function sameSecret(given, expected) {
  if (typeof given !== "string" || typeof expected !== "string" || !expected) return false;
  const enc = new TextEncoder();
  const [a, b] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(given)),
    crypto.subtle.digest("SHA-256", enc.encode(expected)),
  ]);
  const x = new Uint8Array(a), y = new Uint8Array(b);
  let diff = 0;
  for (let i = 0; i < x.length; i++) diff |= x[i] ^ y[i];
  return diff === 0;
}

async function studyKeyOk(request, env) {
  if (!env.STUDY_KEY) return true; // no access code configured
  return sameSecret(request.headers.get("x-study-key") || "", env.STUDY_KEY);
}

async function adminOk(request, env) {
  const auth = request.headers.get("authorization") || "";
  return sameSecret(auth.replace(/^Bearer\s+/i, ""), env.ADMIN_TOKEN || "");
}

const str = (v, max) => (v === null || v === undefined ? null : String(v).slice(0, max));

function validate(body) {
  if (!body || typeof body !== "object") return "body must be an object";
  const s = body.session;
  if (!s || typeof s !== "object") return "missing session";
  if (!UUID_RE.test(s.session_id || "")) return "invalid session_id";
  if (!CODE_RE.test(s.participant_code || "")) return "invalid participant_code";
  if (!Number.isInteger(s.revision) || s.revision < 0) return "invalid revision";
  if (!["in_progress", "completed"].includes(s.status)) return "invalid status";
  if (!s.answers || typeof s.answers !== "object") return "missing answers";
  if (!Array.isArray(body.changed)) return "missing changed list";
  for (const k of body.changed) if (!KEY_RE.test(k)) return "invalid item key";
  return null;
}

async function writePrimary(env, s, changed, now) {
  const stmts = [
    env.DB.prepare(
      `INSERT INTO sessions (session_id, participant_code, device_id, revision, status, started_at,
         completed_at, first_received, last_received, app_version, state_json)
       VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?8, ?9, ?10)
       ON CONFLICT(session_id) DO UPDATE SET
         participant_code = excluded.participant_code, device_id = excluded.device_id,
         revision = excluded.revision, status = excluded.status, started_at = excluded.started_at,
         completed_at = excluded.completed_at, last_received = excluded.last_received,
         app_version = excluded.app_version, state_json = excluded.state_json
       WHERE excluded.revision >= sessions.revision`
    ).bind(s.session_id, s.participant_code, str(s.device_id, 64), s.revision, s.status,
      str(s.started_at, 40), str(s.completed_at, 40), now, str(s.app_version, 32), JSON.stringify(s)),
  ];
  const logged = {};
  for (const key of changed) {
    const a = s.answers[key];
    if (!a || typeof a !== "object") continue;
    logged[key] = a;
    // Only overwrite an answer with a newer one, so late-arriving old requests cannot roll data back.
    stmts.push(
      env.DB.prepare(
        `INSERT INTO answers (session_id, item_key, participant_code, code, target, value, label,
           answered_at, rt_ms, context_json)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
         ON CONFLICT(session_id, item_key) DO UPDATE SET
           participant_code = excluded.participant_code, code = excluded.code, target = excluded.target,
           value = excluded.value, label = excluded.label, answered_at = excluded.answered_at,
           rt_ms = excluded.rt_ms, context_json = excluded.context_json
         WHERE excluded.answered_at >= COALESCE(answers.answered_at, '')`
      ).bind(s.session_id, key, s.participant_code, str(a.code, 16) || key.split(".")[0],
        str(a.target, 32), str(a.value, 20000), str(a.label, 200), str(a.t, 40),
        Number.isFinite(a.rt_ms) ? Math.round(a.rt_ms) : null,
        a.ctx ? JSON.stringify(a.ctx).slice(0, 2000) : null)
    );
  }
  stmts.push(
    env.DB.prepare(
      `INSERT INTO save_log (session_id, revision, received_at, changed_json) VALUES (?1, ?2, ?3, ?4)`
    ).bind(s.session_id, s.revision, now, JSON.stringify(logged))
  );
  await env.DB.batch(stmts); // batch = single transaction
}

async function writeBackup(env, s, now) {
  await env.DB_BACKUP.prepare(
    `INSERT INTO snapshots (session_id, participant_code, revision, status, received_at, state_json)
     VALUES (?1, ?2, ?3, ?4, ?5, ?6)
     ON CONFLICT(session_id) DO UPDATE SET
       participant_code = excluded.participant_code, revision = excluded.revision,
       status = excluded.status, received_at = excluded.received_at, state_json = excluded.state_json
     WHERE excluded.revision >= snapshots.revision`
  ).bind(s.session_id, s.participant_code, s.revision, s.status, now, JSON.stringify(s)).run();
}

async function handleSave(request, env) {
  if (!(await studyKeyOk(request, env))) return json({ ok: false, error: "wrong access code" }, 401);
  const text = await request.text();
  if (text.length > MAX_BODY) return json({ ok: false, error: "payload too large" }, 413);
  let body;
  try { body = JSON.parse(text); } catch { return json({ ok: false, error: "invalid JSON" }, 400); }
  const problem = validate(body);
  if (problem) return json({ ok: false, error: problem }, 400);

  const now = new Date().toISOString();
  const [primary, backup] = await Promise.allSettled([
    writePrimary(env, body.session, body.changed, now),
    writeBackup(env, body.session, now),
  ]);
  const result = {
    primary: primary.status === "fulfilled",
    backup: backup.status === "fulfilled",
    revision: body.session.revision,
    received_at: now,
  };
  if (!result.primary) console.error("primary write failed:", primary.reason?.message || primary.reason);
  if (!result.backup) console.error("backup write failed:", backup.reason?.message || backup.reason);
  result.ok = result.primary && result.backup;
  // 200 when both stores have it, 207 when only one has it (client keeps retrying), 503 when neither.
  return json(result, result.ok ? 200 : result.primary || result.backup ? 207 : 503);
}

async function handleExport(env) {
  const [sessions, answers, log, snapshots] = await Promise.allSettled([
    env.DB.prepare(
      `SELECT session_id, participant_code, device_id, revision, status, started_at, completed_at,
              first_received, last_received, app_version, state_json FROM sessions ORDER BY first_received`
    ).all(),
    env.DB.prepare(
      `SELECT session_id, item_key, participant_code, code, target, value, label, answered_at, rt_ms,
              context_json FROM answers ORDER BY participant_code, session_id, answered_at`
    ).all(),
    env.DB.prepare(`SELECT COUNT(*) AS n, MAX(id) AS last_id FROM save_log`).first(),
    env.DB_BACKUP.prepare(
      `SELECT session_id, participant_code, revision, status, received_at, state_json
       FROM snapshots ORDER BY received_at`
    ).all(),
  ]);
  const rows = (r) => (r.status === "fulfilled" ? r.value.results : null);
  return json({
    exported_at: new Date().toISOString(),
    primary_ok: sessions.status === "fulfilled" && answers.status === "fulfilled",
    backup_ok: snapshots.status === "fulfilled",
    sessions: rows(sessions),
    answers: rows(answers),
    save_log: log.status === "fulfilled" ? log.value : null,
    backup_snapshots: rows(snapshots),
  });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (!url.pathname.startsWith("/api/")) return env.ASSETS.fetch(request);
    try {
      if (url.pathname === "/api/health") return json({ ok: true, time: new Date().toISOString() });
      if (url.pathname === "/api/check" && request.method === "POST") {
        const ok = await studyKeyOk(request, env);
        return json({ ok, key_required: Boolean(env.STUDY_KEY) }, ok ? 200 : 401);
      }
      if (url.pathname === "/api/save" && request.method === "POST") return await handleSave(request, env);
      if (url.pathname === "/api/admin/export" && request.method === "GET") {
        if (!env.ADMIN_TOKEN) return json({ ok: false, error: "ADMIN_TOKEN is not configured" }, 503);
        if (!(await adminOk(request, env))) return json({ ok: false, error: "unauthorized" }, 401);
        return await handleExport(env);
      }
      return json({ ok: false, error: "not found" }, 404);
    } catch (err) {
      console.error(err);
      return json({ ok: false, error: "server error" }, 500);
    }
  },
};
