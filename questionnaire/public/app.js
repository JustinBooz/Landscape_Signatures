// QUALISCAPES post-equipment questionnaire: participant interface.
//
// Every answer is (1) written to this device's storage immediately and (2) uploaded to the
// server, which stores it in two databases. Uploads are retried until both confirm.
import { APP_VERSION, PARTS, ITEMS, CANTONS, buildPlan, pageItems } from "./questionnaire.js";

const $app = document.getElementById("app");
const $progress = document.getElementById("progress");
const $where = document.getElementById("where");
const $sync = document.getElementById("sync");

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === false || v === null || v === undefined) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false) el.append(kid);
  return el;
}

// ---------- device storage ----------

const store = {
  get(k, fallback = null) {
    try { const v = localStorage.getItem(k); return v === null ? fallback : JSON.parse(v); } catch { return fallback; }
  },
  set(k, v) {
    try { localStorage.setItem(k, JSON.stringify(v)); return true; }
    catch (e) { console.error("device storage failed", e); storageBroken = true; return false; }
  },
};
let storageBroken = false;
const sessions = {}; // id -> session (single in-memory copy per session)
const metas = {};    // id -> { dirty: {key: counter}, synced_revision, primary, backup, error }
const ids = () => store.get("qs.ids", []);
function getSession(id) { return (sessions[id] ??= store.get(`qs.session.${id}`)); }
function getMeta(id) {
  return (metas[id] ??= store.get(`qs.meta.${id}`) || { dirty: {}, synced_revision: -1, primary: false, backup: false, error: null });
}
function persist(id) {
  store.set(`qs.session.${id}`, sessions[id]);
  store.set(`qs.meta.${id}`, metas[id]);
}
const isSynced = (id) => {
  const s = getSession(id), m = getMeta(id);
  return Boolean(s) && m.synced_revision === s.revision && m.primary && m.backup && !Object.keys(m.dirty).length;
};

function deviceId() {
  let d = store.get("qs.device");
  if (!d) { d = "dev-" + crypto.randomUUID().slice(0, 8); store.set("qs.device", d); }
  return d;
}

// ---------- state ----------

let stimuli = null, sceneById = {};
let S = null;          // current session
let pageEnteredAt = 0;
let skipArmed = false;

function touch(changedKeys = []) {
  S.revision += 1;
  S.updated_at = new Date().toISOString();
  const m = getMeta(S.session_id);
  for (const k of changedKeys) m.dirty[k] = (m.dirty[k] || 0) + 1;
  persist(S.session_id);
  updateSyncBadge();
  scheduleSync();
}

function setAnswer(def, value, label) {
  const empty = value === null || value === undefined || value === "";
  S.answers[def.key] = {
    code: def.code, target: def.target, value: empty ? null : value, label: empty ? null : label ?? null,
    t: new Date().toISOString(), rt_ms: Math.round(performance.now() - pageEnteredAt), ctx: def.ctx || undefined,
  };
  document.querySelector(`[data-key="${def.key}"]`)?.classList.remove("missing");
  touch([def.key]);
}
const valueOf = (key) => S.answers[key]?.value ?? null;

function startSession(code) {
  const seed = crypto.getRandomValues(new Uint32Array(1))[0];
  S = {
    schema: 1, app_version: APP_VERSION, session_id: crypto.randomUUID(), participant_code: code,
    device_id: deviceId(), seed, revision: 0, status: "in_progress",
    started_at: new Date().toISOString(), updated_at: null, completed_at: null,
    user_agent: navigator.userAgent, viewport: `${innerWidth}x${innerHeight}`,
    stimuli: stimuli.scenes.map(({ id, location, time, image }) => ({ id, location, time: time || null, image })),
    pages: buildPlan(stimuli, seed), page_index: 0, page_ms: {}, answers: {},
  };
  sessions[S.session_id] = S;
  getMeta(S.session_id);
  store.set("qs.ids", [...ids(), S.session_id]);
  store.set("qs.current", S.session_id);
  touch();
  showPage();
}

// ---------- upload ----------

let syncTimer = null, syncing = false, syncAgain = false, backoff = 0;
function scheduleSync(delay = 700) { clearTimeout(syncTimer); syncTimer = setTimeout(syncAll, delay); }

async function push(id) {
  const s = getSession(id), m = getMeta(id);
  const sent = { ...m.dirty }, revision = s.revision;
  try {
    const res = await fetch("/api/save", {
      method: "POST",
      headers: { "content-type": "application/json", "x-study-key": store.get("qs.studyKey", "") },
      body: JSON.stringify({ session: s, changed: Object.keys(sent) }),
    });
    const out = await res.json().catch(() => ({}));
    m.primary = Boolean(out.primary); m.backup = Boolean(out.backup);
    m.error = res.ok ? null : out.error || `HTTP ${res.status}`;
    if (out.primary) for (const [k, n] of Object.entries(sent)) if (m.dirty[k] === n) delete m.dirty[k];
    if (out.primary && out.backup) m.synced_revision = revision;
  } catch (e) {
    m.error = "no connection";
  }
  store.set(`qs.meta.${id}`, m);
  return isSynced(id);
}

async function syncAll() {
  if (syncing) { syncAgain = true; return; }
  syncing = true;
  let allOk = true;
  for (const id of ids()) {
    if (!getSession(id) || isSynced(id)) continue;
    updateSyncBadge(true);
    if (!(await push(id))) allOk = false;
  }
  syncing = false;
  updateSyncBadge();
  document.dispatchEvent(new Event("qs-sync"));
  if (syncAgain) { syncAgain = false; return syncAll(); }
  if (allOk) backoff = 0;
  else { backoff = Math.min(backoff ? backoff * 2 : 2000, 30000); scheduleSync(backoff); }
}

function updateSyncBadge(busy = false) {
  if (!S) { $sync.textContent = ""; $sync.className = ""; return; }
  const m = getMeta(S.session_id);
  if (isSynced(S.session_id)) { $sync.className = "saved"; $sync.textContent = "Saved"; }
  else if (busy || !m.error) { $sync.className = "pending"; $sync.textContent = "Saving…"; }
  else { $sync.className = "offline"; $sync.textContent = "Stored on this device, upload pending"; }
}
$sync.addEventListener("click", () => scheduleSync(0));
addEventListener("online", () => scheduleSync(0));
addEventListener("beforeunload", (e) => {
  if (S && S.status === "in_progress") { e.preventDefault(); e.returnValue = ""; }
});
setInterval(() => { if (ids().some((id) => getSession(id) && !isSynced(id))) scheduleSync(0); }, 60000);

// ---------- response widgets ----------

function radioGroup(cls, labels, def, render) {
  const current = valueOf(def.key);
  const group = h("div", { class: cls, role: "radiogroup" });
  labels.forEach((label, i) => {
    const v = i + 1;
    const b = h("button", { type: "button", role: "radio", "aria-checked": String(current === v), "aria-label": label,
      onclick: () => {
        const on = b.getAttribute("aria-checked") === "true"; // pressing the chosen option again clears it
        group.querySelectorAll("button").forEach((x) => x.setAttribute("aria-checked", "false"));
        if (!on) b.setAttribute("aria-checked", "true");
        setAnswer(def, on ? null : v, on ? null : label);
      } }, render(label, v));
    group.append(b);
  });
  return group;
}

function widget(def) {
  const it = ITEMS[def.code];
  if (it.type === "scale") {
    const labels = Array.from({ length: it.n }, (_, i) =>
      i === 0 ? it.min : i === it.n - 1 ? it.max : it.mid && it.mid.at === i + 1 ? it.mid.label : String(i + 1));
    const pts = radioGroup("pts", labels, def, (_, v) => String(v));
    pts.style.gridTemplateColumns = `repeat(${it.n}, 1fr)`;
    return h("div", { class: "scale" }, pts,
      h("div", { class: "anchors" }, h("span", {}, `1 = ${it.min}`),
        h("span", {}, it.mid ? `${it.mid.at} = ${it.mid.label}` : ""), h("span", {}, `${it.n} = ${it.max}`)));
  }
  if (it.type === "choice") return radioGroup("opts" + (it.inline ? " inline" : ""), it.options, def, (l) => l);
  if (it.type === "imagechoice")
    return radioGroup("imgopts", it.options.map((o) => o.label), def, (l, v) => [
      h("img", { src: it.options[v - 1].image, alt: "" }), h("span", { class: "tick" }, "✓"), l]);
  if (it.type === "text") {
    let timer;
    const ta = h("textarea", { rows: it.rows || 4, "aria-label": it.text,
      oninput: () => { clearTimeout(timer); timer = setTimeout(() => setAnswer(def, ta.value.trim() ? ta.value : null), 500); },
      onblur: () => { clearTimeout(timer); if ((valueOf(def.key) ?? "") !== ta.value) setAnswer(def, ta.value.trim() ? ta.value : null); } });
    ta.value = valueOf(def.key) ?? "";
    return ta;
  }
  if (it.type === "number") {
    const hint = h("div", { class: "hint" });
    const inp = h("input", { type: "number", inputmode: "decimal", min: it.min, max: it.max, step: it.step, "aria-label": it.text,
      oninput: () => {
        const n = inp.value === "" ? null : Number(inp.value);
        const bad = n !== null && (!Number.isFinite(n) || n < it.min || n > it.max || (it.step === 1 && !Number.isInteger(n)));
        hint.textContent = bad ? `Please enter a ${it.step === 1 ? "whole " : ""}number between ${it.min} and ${it.max}.` : "";
        setAnswer(def, bad ? null : n);
      } });
    inp.value = valueOf(def.key) ?? "";
    return h("div", {}, inp, h("span", { class: "unit" }, it.unit), hint);
  }
  if (it.type === "region") {
    // Stored as "CH-ZH" for a canton or "country:<name>" for a country.
    const cur = valueOf(def.key) || "";
    const sel = h("select", { "aria-label": it.text },
      h("option", { value: "" }, "Please choose…"),
      h("optgroup", { label: "Switzerland (canton)" }, CANTONS.map(([c, n]) => h("option", { value: `CH-${c}` }, n))),
      h("option", { value: "other" }, "Another country…"));
    const country = h("input", { type: "text", placeholder: "Country", "aria-label": "Country", autocomplete: "off" });
    const wrap = h("div", { style: "margin-top:10px" }, country);
    const save = () => {
      wrap.hidden = sel.value !== "other";
      if (sel.value === "other") setAnswer(def, country.value.trim() ? `country:${country.value.trim()}` : null, country.value.trim());
      else setAnswer(def, sel.value || null, sel.selectedOptions[0]?.textContent);
    };
    sel.value = cur.startsWith("country:") ? "other" : cur;
    country.value = cur.startsWith("country:") ? cur.slice(8) : "";
    wrap.hidden = sel.value !== "other";
    sel.addEventListener("change", save);
    country.addEventListener("change", save);
    return h("div", {}, sel, wrap);
  }
  return h("div", {}, "Unsupported item");
}

function itemBlock(def) {
  const it = ITEMS[def.code];
  return h("section", { class: "item", "data-key": def.key },
    h("p", { class: "q" }, h("span", { class: "code" }, def.code + " "), it.text), widget(def));
}

function sceneFigure(sceneId, caption) {
  const sc = sceneById[sceneId];
  const img = h("img", { src: sc.image, alt: "Scene", draggable: "false", onclick: () => {
    const z = h("div", { class: "zoom", onclick: () => z.remove() }, h("img", { src: sc.image, alt: "Scene enlarged" }));
    document.body.append(z);
  } });
  return h("figure", {}, img, caption !== undefined ? h("figcaption", {}, caption) : null);
}

// ---------- pages ----------

function showPage() {
  const page = S.pages[S.page_index];
  const part = PARTS[page.part];
  const defs = pageItems(page);
  pageEnteredAt = performance.now();
  skipArmed = false;
  $progress.style.width = `${Math.round((S.page_index / S.pages.length) * 100)}%`;
  $where.textContent = `Part ${page.part} of 8 · ${part.title}`;
  updateSyncBadge();

  const head = [h("div", { class: "part" }, `Part ${page.part} of 8`), h("h2", {}, part.title)];
  let card, wide = false;
  if (page.type === "intro") {
    card = h("div", { class: "card intro" }, head, h("p", { class: "instruction" }, part.instruction));
  } else {
    const body = [];
    if (page.type === "similarity" || page.type === "change") {
      wide = true;
      const cap = page.type === "change" ? ["Earlier", "Later"] : ["", ""];
      body.push(h("div", { class: "pair" }, sceneFigure(page.left, cap[0]), sceneFigure(page.right, cap[1])));
    } else if (page.scene) {
      wide = true;
      const fig = sceneFigure(page.scene);
      if (page.type === "qualities") fig.className = "sticky-scene";
      body.push(fig);
      const audio = sceneById[page.scene].audio;
      if (audio && page.type === "qualities")
        body.push(h("div", {}, h("div", { class: "note" }, "Sound recorded at this place:"), h("audio", { controls: true, src: audio, preload: "auto" })));
    }
    const ctx = page.type === "similarity" ? { trial: page.trial, left: page.left, right: page.right, kind: page.kind }
      : page.trial ? { trial: page.trial } : undefined;
    const blocks = defs.map((d) => itemBlock({ ...d, ctx }));
    if (page.id === "H") { // the description box only matters after "Yes"
      const show = () => { blocks[1].hidden = valueOf("H1") !== 1; };
      blocks[0].addEventListener("click", () => setTimeout(show)); show();
    }
    card = h("div", { class: "card" + (wide ? " wide" : "") }, head, h("p", { class: "instruction" }, part.instruction), body, blocks);
  }

  const note = h("span", { class: "skipnote", role: "status" });
  const last = S.page_index === S.pages.length - 1;
  const nav = h("div", { class: "nav" + (wide ? " wide" : "") },
    h("button", { class: "btn ghost", type: "button", disabled: S.page_index === 0, onclick: () => go(-1) }, "Back"), note,
    h("button", { class: "btn", type: "button", id: "next", onclick: () => {
      document.activeElement?.blur?.(); // flush pending text input
      const visible = defs.filter((d) => !document.querySelector(`[data-key="${d.key}"]`)?.hidden && !ITEMS[d.code].optionalNote);
      const missing = visible.filter((d) => valueOf(d.key) === null);
      if (missing.length && !skipArmed) {
        skipArmed = true;
        missing.forEach((d) => document.querySelector(`[data-key="${d.key}"]`)?.classList.add("missing"));
        note.textContent = `${missing.length === 1 ? "One question is" : missing.length + " questions are"} not answered. You may skip questions: press ${last ? "Finish" : "Next"} again to continue.`;
        return;
      }
      last ? finish() : go(1);
    } }, last ? "Finish" : "Next"));
  $app.replaceChildren(card, nav, researcherLink());
  scrollTo(0, 0);
}

function leavePage() {
  const id = S.pages[S.page_index].id;
  S.page_ms[id] = (S.page_ms[id] || 0) + Math.round(performance.now() - pageEnteredAt);
}
function go(step) {
  leavePage();
  S.page_index = Math.max(0, Math.min(S.pages.length - 1, S.page_index + step));
  touch();
  showPage();
}

function finish() {
  leavePage();
  S.status = "completed";
  S.completed_at = new Date().toISOString();
  touch(Object.keys(S.answers)); // send every answer once more with the final snapshot
  scheduleSync(0);
  showEnd();
}

function showEnd() {
  $progress.style.width = "100%";
  $where.textContent = "";
  const status = h("p", {});
  const refresh = () => {
    if (!S) return;
    const ok = isSynced(S.session_id);
    status.className = ok ? "status-ok" : "status-warn";
    status.textContent = ok ? "Your responses have been saved."
      : "Your responses are stored on this device and are still being uploaded. Please tell the researcher before closing this page.";
  };
  document.addEventListener("qs-sync", refresh);
  refresh();
  $app.replaceChildren(h("div", { class: "card" },
    h("h1", {}, "Thank you"),
    h("p", {}, "You have completed the questionnaire. Please let the researcher know that you have finished."),
    status), researcherLink());
}

// ---------- researcher screens ----------

function researcherLink() {
  return h("div", { class: "researcher" }, h("button", { type: "button", onclick: showDevice }, "Researcher menu"));
}

function download(name, text) {
  const a = h("a", { href: URL.createObjectURL(new Blob([text], { type: "application/json" })), download: name });
  document.body.append(a); a.click(); a.remove();
}

function showDevice() {
  if (S && S.status === "in_progress" && !confirm("Researcher menu: leave the questionnaire? The session can be resumed from the start screen.")) return;
  if (S && S.status === "in_progress") { leavePage(); touch(); }
  S = null; store.set("qs.current", null);
  showStart();
}

function deviceTable() {
  const rows = ids().map(getSession).filter(Boolean).reverse();
  const body = h("tbody", {});
  const fill = () => body.replaceChildren(...rows.map((s) => {
    const m = getMeta(s.session_id), ok = isSynced(s.session_id);
    return h("tr", {}, h("td", {}, s.participant_code), h("td", {}, (s.started_at || "").slice(0, 16).replace("T", " ")),
      h("td", {}, s.status === "completed" ? "completed" : `in progress (page ${s.page_index + 1}/${s.pages.length})`),
      h("td", {}, String(Object.values(s.answers).filter((a) => a.value !== null).length)),
      h("td", { class: ok ? "status-ok" : "status-warn" }, ok ? "uploaded (both databases)"
        : `pending: ${m.error || "waiting"}${m.primary !== m.backup ? ` (only ${m.primary ? "primary" : "backup"} database has it)` : ""}`),
      h("td", {}, s.status === "in_progress" ? h("button", { class: "btn ghost small", type: "button", onclick: () => resume(s.session_id) }, "Resume") : ""));
  }));
  fill();
  document.addEventListener("qs-sync", fill);
  if (!rows.length) return h("p", { class: "note" }, "No sessions are stored on this device yet.");
  return h("div", {},
    h("table", {}, h("thead", {}, h("tr", {}, ["Participant", "Started", "Status", "Answers", "Upload", ""].map((t) => h("th", {}, t)))), body),
    h("p", {},
      h("button", { class: "btn ghost small", type: "button", onclick: () => scheduleSync(0) }, "Upload now"), " ",
      h("button", { class: "btn ghost small", type: "button", onclick: () =>
        download(`qualiscapes_device_${deviceId()}_${new Date().toISOString().slice(0, 19).replace(/:/g, "")}.json`,
          JSON.stringify({ device_id: deviceId(), exported_at: new Date().toISOString(), sessions: rows }, null, 1)) },
        "Download this device's copy (JSON)")));
}

function resume(id) {
  S = getSession(id);
  store.set("qs.current", id);
  showPage();
  scheduleSync(0);
}

function showStart() {
  $progress.style.width = "0"; $where.textContent = ""; updateSyncBadge();
  const msg = h("div", { class: "hint" });
  const code = h("input", { type: "text", autocomplete: "off", autocapitalize: "characters", spellcheck: "false", maxlength: 32, placeholder: "e.g. P001" });
  const key = h("input", { type: "password", autocomplete: "off" });
  key.value = store.get("qs.studyKey", "");
  const begin = async () => {
    const c = code.value.trim();
    if (!/^[A-Za-z0-9_-]{1,32}$/.test(c)) { msg.textContent = "Enter the participant code (letters, digits, - or _)."; return; }
    const open = ids().map(getSession).find((s) => s && s.participant_code === c);
    if (open && !confirm(`A session for ${c} already exists on this device (${open.status.replace("_", " ")}). Start a second, new session for this code?`)) return;
    store.set("qs.studyKey", key.value);
    msg.textContent = "Checking connection…";
    try {
      const res = await fetch("/api/check", { method: "POST", headers: { "x-study-key": key.value } });
      if (res.status === 401) { msg.textContent = "The access code is not correct."; return; }
      if (!res.ok) throw new Error(String(res.status));
    } catch {
      if (!confirm("The server cannot be reached. Start anyway? Responses will be stored on this device and uploaded when the connection returns.")) { msg.textContent = ""; return; }
    }
    startSession(c);
  };
  $app.replaceChildren(
    h("div", { class: "card" },
      h("div", { class: "part" }, "QUALISCAPES · for the researcher"), h("h1", {}, "Post-equipment questionnaire"),
      h("label", { class: "field" }, "Participant code", code),
      h("label", { class: "field" }, "Access code", key),
      storageBroken || !store.set("qs.test", 1) ? h("p", { class: "status-warn" }, "This browser cannot store data on the device (private window?). Local copies will not be kept.") : null,
      msg, h("p", {}, h("button", { class: "btn", type: "button", onclick: begin }, "Start questionnaire"))),
    h("div", { class: "card" }, h("h2", {}, "Sessions on this device"), deviceTable(),
      h("p", { class: "note" }, `Device ${deviceId()} · version ${APP_VERSION} · `, h("a", { href: "admin.html" }, "Database and downloads"))));
}

// ---------- start-up ----------

async function init() {
  try {
    stimuli = await (await fetch("stimuli/stimuli.json", { cache: "no-cache" })).json();
  } catch {
    $app.replaceChildren(h("p", { class: "loading" }, "Could not load the questionnaire. Check the connection and reload."));
    return;
  }
  sceneById = Object.fromEntries(stimuli.scenes.map((s) => [s.id, s]));
  stimuli.scenes.forEach((s) => { new Image().src = s.image; }); // preload so pages work if the network drops
  Object.values(ITEMS).forEach((it) => it.options?.forEach?.((o) => { if (o.image) new Image().src = o.image; }));
  const current = store.get("qs.current");
  S = current ? getSession(current) : null;
  if (S && S.status === "in_progress") showPage();
  else if (S) showEnd();
  else showStart();
  scheduleSync(0);
}
init();
