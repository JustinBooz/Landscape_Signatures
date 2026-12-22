-- Primary database: one row per questionnaire session, one row per answered item,
-- and an append-only log of every save request.
CREATE TABLE IF NOT EXISTS sessions (
  session_id       TEXT PRIMARY KEY,
  participant_code TEXT NOT NULL,
  device_id        TEXT,
  revision         INTEGER NOT NULL,
  status           TEXT NOT NULL,            -- in_progress | completed
  started_at       TEXT,
  completed_at     TEXT,
  first_received   TEXT NOT NULL,
  last_received    TEXT NOT NULL,
  app_version      TEXT,
  state_json       TEXT NOT NULL             -- complete session snapshot (answers, orders, timing)
);
CREATE INDEX IF NOT EXISTS idx_sessions_participant ON sessions(participant_code);

CREATE TABLE IF NOT EXISTS answers (
  session_id       TEXT NOT NULL,
  item_key         TEXT NOT NULL,            -- e.g. C10.S03, A1.S02_S07, G1
  participant_code TEXT NOT NULL,
  code             TEXT NOT NULL,            -- questionnaire item code, e.g. C10
  target           TEXT,                     -- scene, pair or location the item refers to
  value            TEXT,                     -- NULL when the answer was cleared
  label            TEXT,
  answered_at      TEXT,
  rt_ms            INTEGER,
  context_json     TEXT,                     -- presentation details (trial index, left/right)
  PRIMARY KEY (session_id, item_key)
);
CREATE INDEX IF NOT EXISTS idx_answers_code ON answers(code);

CREATE TABLE IF NOT EXISTS save_log (
  id            INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id    TEXT NOT NULL,
  revision      INTEGER NOT NULL,
  received_at   TEXT NOT NULL,
  changed_json  TEXT NOT NULL
);
