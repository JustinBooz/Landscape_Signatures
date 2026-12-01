-- Backup database: latest complete snapshot of every session, written independently
-- of the primary database on every save.
CREATE TABLE IF NOT EXISTS snapshots (
  session_id       TEXT PRIMARY KEY,
  participant_code TEXT NOT NULL,
  revision         INTEGER NOT NULL,
  status           TEXT NOT NULL,
  received_at      TEXT NOT NULL,
  state_json       TEXT NOT NULL
);
