# QUALISCAPES post-equipment questionnaire

Web questionnaire for the post-equipment tasks (Parts 1–8, items A1–H2), hosted as a
Cloudflare Worker. Wording comes from *Post-Equipment Questionnaire: Integrated Item Set*
and lives in `public/questionnaire.js`.

## Where each answer is stored

Every answer is saved the moment it is given, in four places:

| # | Copy | Where | Updated |
|---|------|-------|---------|
| 1 | Device copy | Browser storage of the tablet/computer | Instantly, before any upload |
| 2 | Primary database | Cloudflare D1 `qualiscapes-responses` (tables `sessions`, `answers`, `save_log`) | Within about a second |
| 3 | Backup database | Cloudflare D1 `qualiscapes-responses-backup` (table `snapshots`), written independently | Same request |
| 4 | Local mirror | `local_data/` on a study computer, written by `npm run sync` | Every 20 s |

The browser re-sends until **both** databases confirm, so a network drop during a session
loses nothing: the questionnaire keeps working and uploads when the connection returns.
The indicator at the top right shows the state; the closing page tells the participant to
call the researcher if the upload is still pending.

## One-time deployment

Needs Node 20+ and a Cloudflare account.

```bash
npm install
```

```bash
npx wrangler login
```

```bash
npx wrangler d1 create qualiscapes-responses --location weur
```

```bash
npx wrangler d1 create qualiscapes-responses-backup --location weur
```

Copy the two `database_id` values printed by those commands into `wrangler.toml`
(use `--jurisdiction eu` instead of `--location weur` if the data must stay in the EU), then:

```bash
npm run db:remote
```

```bash
npm run deploy
```

Set the two secrets (choose long random values):

```bash
npx wrangler secret put STUDY_KEY
```

```bash
npx wrangler secret put ADMIN_TOKEN
```

- `STUDY_KEY` is the access code the researcher types once per device on the start screen.
  Without it the server rejects submissions.
- `ADMIN_TOKEN` opens `/admin.html`, the export API and the local mirror. Until it is set,
  exports are disabled.

## Running a session

1. Open the site, enter the participant's study code (e.g. `P001`) and the access code, press *Start*.
2. Hand the device to the participant. All items can be skipped; an unanswered item triggers
   one reminder and a second press of *Next* continues.
3. On the closing page, wait for "Your responses have been saved."
4. *Researcher menu* (bottom of every page) returns to the start screen, which lists every
   session held on the device with its upload state, a *Resume* button for interrupted
   sessions, and a download of the device copy.

Do not use a private/incognito window: it disables the device copy.

## Continuously updated local copy

Create `.env` next to `package.json` (it is git-ignored):

```
QS_URL=https://qualiscapes-questionnaire.<your-subdomain>.workers.dev
QS_ADMIN_TOKEN=<the ADMIN_TOKEN value>
```

```bash
npm run sync
```

Leave it running during data collection. It writes to `local_data/`:

- `sessions/<participant>__<session>.json` — complete record per session (answers, page order, timing)
- `responses_wide.csv` — one row per session, one column per item (e.g. `C10.S03`)
- `responses_long.csv` — one row per answer, with timestamp, response time and left/right placement
- `export_latest.json` and `archive/export_<date>.json` — raw content of both databases
- `sync_log.txt`

Local files are never deleted, and a session file is only replaced by a newer revision.
Options: `--once`, `--interval <seconds>`, `--out <folder>`.

The same tables can be downloaded by hand from `/admin.html`, which also shows whether the
two databases agree. The databases can be queried directly as well, for example:

```bash
npx wrangler d1 execute DB --remote --command "SELECT participant_code, status, revision FROM sessions"
```

## Stimuli

`public/stimuli/` holds the ten study panoramas as `S01.jpg` to `S10.jpg`, all 3840×1920 with
metadata removed. They are produced from the field stills by

```bash
python tools/prepare_stimuli.py /path/to/Still_Images
```

(needs Pillow), which also writes `stimuli_sources.json`: which place and source file became
which scene, with checksums. That file is deliberately outside `public/`, so place names are
never served. `public/stimuli/stimuli.json` holds ids, location grouping, `before`/`after`
and an optional `audio` file per scene, which adds a player in Part 3. Replace the five drawings in
`public/settlement/` if photographs are preferred for item F3. Then run `npm run deploy` again.

## Design decisions to confirm

- **Part 1 pairs**: each participant sees every image once in a random pair (never paired
  with the other view of its own location) plus the two before/after pairs, unlabelled:
  7 comparisons, random order and random left/right. `similarityRandomRounds` in
  `stimuli.json` adds further rounds of random pairs.
- **Part 5** shows one view per location; for the two before/after locations it is the
  later view (`familiarityView`).
- **Order** of scenes is randomised independently in Parts 1, 2, 3, 4 and 5 from a per-session
  seed. The seed and the exact page sequence are stored with the responses.
- **F6** is a canton list plus "Another country…" with a text field (stored as `CH-ZH` or `country:<name>`).
- **H1** shows the description box only after "Yes".
- Scale answers are stored as numbers (1 = first option); the `label` column holds the wording.

## Development

```bash
npm run db:local
```

```bash
npm run dev -- --port 8799
```

Local secrets go in `.dev.vars` (`STUDY_KEY=test-study`, `ADMIN_TOKEN=test-admin`).
`npm test` drives a browser through a full questionnaire, including a network outage,
and checks that both databases hold identical data (needs Playwright).
