# Landscape Index public hosting and student access

The [Landscape Index](https://landscape-signatures.com/#/landscape-index) is
already public. Its Cloudflare Pages worker sends same-origin analysis
requests through the dedicated `index-api.landscape-signatures.com` Tunnel to
the local gateway on port 8772. The gateway verifies the signed school-email
session and origin key, then forwards only approved national routes to the
loopback service on port 8773 and Biel routes to loopback port 8786. Static
Atlas pages remain public; no GPU service has a public listener.

## Current inference hosting (23 October 2026)

The national public service runs the frozen ViT-L profile on this machine's
CPU and admits the bound DINOv3-7B descriptor worker on the RTX 5090 under
the shared UUID lock. The Biel API starts its frozen teacher on the RTX 4090
only for queued jobs; it keeps the same private upload and search keys. Both
services retain their existing queues, timeouts, host-memory and disk floors.
The old Modal app is stopped, its staged-model volume was deleted after local-copy verification, and `biel-visual-graph-modal.service` is disabled.
The paid Modal daily upload/call ledgers and the old hourly upload allowances
are no longer consulted. The Biel API's separate six-per-minute upload throttle
is also removed. File-size, concurrency, queue and storage safeguards remain. The
workstation, data mounts and Tunnel must remain online for photo analysis.

Installed user units: `gp-landscape-index-public.service`,
`biel-visual-graph-local.service`, `landscape-index-gateway.service`, and
`landscape-index-tunnel.service`. The local GPU services bind no network
interface; only the existing gateway receives Tunnel traffic. A complete
national upload/model response and Biel upload/graph/comparison response were
checked after the cutover with the user-provided Paris test photograph. This
checks operation, not whether a Paris photograph should match Biel. The receipt is in
`v2_data/local_inference_cutover_20261023/cutover_receipt.json`.

On 23 November 2026, a reboot left the gateway inactive and DISK_2/DISK_4
unmounted. The gateway unit no longer requires the inference unit to activate,
so a temporary inference startup failure cannot prevent the gateway from
starting. The inference unit runs `ensure_model_mount.sh` before loading the
frozen assets. Linux also assigned the unchanged 7B weight file a different
device number; the current verifier rehashes the full file when only that
number changes, then checks the original immutable verification receipt. A
versioned service-rebind manifest on EXTERNAL_2 binds the verifier's code hash
while retaining the exact model and checkpoint hashes. The original generation
and receipt remain untouched. After recovery, a local photograph upload,
profile, relationships and national prediction all completed; the live
signed-in browser path was not available for this check.

The sections below document the 22 October Modal rollout and its historical
verification. They are not the current deployment instructions.

## Historical Biel local analysis (22 October 2026)

The **local analysis of Biel/Bienne** button uses the selected photograph and
adds the local results below the national six-panel dashboard. Its
`/api/biel/v1/*` routes pass the same Pages worker and school-email JWT checks.
The gateway routes only this explicit path family to loopback port8786;
the national API remains on8773. Upload results and searches additionally
require the opaque `X-Upload-Key` header. Keys are not put in URLs or logs.

`biel-visual-graph-modal.service` is enabled on the project machine. It loads
the complete220,105-row reference index and finished C export for CPU analysis.
Its gated startup requires16 GiB available host memory. Biel GPU work uses
`encode_biel` in the existing `landscape-index-upload-encoders` Modal app:
one container at most, L4 preferred with an A10 fallback, zero minimum
containers and a15-second idle window. The fallback addresses observed L4
capacity shortages; availability is not guaranteed. It retains the same
app, concurrency bound and persistent quotas.
The exact frozen Biel runtime runs in a separate process in that container;
the original national encoders retain their dependencies and source identities.
Deploy this **integrated** entry point for future shared-worker releases:

```sh
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/modal deploy \
  scripts/biel_visual_graph/modal_worker/integrated_app.py
```

Do not redeploy the national-only entry point while Biel is live: that would
remove `encode_biel`. Biel sends canonical image pixels to Modal; CPU graph
matching, original uploads and access identities stay on the project machine.
The initial hosted test completed in158 seconds including cold startup; the
teacher pass itself took12 seconds. After the capacity fix, a complete API
upload, measured attention, three matches and both maps passed in101 seconds
on an A10G. First requests can take several minutes. The site shows elapsed
waiting time and runs Biel only on the explicit button click.

Biel accepts JPEG/PNG/WebP up to20 MiB, limits JSON requests to16 KiB, and keeps
private results for24 hours. It shares national gateway upload admission
(six/account/hour, twelve globally/hour), the persistent100-images/day and
300-paid-calls/day ledger, and three attempts per stage/canonical image.
A job waiting over ten minutes is refused; remote waiting is bounded at
six minutes and timed-out or cancelled calls are cancelled. Changing the
selected image cancels the preceding job. These are admission bounds, not
a billing-account spending cap. The service still depends on this machine,
its data drive and the dedicated Cloudflare tunnel remaining available.

Release evidence is in
`v2_data/biel_visual_graph_tool_20261022/website_integration_20261022/`:
`production_smoke.json`, `national_modal_smoke.json`,
`biel_modal_smoke.json`, `public_access_checks.json` and `release_receipt.json`.
Deployment220af974 added this UI; deploymentc88b4324 adds honest waiting
feedback for GPU allocation and cold startup. Capacity-fault evidence and
verification are under `fault_capacity_20261022/`. The complete g2 identity
and inherited g1 qualifications are in `backend_g2_handoff.json`. Local browser
checks passed. The user's signed-in request reached the service; their final
result rendering remains unconfirmed because the controllable browser tab
does not share their session. The registered scientific limits remain: shortlist
recall, model prototype sensitivity, missing camera metadata, monocular
geometry estimates and inherited DINO.txt associations without semantic
validation. Observed matches and model prototype mass are distinct displays.

For scoped rollback, restore the predeployment website files from that
workflow, repackage the existing Pages worker and redeploy the reviewed stage;
then stop only `biel-visual-graph-modal.service`. Preserve the national service,
access configuration, data and original v1 archive. Returning Modal to the
national-only entry point is appropriate only after the Biel UI and routes
have been withdrawn. Never change authentication or reset the shared ledger
to work around a failure.

## Access state (22 October 2026, about 12:44 CEST)

Session recovery repair: the Index's “Sign in / renew access” links now open
public `/access.html`. That page checks the protected `/api/session?check=1`
route. An expired session goes directly to Cloudflare's school-email form;
an active session gets a visible confirmation and a return link instead of a
silent redirect back to the same broken screen. The protected session route
returns to `/access.html?verified=1` after sign-in and refuses to loop on a
failed return. National and Biel AJAX requests send `X-Requested-With` so
Cloudflare Access reports an expired session as 401. This changes no Access
policy or origin authorization. Signed-out live browser and route tests passed;
the post-code return was checked by local authenticated-route tests, not a new
one-time email code. See
`v2_data/biel_visual_graph_tool_20261022/website_integration_20261022/access_reentry_repair_20261022/`.

Cloudflare Access is live for `usi.ch` and `ethz.ch` email addresses. Its
one-time PIN identity provider, two-domain Allow policy and self-hosted
application cover the four analysis path families below, with an eight-hour
session. Production Pages deployment `eb714eed` forwards the signed Access
assertion to the restarted gateway. The gateway requires both that JWT and
the origin key for every analysis route, including reads. It validates the
signature against the team's live keys, exact issuer and application
audience, time limits and allowed email domain. The worker checks the
canonical hostname and redirects `GET /api/session` to the Index tab after
sign-in. Email PIN proves control of an eligible mailbox; it does not verify
student enrollment.

Anonymous static pages returned 200 and the protected apex API redirected to
sign-in (302). An old immutable `pages.dev` alias, direct Tunnel request and
origin-key-only gateway request each returned 403. The user subsequently
confirmed an eligible school-email sign-in and real photo upload complete.
Report download and an attempted non-school sign-in have not been separately
checked after this gate.

The protected paths are `/api/*`, `/uploads/*`, `/photos/*` and
`/seed-photos/*` on `landscape-signatures.com`. The public site shell and
non-analysis Atlas routes stay open. Upload admission retains two upload
receives and eight forwards at once, a 24 MiB file limit, a four-job analysis
queue, a 50 GiB public cache cap and at least 100 GiB free on EXTERNAL_2.
The old Modal daily caps are inactive. The origin key and
Access JWT must never be put in a repository file, URL or log.

## Access recovery and configuration

The setup script creates only missing resources and independently reads back
the existing application. If Access must be reconstructed or changed,
Cloudflare's Wrangler OAuth here can read resources but cannot create them.
Use a short-lived Cloudflare Custom API Token scoped to this account with
**Access: Apps and Policies — Write** and **Access: Organizations, Identity
Providers, and Groups — Write**. Save it through the hidden-input helper in
an interactive terminal, never in a command argument or chat:

```sh
bash webapp_v2/landscape_index_hosting/save_access_api_token.sh
```

The helper writes `~/.config/landscape-index/access_api_token` with mode 0600.
From the repository root, inspect the dry run before applying a replacement
or idempotent read-back of the exact OTP provider, two-domain Allow policy
and four-path self-hosted application. The receipt is not a token but must
be saved in the ignored workflow tree with private permissions. Include
`--owner-email address@example.org` in **both** commands only if an exact
owner exception is part of the reviewed policy.

```sh
ACCESS_RECEIPT="$(mktemp v2_data/geographic_predictor_improvement_20261021/tool_preview/STUDENT_ACCESS_APP_RECOVERY_XXXXXXXX.json)"
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
$PY webapp_v2/landscape_index_hosting/setup_student_access.py \
  --account-id 1db54b6f87cfd0c1af5f1cbbf87f46bb \
  --token-file /home/jubooz/.config/landscape-index/access_api_token
( umask 077; $PY webapp_v2/landscape_index_hosting/setup_student_access.py \
  --account-id 1db54b6f87cfd0c1af5f1cbbf87f46bb \
  --token-file /home/jubooz/.config/landscape-index/access_api_token \
  --apply > "$ACCESS_RECEIPT" )
```

For recovery, compare the application's four paths, OTP-only login, allowed
domains, eight-hour session, team domain and audience against the receipt
and Cloudflare. If the gateway configuration needs repair, install the exact
team domain and audience in the existing private environment file. This
preserves its origin key and does not restart the service:

```sh
$PY webapp_v2/landscape_index_hosting/configure_gateway_access.py \
  --receipt "$ACCESS_RECEIPT"
```

The gateway fails startup if `LANDSCAPE_ACCESS_TEAM_DOMAIN` or
`LANDSCAPE_ACCESS_AUD` is absent. For any future website release, put the
reviewed website files and `_worker.js` in the copied Pages stage.
`webapp_v2/deploy.sh` rebuilds that stage and removes `_worker.js`, so use the
explicit packaging and Wrangler path after reviewing staged hashes:

```sh
$PY webapp_v2/landscape_index_hosting/package_worker.py \
  --stage v2_data/cloudflare_main_v2_20261008
npx --yes wrangler@3 pages deploy v2_data/cloudflare_main_v2_20261008 \
  --project-name swiss-landscape-signatures --branch main --commit-dirty=true
```

After any release, repeat the anonymous static and protected-path checks,
including an older immutable `pages.dev` URL. Confirm a signed-in photo upload
and report download if those flows changed; inspect both domain policy
entries, queue and resource bounds, and a denied non-school identity. Pages
preview protection is a separate Cloudflare setting; the backend JWT check
protects the API even when an older preview worker forwards only the origin
key. Revoke a short-lived API token after it is no longer needed.

## Local checks

The gateway and Biel API no longer impose a per-account or site-wide upload
count over time. A national upload can still be paired with a Biel upload:
when the same verified account supplies its national upload ID within an hour,
the gateway checks that the original image bytes match. Biel job retries in
the open page reuse the accepted job. Temporary 429 responses mean concurrent
receives or forwards are busy, not that a photograph allowance was spent.
File-size, queue, storage and GPU admission still prevent unsafe work.

These checks use fake keys and do not contact Cloudflare or the public
service:

```sh
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m pytest -q \
  webapp_v2/landscape_index_hosting/test_hosting.py \
  webapp_v2/landscape_index_hosting/test_configure_gateway_access.py
node webapp_v2/landscape_index_hosting/test_worker.mjs
node webapp_v2/landscape_index_hosting/test_biel_retry.mjs
```

`smoke_gateway.py --upstream-port 8771` checks the missing-key, missing-JWT,
invalid-JWT, permitted-request and private-route cases against the loopback
development candidate using an explicit fake local verifier. It is not a
production Access test. `public_cache.py prune` is a dry run unless `--apply`
is supplied; only stop the public analysis service and prune terminal upload
directories older than 72 hours before restarting it. Corpus images, model
assets and the separate development candidate are outside that cache.
