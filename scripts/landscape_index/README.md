# Local Landscape Index

One connected consumer of the frozen national photograph representation and the completed full-population pattern discovery. It runs at **http://127.0.0.1:8770/**. The existing national reports remain separate and unchanged.

## Working workflows

- Predict alternative geographic areas from an individual photograph's existing national profile using the frozen national conditional-density head. The map retains all sampled Swiss-conditional probability, with five 25 km inquiry tiles for navigation and a 1 km probability display. Tiles and settlement orientation labels are not predicted towns or discovered landscape regions. Historical capture-level uncertainty is overconfident; single-photo upload accuracy remains unvalidated.
- Select a predicted area, or zoom and use the visible map, to restrict content/configuration/joint reference comparisons and photographic evidence. Keep the national comparison available. A selection never alters the photograph's profile or increases its original predicted probability. Regional queries reuse cached visual distances rather than rescanning the reference bank.
- Upload a JPEG, PNG or WebP photograph, compute its frozen national profile locally on CPU, inspect the actual model crop and retained cells, and explore its measured directions and provisional pattern memberships. Each upload is encoded once and cached with input, asset and implementation identities. Unsupported images receive no fabricated profile. The CPU upload route has an explicitly measured numerical difference from archived GPU extraction; see RESULTS before interpreting threshold crossings as stable.
- Explore the map from Switzerland down to recorded photograph coordinates. Display cells refine with zoom; sparse viewports show exact coincident locations. Select a pattern to map its observed membership rate, inspect source composition and support, and page through every qualifying photograph. Counts use exact half-open viewport boundaries, including clipped edge cells. Point precision is not a claim of metre-level geolocation accuracy or continuous land coverage.
- For an existing or uploaded photograph, retrieve separate content, configuration and joint-profile neighbours from the verified 262,144-capture reference bank. The query is an individual photograph; each bank entry averages its supported views. All three distances and source/support data are returned; map markers locate the reference captures. This is not full-corpus nearest-image search.
- Search every controlled pattern by measured constituent terms, direction number or record ID. Inspect the definition, numerical controls, observed geography and automatically selected joint/A-only/B-only photographic evidence. Every membership remains pageable.
- Open an exact supported global image ID, inspect its original 2,112-direction score vector and all matching pattern definitions, and follow those memberships to other photographs. This is not national nearest-neighbour search.
- Select unions of observed 10 km LV95 blocks, inspect source composition and all pattern frequencies, and compare disjoint places. Selected differences have capture-balanced and common-source/support-stratum sensitivity readings. Exact pattern membership overlap is a separate relationship from shared constituents and geographic similarity.
- Export pattern and photograph evidence records as JSON. Local photograph recovery preserves exact identity and reports pixel-identical versus equivalent recovery; unavailable views are not substituted.
- For a selected photograph and direction, request signed additive contributions from its retained 8×8 model-crop cells. At most four views of one capture are decoded on CPU. The original frozen model and scores are checked; cell sum plus offset must reproduce the exact projection within numerical tolerance. This separate grid is not a photographic overlay or an occlusion experiment.

The initial six examples per role are a reproducible navigation page, not six selected patterns or a prevalence sample. The full inventory and membership pages stay accessible. Words are measured axis-pole associations, not invented pattern names. Recurrence in the observed photographs is not Swiss land-area prevalence or independent semantic confirmation.

## Run

Use the project conda environment. The source data are read-only; generated caches and logs use a separate directory on EXTERNAL_2.

```bash
mkdir -p ~/.config/systemd/user
cp scripts/landscape_index/landscape-index-20261019.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now landscape-index-20261019.service
```

The persistent unit is installed and enabled. For an ordinary restart, use `systemctl --user restart landscape-index-20261019.service`; do not launch a second instance. To stop only this consumer, run `systemctl --user stop landscape-index-20261019.service`; to stop automatic startup as well, use `systemctl --user disable --now landscape-index-20261019.service`. The earlier transient launcher did not survive reboot and has been replaced. The unit waits for EXTERNAL_1/EXTERNAL_2 mount readiness, retries failures after 30 seconds, and preserves the 24 GiB RAM gate, 20 GiB hard memory limit and two-CPU quota. Admission normally takes at least 90 seconds, followed by data validation. The server binds only to loopback and rejects foreign Host headers. It uses no GPU, cloud service, new representation fitting or all-pairs matrix.

Sources: `/media/jubooz/EXTERNAL_2/national_image_structure_20261014` and the frozen national release on EXTERNAL_1 for exact photographs and optional cell explanations. Cache and receipts: `/media/jubooz/EXTERNAL_2/landscape_index_20261019`. The startup verifies receipt hashes and primary packed membership masks; subsequent queries inspect compact masks or existing block statistics. Original score tiles are verified once on access. A bounded membership LRU and four score-tile mappings prevent an expanding resident score corpus.

## API

`/api/summary`, `/api/patterns`, `/api/pattern/I0010`, `/api/examples/I0010?role=joint`, `/api/image/5674608`, `/api/photo/5674608`, `/api/attribution/5674608?axis=0`, `/api/place?blocks=0,1`, `/api/compare?left=0&right=1`, `/api/contrast/I0010?left=0&right=1`, `/api/overlap?left=I0010&right=I0013`, `/api/export/pattern/I0010` and `/api/export/image/5674608`.

The API's direction indices are zero-based; the interface displays direction numbers starting at one. Global image IDs are not positional metadata row numbers. Support bits stay uint64 and are serialized as hex, never through a floating-point row conversion.

The map-first interface is `/` (also `/explore.html`); the full evidence interface remains `/index.html`. Additional endpoints:

- `/api/map?bbox=2600000,1200000,2600500,1200500&pattern=I0010&pixels=1000`: exact viewport counts and adaptive display geography. Omit `pattern` for all observations.
- `/api/map/photos?bbox=2600000,1200000,2600500,1200500&offset=0&limit=12`: exact identities, with an optional pattern restriction.
- `/api/relationships/5674608`: reference-bank neighbours in each coordinate block.
- `/api/geolocation/image/5674608` and `/api/geolocation/upload/<id>`: fixed geographic prediction, probability raster, inquiry areas, sampling diagnostics and calibration provenance. No GPS or source labels are passed to the predictor. The frozen geographic assets on DISK_4 must be mounted.
- `/api/relationships/image/5674608?bbox=...` and `/api/relationships/upload/<id>?bbox=...`: exact visual rankings within the chosen half-open LV95 bounding box, with eligible reference counts and source composition. Omit `bbox` for the national comparison.
- `POST /api/uploads`: raw image bytes with Content-Length; JPEG/PNG/WebP, one frame, at most 24 MiB/40 megapixels, bounded centre-crop resize. One CPU worker and four waiting jobs; no GPU. `GET /api/uploads/<id>` returns persisted status/result. The preview is the scored crop at `/uploads/<id>/preview.jpg`.

## Verification

```bash
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m unittest discover -s scripts/landscape_index/tests -p 'test_*.py' -q
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/landscape_index/tests/verify_live.py
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/landscape_index/tests/verify_geography_live.py
```

Extension receipts are `CONTRACT_EXTENSION_VERIFICATION.json`, `LIVE_EXTENSION_FINAL_VERIFICATION.json`, `UPLOAD_INTEGRATION_VERIFICATION.json` and `EXTENSION_DELIVERY.json` in the cache directory.

The geographic extension passed 44 unit tests and the independent live check in `GEOGRAPHY_VERIFICATION_20261020.json`. That check verifies probability conservation, unchanged uploaded scores, exact regional reference eligibility, independent reconstruction of all three neighbour distances, and national map count conservation at 2 km display resolution. `GEOGRAPHY_DELIVERY_20261020.json` records the delivered source identities and browser checks. These receipts assess consumer correctness, not geographic accuracy.

The live check independently reads selected original arrays, reproduces memberships, source/support sensitivity, exact overlap and all place-count denominators, and checks identity and access boundaries. It is not a model evaluation or a semantic validation study. The design and acceptance contract is in `v2/landscape_index_design_20261019.md`.

A complete nearest-image index, arbitrary polygon-based estimates, improved or calibrated single-photo localization and landscape-semantic validation remain outside this consumer. The geographic integration reuses an existing continuous model; it is not a new accuracy result. Uploads are separate queries and do not alter the frozen corpus. All reported occurrence-map frequencies use supported photographs and keep their observation coverage visible. At a 1,000-pixel national viewport, occurrence cells now measure approximately 2 km rather than 10 km, with a bounded 256 cells across the longest dimension. Membership colours use a fixed square-root transform with explicit percentage ticks; counts use logarithmic colours. Neither display choice changes counts or predictive accuracy.
