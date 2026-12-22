# Biel photo inspector — 14 October 2026

The user requested a tool for discerning what the completed model learned from photographs they will supply. The delivered local interface is **http://127.0.0.1:8874/**. It runs as `biel-inspector.service`; [the operating instructions](../scripts/biel_inspector/README.md) include startup after a reboot. This is a separate local application, not a public Atlas deployment.

Upload 1–12 photographs, select a patch, and compare its protected-content or contextual-arrangement code across images. The original aligned visual features and seeded untrained model provide controls. Additional views show content/scene feature retention, estimated log-depth reconstruction, recovery with 30% of admitted content inputs withheld, and the four scene-pooling maps. The full photograph preview and exact model crop are accessible. Measurements can be downloaded as JSON.

## Measurement contract

- Frozen selected full-fit epoch 53, SHA256 `fcb413cecbf4c929a00a567ba0d6865435e10dd2b36573109c631bdf4004c622`; same architecture and initialization seed for the untrained control. No fitting occurs.
- EXIF orientation is applied before the original bicubic shortest-edge resize and 518×518 centre crop. Original ViT-L/DINO.txt, national mask dictionary, Biel native dictionary and MoGe weights are reused. The original exterior eligibility and native33 cell-support rules remain in force. Mask-excluded photos are reported explicitly.
- The sealed image-engine code is copied privately; only its device-admission/default is adapted to the RTX 5090. The original measurement functions, attention-hook checks and tensor adapter are retained. The original host-side tensor-index validation runs before student inference. All frozen source and asset hashes are checked.
- A batch processes one photograph at a time through the shared memory gate, with one owned GPU worker and no occupation of the RTX 4090. Outputs are local and recoverable; completed reports reopen without inference.
- Unknown field of view stays unknown; the optional supplied field applies to the complete batch. Estimated depth is not surveyed ground truth. Crop/geometry qualification remains visible.
- Content and arrangement are separate. Cosine is a vector comparison, not a calibrated probability, semantic label or human similarity score. Pooling weights are not causal importance or object segmentation.
- Hidden-content diagnostics withhold student atom/aligned-feature inputs, leaving positions and geometry available. Those teacher features were computed from the full photograph; this is not a pixel-inpainting test.

## Verification and scope

Four CPU/API tests pass: original crop equivalence plus EXIF orientation, malformed upload/field-of-view/path handling, loopback origin protection, and support-masked cosine/control behavior. The full upload pipeline completed on two previously exposed training photographs, explicitly named `training-example-*`. Their source identities and earlier failed engineering attempt are preserved. No user-supplied unseen photographs have been analyzed yet.

A separate CPU check reproduces trained/untrained patch and scene vectors, all three feature-retention maps, support/hidden-cell masks, pooling normalization and the similarity endpoint. The largest CPU/GPU cosine discrepancy is **4.7684×10⁻⁷**, below the stated 2×10⁻⁴ threshold. All 130 sealed fit-source identities and the export hash remain valid. Browser verification covers multiple-file selection, completed results, patch selection, representation/model switches, reconstruction/depth, hidden content, pooling and history. The initial interface is intended for the local desktop; no remote publishing or mobile-device qualification is claimed.

These are engineering checks, not a generalization result. The existing 55,321-row outer test remains sealed. No retraining, corpus-wide extraction, unrelated-job change or paid operation was performed.

Code: `scripts/biel_inspector/` and `webapp_v2/biel-inspector/`. Data and evidence: `v2_data/biel_inspector/`; `engineering/smoke_request.json`, `engineering/cpu_tests.xml`, `engineering/verification.json`, `engineering/release.json`, and successful run `runs/55ec9c55dc524e57/`. The earlier failed run `e54be7bcb5c5431e` preserves a wrapper call-name error corrected before the successful generation; original teacher/model sources were not modified.
