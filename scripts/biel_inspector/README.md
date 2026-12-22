# Biel model inspector

A local photo-upload tool for the frozen Biel v3 model. Open **http://127.0.0.1:8874/**.

Choose up to 12 JPEG, PNG or WebP photographs and press **Inspect photographs**.
Processing includes memory/GPU admission and loading the original image models; allow a few minutes.
Camera field of view is optional. Leave it blank if unknown.

- **Patch matches:** click a retained patch and compare it with another uploaded image, using protected content, contextual arrangement, or the original input features.
- **Reconstruction:** inspect visual-feature retention and estimated-depth reconstruction over the photograph.
- **Hidden content:** inspect reconstruction after withholding content at a fixed 30% of admitted cells. Position and geometry remain available.
- **Scene pooling:** inspect the four scene-pooling weight maps. They are not object masks or causal explanations.
- **Trained / untrained:** compare the frozen model with its seeded initialization, using the same inputs and hidden cells.

Pale cells are excluded by the original mask. Click **Full photograph** to compare the crop with the original view. The JSON download contains measurements, maps, checkpoint identity, source bindings and method qualifications. Uploads are processed and retained locally under `v2_data/biel_inspector/runs/`; nothing is uploaded to a remote service. The original image preview is resized to at most 1100 pixels; the exact canonical 518-pixel model crop is retained losslessly. A photograph decoder is not part of this model, so reconstruction is of measured features/depth, not generated RGB photographs.

## Run

```bash
/home/jubooz/landscape_signatures/scripts/biel_inspector/start.sh
```

The script uses the existing conda environments and starts `biel-inspector.service`, bound to loopback port 8874. Start it again after a reboot. To stop the inspector and its owned worker:

```bash
systemctl --user stop biel-inspector.service
```

A stop preserves inputs/results; an interrupted incomplete batch is queued again on the next start. Failed runs remain in history with their diagnostic log. Submit a new batch after correcting an error. Completed results reopen without GPU inference.

The server uses `baukultur_vpr`. Image inference uses the original `attention_pass` conda environment on DISK_2. Frozen teacher assets on Data_1 must be mounted. `prepare_runtime.py` creates verified asset links and a private teacher wrapper whose only original-code adjustment admits the local RTX 5090. The original fit sources remain unchanged. The worker checks all source/asset hashes before inference, uses one image at a time, checks attention-hook equivalence and uses the original tensor adapter and host-index validation. Each batch passes the shared 24-GB memory gate; its start is serialized for 120 seconds. The tool waits for an occupied RTX 5090 and never stops another job. It leaves the RTX 4090 alone.

The full-model checkpoint is `v2_data/biel_full_local_20261013_r2/fit/full_model.pt`, selected epoch 53. Training, corpus extraction and outer-test evaluation are not performed. Camera orientation is applied from EXIF before the original shortest-edge resize/centre-crop geometry. Unknown field of view remains unknown; depth is a teacher estimate with unqualified scale in that case. Manually selected photographs provide exploratory evidence, not an unbiased generalization estimate.

## Verify

```bash
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m pytest -q scripts/biel_inspector/test_inspector.py
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/biel_inspector/verify_run.py RUN_ID
```

`verify_run.py` reproduces model vectors and feature-retention maps independently on CPU, checks the hidden-mask/support contract, pooling normalization, similarity API and frozen model/source identities. It reads only that uploaded batch and the frozen checkpoint. Engineering examples are explicitly named `training-example-*` and are previously exposed training images, not unseen test evidence.
