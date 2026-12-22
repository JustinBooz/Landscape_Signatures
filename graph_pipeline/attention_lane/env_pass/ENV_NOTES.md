# attention_pass environment (built 2026-09-21, CPU checks only)

**What it is for:** the single-read corpus pass. One process reads each photo once and feeds the same decoded 518 crop
to the DINOv3 ViT-L backbone (attention graph), the DINO.txt head and text encoder, and MoGe-3. The pass itself is not
built or queued yet. Its registration text needs the user's approval before any run.

**Where:** `/media/jubooz/DISK_2/conda_envs/attention_pass` (ext4, 7.5 GB). Python 3.11.16, torch 2.11.0+cu128.

## How it was made
1. Cloned from `depth_metric`, the env that ran the MoGe-3 reliability test. It was cloned offline, with the package
   cache and temp files on DISK_2: `CONDA_PKGS_DIRS=/media/jubooz/DISK_2/conda_pkgs conda create --offline -p .../attention_pass --clone .../depth_metric`.
   This took 27 s and wrote nothing to root. Log: `clone.log`.
2. Added the 4 packages the DINOv3 / dino.txt code needs that `depth_metric` lacked. Each is pinned to the version in
   the `dinotxt` env and installed as a binary wheel with `--no-deps`: `ftfy==6.3.1`, `wcwidth==0.8.2`,
   `regex==2026.7.19` (the dino.txt tokenizer) and `pyarrow==25.0.1` (parquet reading). Log: `pip_install.log`.
   `omegaconf` is not needed, because dinov3 imports it only on a code path we do not use (same as `dinotxt`).
3. One repair to the clone. `depth_metric` has setuptools 78.1.0 installed by pip over conda's 83.0.0. The clone put
   conda's 83.0.0 files back on top of the pip files, which left a mixed folder, and `pip check` then flagged torch
   (it needs setuptools < 82). The clone's `setuptools/` folder was replaced with an exact copy of `depth_metric`'s,
   and the 83.0.0 egg-info was removed. `pip list` and `pip check` now match `depth_metric`. `conda list` still says
   83.0.0 in both envs, because conda's own records were never updated when pip replaced the package.
4. A byte comparison of the whole env against `depth_metric` shows two kinds of difference, both expected:
   - the 4 added packages;
   - files that contain the install path (launch scripts, pkg-config files, conda's compiled libraries and terminfo).

   The torch, Pillow and CUDA libraries are byte-identical to both `depth_metric` and `dinotxt` (checked by sha1).

Records in this folder: `attention_pass_pip_freeze.txt`, `attention_pass_pip_list.txt` (includes setuptools and pip),
`attention_pass_pip_check.txt` ("No broken requirements found"), `attention_pass_conda_explicit.txt`.

## What the env uses from outside itself
- **MoGe-3 code:** an editable install of `/media/jubooz/DISK_2/depth_metric_src/MoGe` at commit 74fbce05, shared
  with `depth_metric`. FlexGEMM is installed from `/media/jubooz/DISK_2/depth_metric_src/FlexGEMM` at b2fadb29.
  The weights are the HF snapshot on DISK_2, checked by sha256 at load (`depth_reliability.py:344`).
- **DINOv3 / dino.txt code:** the repo's vendored `tools/dinov3` (commit 6876159a), added to the path the same way
  `dinotxt_bridge._model()` does it (`graph_pipeline/dinotxt_bridge.py:63`). Nothing is pip-installed for it.
- **dino.txt weights:** torch.hub loads its own copies from `~/.cache/torch/hub/checkpoints/` (named by the sha256 of
  the HF files; both copies were verified intact). **Set `TORCH_HOME=/home/jubooz/.cache/torch`.** If it is unset or
  points elsewhere, torch.hub makes a new 3.4 GB copy there. In particular, `depth_reliability.py` sets TORCH_HOME to
  DISK_2 when it is unset, so it would trigger a copy if it is imported first.
- **Caches** (triton, inductor, flex_gemm, HF, pip, TMPDIR): all on DISK_2, set in `run_identity_gate.sh`.

## Known behaviour
- **The dino.txt loader ends in `.cuda()`** (`dinotxt_bridge.py:73`). On CPU, the identity gate makes
  `torch.nn.Module.cuda` a no-op for that one call only and restores it straight after (`identity_gate.py:178`). The
  module itself is unchanged. Its sha1 is 5d6f068d, the same as the patch stream's.
- **MoGe-3 fp16 does not run on CPU.** MoGe opens an fp32 autocast block inside its conv stack
  (`MoGe/moge/model/modules/conv_stack.py:170`). CPU autocast cannot do fp32, so the conv receives half-precision
  input with a float bias, and the call fails with "Input type (c10::Half) and bias type (float) should be the same".
  So CPU checks run MoGe in fp32. The adopted fp16 setting only runs on a GPU.
- **Other CPU limits:** on a machine with no GPU, MoGe's import needs the existing flex_gemm GPU-name shim
  (`env_smoke/depth_env_smoke.py:268`). Refinement (`refine_steps > 0`) needs Triton on a GPU, but the adopted
  setting uses 0.
- **numpy / scipy use OpenBLAS here and MKL in `dinotxt`.** This does not touch any torch computation. The patch-graph
  eigenvectors computed with numpy / scipy came out identical on all 8 test frames.
- **Memory and speed on CPU, 6 threads, one process with all three models loaded:** peak RSS 7.1 GB. Per photo, the
  ViT-L backbone, head and 3 hooked attention layers take about 1.2 s, and MoGe-3 fp32 (1369 tokens, no refinement)
  about 2 s. CPU is only for checks: at this speed the corpus would take about 630 days, so the corpus pass needs the
  GPUs.

## Rules
- Never install into `depth_metric` or `dinotxt`. If this env must change, clone it first and change the clone.
- Run on CPU with `CUDA_VISIBLE_DEVICES=` empty, `nice -n 10`, at most 8 threads and a 12 GB cap.
  `run_identity_gate.sh` does all of this.
- There is no GPU run of this env yet. Before any GPU use, run a short GPU identity check through
  `scripts/one_off/_gated_run.sh`: the same 8 frames on the stream's tf32 path, and MoGe fp16 compared with the stored
  `depth_reliability_t1369_r0` outputs.
