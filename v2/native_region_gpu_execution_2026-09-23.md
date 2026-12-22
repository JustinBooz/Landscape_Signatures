# Native region nulls: GPU execution amendment (2026-09-23)

The user requested finishing the certified independent ViT-L and 7B discovery arms as quickly as
possible and authorised GPU use while captions are paused. The post-reboot CPU ViT-L region stage
had not completed a null draw. The registered scientific test is unchanged: 200 smooth-field draws
from the fitted exponential covariance with nugget, sampled on the same 150 m national lattice,
with the same Ward tree, size bins and thresholds. The GPU runner substitutes only the FFT-based
random-field sampler for `PartitionUnits.grf_draw` during the production `regions` stage. It uses
the same circulant embedding, zero-clipped spectral density, complex normal spectrum, inverse
transform convention and per-cell nugget. PyTorch CUDA normal variates are seeded from the
registered NumPy generator; actual draws differ from the old CPU implementation but have the
same target distribution. The null-model limitation already registered for cross-coordinate
lagged covariance remains.

The runner checks the formula against the CPU FFT with identical random input: on the smoke grid,
float64 agrees to 1e-9; float32 GPU field relative error is 3.8e-7. A real 40,594-cell geometry
sampled correctly (one-coordinate standard deviation 0.998 for unit-variance input). The runner
hash and device are written to `gpu_null_execution.json` beside each arm's outputs, and a resume
refuses a changed GPU implementation. Underlying certified arm code/spec fingerprints remain
unchanged, so completed ViT-L certification and fields are reused. Re-running the arm's synthetic
battery with the GPU sampler would be a useful additional certification, but real-data release
claims remain conditional on the existing battery and the registered null model.

DISK_1 was restored read/write later on 2026-09-23 and the tracked `graph_pipeline/outputs`
symlink was returned to its original DISK_1 target. The short-lived 5090 launch was stopped
before a null draw completed. User allocated physical GPU 1 (RTX 4090); CUDA enumerates this
as device 0 when selected by its UUID. The current ViT-L and queued 7B services select
`GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310` explicitly, pass `--gpu 0`, and write that
device name in each output note. The interrupted 5090 note is kept separately.
