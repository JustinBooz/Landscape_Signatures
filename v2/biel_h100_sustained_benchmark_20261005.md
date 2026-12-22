# Sustained H100 worker-count benchmark — 2026-10-05

Registered before outcomes in `v2_data/cloud_biel_full_20261005/sustained_20261005/registration.json`; results in `results/sweep.json` beneath that directory. Two H100 SXM cards, 54 quota-supported CPU cores, BLAS one thread, batch 16, MoGe batch 1, query chunk 1094. Teachers, masks and population unchanged.

| Workers/card | Stable images/s | Stable | Numerical parity |
|---|---:|---|---|
| 4 | 43.774 | True | True |
| 6 | 51.080 | True | True |
| 8 | 51.108 | True | True |
| 2 | 40.626 | True | True |
| 7 | 47.691 | True | True |

Eight workers/card selected by the registered highest stable-rate rule. Six is effectively tied (0.06% difference); this is not evidence of a meaningful eight-versus-six improvement. Seven, the winning count's immediate neighbor within the 1–8 memory envelope, also qualified. Not a global hardware optimum. All comparisons use the same 768-image panel, repeated for engineering timing, not independent scientific observations. Finite-panel shard imbalance affects seven workers. Warm-up followed by a separate at-least-120-second stable window; parity checked for every timed pass against the current H100 reference. Historical-native strict equivalence remains unresolved and is not certified here.

At the selected 51.108 images/s, 445,563 inputs project to 2.42 hours and about $16.9 GPU/container compute, excluding benchmark, storage, adapter and fit. Full workload mix and I/O can change this. Projected output is 520.34 GB, with 616.30 GB free at production preflight. Runtime retains a 10 GiB reserve and fails resumably if storage becomes insufficient. Existing network volume expanded to the previously authorized 700 GB ($98/month).

Production launched automatically at 15:26 UTC after checksum/code/storage preflight. Completion is not yet established; see CAMPAIGN_STATUS for live state. Production runs at most 4.5 hours; a separate five-minute monitor stops the pod on completion/failure/stall. Student training and scientific/human validation are separate and have not run here.
