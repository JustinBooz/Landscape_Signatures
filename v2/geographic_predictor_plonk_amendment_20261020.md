# National Geographic Predictor: PLONK design amendment

Date: 2026-10-20  
Implementer: existing Claude Code “Georgraphic Predictor” session `960de786-4808-4374-a5e6-33e11e1074a4`  
Reviewer: Codex  
Workflow root: `/home/jubooz/landscape_signatures/v2_data/geographic_predictor_engineering_20261020/`

## Authority and correction

The user again identifies PLONK as an important, repeatedly requested design reference. Its omission from the architectural comparison in the initial handoff was Codex's error. The 2026-10-12 decision already requested PLONK-like conditional geographic inference; a legacy artifact named `plonk_localizability` does not discharge that requirement.

This amendment supplements the original [engineering plan](geographic_predictor_engineering_plan_20261020.md), SHA256 `dda17ef3684f6279a69252f4ac71aba7a4000368904f00e1af648a40b4f43fe6`. Preserve that bound document and all existing registrations, receipts and implementation. Where the original §2/§6 sequence makes retrieval the assumed solution and learned refinements secondary, this amendment requires an explicit PLONK-informed conditional model comparison before choosing the architecture. It adds to §12's design references and §11's review deliverables.

The user's correction establishes a required design reference, not a requirement that PLONK win or that its published global training recipe be reproduced. Existing authorization covers bounded local engineering. It does not authorize a new extraction campaign, paid compute, occupied GPUs, a full national production experiment or live promotion.

## What PLONK contributes

[Dufour et al., *Around the World in 80 Timesteps*](https://arxiv.org/html/2412.06781v1) condition coordinate generation on a frozen image embedding. They study diffusion, Cartesian flow matching and spherical Riemannian flow matching, including likelihood evaluation and geographic ambiguity. The paper separates guidance for point prediction from distribution evaluation; its global models use substantial training, so their runtime is not a local feasibility certificate. Use the method as a design reference, not as a promise of Swiss accuracy.

The [official implementation](https://github.com/nicolas-dufour/plonk/tree/76d46410910c9dfec9e19ed371450ebc7051cdf3) is pinned here at commit `76d46410910c9dfec9e19ed371450ebc7051cdf3` (official master checked on 2026-10-20). Its [pipeline](https://github.com/nicolas-dufour/plonk/blob/76d46410910c9dfec9e19ed371450ebc7051cdf3/plonk/pipe.py) associates the OSV model with StreetCLIP and the YFCC/iNaturalist models with DINOv2. Existing Swiss DINOv3 features cannot simply be passed into those pretrained heads.

Our proposed application is a learned conditional geographic predictor using reusable Swiss descriptors. Such a head could produce alternatives without requiring a national reference search for every prediction. Whether that improves this system's accuracy, geographic generalization and end-to-end cost is the engineering question, not an established result.

## Required design comparison

Write `PLONK_DESIGN_COMPARISON.md` and a machine-readable companion in the shared workflow root. Compare these distinct options:

| Option | Role and fair comparison |
|---|---|
| Existing Gaussian-mixture predictor | Preserve as the served baseline. It was trained on capture-mean landscape profiles and is not PLONK's flow architecture. Audit its training exposure and deployment-unit mismatch. |
| Small single-photo conditional mixture | A matched-feature, matched-training-population control for any new generative head, so a feature or population improvement is not attributed to flow matching. Reuse an already implemented compatible comparator where possible. |
| PLONK-informed conditional flow head | A genuine architectural candidate using compatible, frozen, cached Swiss per-photo features. Explicitly consider direct national prediction, multimodal outputs and territorial generalization. |
| Descriptor retrieval, with optional learned combination | Preserve current useful engineering. Assess it as a comparator or refinement with acquisition-aware evidence and a global rescue path, rather than presume it must be the primary predictor. |
| Official pretrained PLONK | A separate external-model reference. Establish its exact encoder, weight, preprocessing, availability and resource needs first. A bounded query comparison is optional if feasible; unknown pretraining overlap makes it a diagnostic, not a clean Swiss held-out result. Do not re-encode the corpus to make this comparator possible. |

For each option state training/deployment unit, feature identity, learned output, coordinate domain/reference measure, needed artifacts, query cost, training cost, advantages, unresolved limitations and actual evidence. Distinguish published evidence, local implementation inspection, bounded experiments and untested proposals.

There is already a local checkout at `/media/jubooz/DISK_1/plonk`, whose HEAD matches the pinned commit but whose working tree includes modified `plonk/pipe.py` and custom Swiss code. Inventory and preserve it. Compare relevant modifications with the pinned official source before reuse. Do not overwrite it or assume its custom DINOv3 preprocessing matches the current ViT-L archive.

## Finite local feasibility experiment

Add a separately registered, bounded PLONK feasibility stage to the existing engineering procedure. It should answer whether a useful conditional head can be trained and served locally, rather than attempt a global paper reproduction.

1. **Reuse features.** Begin with the per-photo descriptor already shown compatible with the unseen-image encoder. Read a fixed permitted subset sequentially into a reusable small cache; minibatch training thereafter uses that cache. No repeated image encoding, full-corpus query scans per training step or national all-pairs operation. Include cache preparation in the timing ledger.
2. **Choose the coordinate model explicitly.** Compare the rationale for the official spherical formulation with a Swiss LV95 planar adaptation, and select one for the bounded implementation before outcomes. A planar adaptation must be called PLONK-informed, not a reproduction of the spherical model. Record scaling, inverse transforms, geographic support and boundary conditioning. A Swiss-conditioned model is not an outside-country detector.
3. **Bound the experiment before launch.** Declare training/stop/development IDs, architecture/parameter count, optimizer, step or epoch ceiling, stopping rule, batch size, seed, sampler settings, maximum draws and evaluation panel. Use one initial flow configuration and the matched simple control; add only a small predefined solver/draw sensitivity, not a capacity sweep. Measure representative training and inference first, then persist a budget revision with actual CPU/GPU, RAM, disk and wall-time ceilings. Existing shared resource safeguards still apply. A cap reached without convergence is reported as such.
4. **Keep the benchmark discipline.** Follow the original acquisition and buffered-territory regimes. Freeze a versioned candidate/split amendment before viewing new comparative outcomes; record what earlier results were already seen. Never overwrite or retroactively relabel a registration. Train/stop/select on allowed fit/development groups; reserve calibration for declared uncertainty adjustments. Do not open the protected final reserve during this iteration.
5. **Compare fairly.** On common individual-photo queries report the registered fixed point decoder, kilometre errors/hits, alternative locations, coverage together with region area, abstention and source/support slices. Match permitted training data and feature inputs for the mixture-versus-flow architectural comparison. Compare separately with retrieval under the two deployment regimes. An engineering subset cannot establish national production accuracy.
6. **Measure the whole query.** Include actual image encoding, conditional sampling, mode extraction/point decoding, uncertainty/region construction, optional retrieval and export. Report draws, solver evaluations/tolerances, numerical failures, seed variability, cold/warm latency and peak memory within the two-CPU/20 GiB service. Sparse samples or a few ODE steps are not automatically an adequately resolved probability map.

If a material compatibility or measured resource obstacle prevents even this bounded experiment, report the specific evidence and smallest feasible alternative. Do not silently drop the candidate because the legacy head already has “PLONK” in its filename. Do not expand the engineering budget into production to force a positive result.

## Probability and analytical meaning

These are requirements for our implementation and independent review:

- Keep the probability law used for displayed uncertainty identifiable. If guided samples or a different point-prediction recipe improve point accuracy, expose that distinction and evaluate it; do not present a sharpened prediction as calibrated merely because its points look plausible.
- Separate samples, a smoothed sample visualization, relative scores and a normalized density. Exact or numerical flow likelihood, KDE, regional probabilities and entropy each need their own declared approximation and error checks. A sample histogram is not an exact likelihood.
- Validate coordinate transforms, density reference units, required Jacobians, boundary normalization, probability integration and region construction. Choose and report a consistent area measure for comparisons. Do not compare planar and spherical log densities without the measure conversion.
- Use small independent known-answer distributions to test multiple modes, probability mass/coverage, solver direction and tolerance, boundary behavior, and resumed versus uninterrupted execution. Include a bounded real-artifact path; synthetic success alone is insufficient.
- Retain alternatives. No hard restriction to the first predicted region, no multiplication of head and retrieval evidence as independent likelihoods, and no selected-region or selected-pattern feedback into the original image-only prediction.
- Geographic concentration/localizability is a property of the predictor and admitted photographic distribution. It does not by itself establish landscape uniqueness, homogeneity, meaning or a signature. Preserve the national landscape profiles and pattern memberships.

## Review and disposition

Each subsequent ready generation must bind this amendment and include:

- `PLONK_DESIGN_COMPARISON` with exact source/feature identities and explicit architecture disposition;
- `PLONK_FEASIBILITY.json` with the preregistered finite setup, measured budget/usage, tests, bounded results or evidenced blocker, and remaining limitations;
- updated finite `EXECUTION_PLAN.json`, distinguishing engineering evidence from unlaunched national training, calibration, frozen evaluation and deployment.

Codex independently reviews these alongside the existing material gates. Production readiness requires this design question to be addressed with evidence; it does not require adoption of flow matching, positive results or endless tuning. If the evidence favors the simpler predictor or retrieval, explain why. If the PLONK-informed head is promising, specify the smallest justified frozen production procedure and await the applicable launch authority.

Claude should acknowledge this amendment's path/hash in `PLONK_AMENDMENT_ACK.json`, identify its impact on the current stage, and continue in the same session. The recurring review must retain this requirement so the reference is not lost in later handoffs.
