# Glossary

Plain-language definitions of the terms used across these documents and the atlas.

- **Visual fingerprint (embedding).** The string of numbers a vision model produces for a photograph. Places that look alike get similar fingerprints. The model producing it is called the *backbone*.
- **Continuum vs. archipelago.** The two candidate forms for the territorial structure of Switzerland's visual landscape. A *continuum* is a smooth gradient in which every place blends into its neighbours; an *archipelago* is a set of well-separated islands with empty space between them. The measured answer here is: continuum.
- **Community.** A densely-connected group of similar-looking photographs found in the similarity network. Communities are useful named regions of the continuum, not discrete types with empty space around them.
- **Axis.** A single direction of variation shared across the vision models, for example naturalness versus urbanization, or forest enclosure. About a dozen to two dozen such axes carry most of the real variation.
- **Intrinsic dimension.** The true number of independent directions the data actually varies along, regardless of how many numbers each fingerprint nominally contains. Here it is roughly a dozen to two dozen, far below the thousands of raw numbers, which is what a low-dimensional continuum looks like.
- **Dip test.** A check of whether a distribution is single-peaked or multi-peaked. Single-peaked is consistent with a continuum.
- **Topological (connectivity) test.** Counts how many genuinely separate connected pieces the data has. One piece means one continuum.
- **Density-based clustering.** A method that separates groups only where there is a genuine low-density gap between them. Finding no such gaps is evidence for a continuum.
- **Density-mode persistence.** A test that counts genuine, persistent peaks in the data's density. Zero persistent peaks means no discrete modes.
- **Distinctiveness (localizability).** How geographically identifiable a place looks: high where a scene's character pins down where it is, low where it could be almost anywhere.
- **Perceptual edge.** A place where visual character changes quickly over a short distance. The sharpest edges tend to coincide with official landscape-type boundaries.
- **Swiss landscape typology.** Switzerland's official expert classification of the landscape into named types, used here as an external reference to check the data-driven results against.
- **Cross-model agreement.** How similarly two independent vision systems arrange the same photographs. High agreement means a finding is a property of the landscape rather than of one model.
- **Known-answer validation.** Running each instrument first on synthetic data whose answer is known, to confirm the instrument reads truth correctly before it is believed on real data.
