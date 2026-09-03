# Summary

**The question.** What is the territorial structure of Switzerland's visual landscape? The country
has an official landscape typology, an expert partition into named types; this study measures the
structure directly, from how places actually look, and uses that typology as the reference partition
to compare the measurements against.

**The approach.** We took **7.2 million street-level photographs** of
Switzerland and used **three independent AI vision systems** to turn each into a numerical
"fingerprint" of how the place looks, so that similar-looking places get nearby fingerprints. Then we
asked a geometric question of the resulting cloud of 7.2 million points: whether it breaks into
separate islands (discrete types) or forms one connected, smoothly-varying mass (a continuum).

**The headline.** *Switzerland's visual landscape is one connected fabric: a continuous spectrum
organized along about a dozen interpretable axes, not a set of discrete types.* Official landscape
"types" are useful names for regions of that continuum, much as "red" and "orange" are names for
regions of the continuous spectrum of light.

### What we found

- **A continent, not an archipelago.** Four independent tests for "real gaps" all return one connected mass. There are recognizable recurring looks (alpine pasture, lakeshore town), but they blend into one another: peaks and ridges on a continuous surface, not separate islands.
- **A few meaningful dials.** Although each photo carries thousands of numbers, the real variation lives along only about a dozen to two dozen degrees of freedom, with roughly 32 axes shared across all three systems. The leading ones are interpretable, such as a naturalness-versus-urbanization gradient and forest enclosure, and they check out against official environmental indicators.
- **The axes are named, and the names were fact-checked.** Two independent AI describers captioned thousands of quality-checked images at each end of every axis, and the words they agreed on define the poles. We then tested the names the hard way: erase the named thing from a photo and check whether that axis's score actually moves. For 20 of the 32 axes, the regions we attributed are demonstrably what the models respond to.
- **Not an artifact.** Three independent models, including one of a completely different design, see the same low-dimensional continuum. They agree on the big structure and differ only in fine detail: the signature of a real gradient, not a model quirk.
- **"How many types?" is the wrong question.** Demand genuine separation and essentially none qualify; the count slides from dozens to zero as you move the threshold. A second, independent way of summarizing the data agrees there is no natural number of types.
- **It is geographically real.** The map of visual distinctiveness beats a "where the cameras drove" baseline, reproduces across models, aligns with the official Swiss typology far above chance, and its sharpest edges match real typological boundaries about 2.4 to 2.7 times more than chance.
- **Adaptive, and not a hierarchy.** Landscape complexity grows with the area you examine, and finer regions do not nest inside coarser ones. The continuum reorients smoothly across space rather than stacking into a taxonomy.

### Why it matters

Space is governed and designed as if it were composed of discrete, nested categories: zoning
classes, protected-area inventories, landscape typologies, planning regions inside cantons inside
the country. Those instruments assume the territory comes in kinds, with boundaries at natural
joints. The measurements here show that the visual landscape itself has a different form: a
continuous, low-dimensional, smoothly-reorienting field whose complexity depends on the scale you
examine and whose regions do not nest. That opens a different way to think about and work with
space. Gradients, axes, and explicitly chosen thresholds can serve as first-class instruments of
description, design, and governance, while categories keep their proper role as useful
conventions drawn on a continuum rather than cuts at natural joints.

> **In one line:** Switzerland's visual landscape is a single connected continuum, a spectrum with a
> few interpretable axes, reproducible across three independent AI systems and aligned with the
> official typology; its named "types" are useful partitions of a gradient, not separated islands.
