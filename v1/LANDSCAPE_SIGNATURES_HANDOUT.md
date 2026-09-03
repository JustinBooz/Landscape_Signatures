> **FROZEN v1 RECORD** (moved to `v1/` on 2026-09-02). This is the v1 finding, valid until v2 validates; it is NOT a live document. Live state: [`v2/README.md`](../v2/README.md).

# Swiss Landscape Signatures — A Plain-Language Summary

**The question.** What is the territorial structure of Switzerland's visual landscape? Official
typologies partition it into discrete *types*; we measure, at national scale, whether visual
character forms separated types or one connected fabric of continuous variation.

**The approach.** We let the data answer. We took **7.2 million street-level photographs** of
Switzerland and used **three independent AI vision systems** to turn each into a numerical
"fingerprint" of how the place looks (similar-looking places get nearby fingerprints). Then we
asked a geometric question of the resulting cloud of 7.2 million points: does it break into
**separate islands** (discrete types), or form **one connected, smoothly-varying mass** (a continuum)?

**The headline finding.** *Switzerland's visual landscape is a continuous spectrum running along
about a dozen interpretable axes, not a set of discrete types.* Official landscape "types" are
useful **names drawn on a gradient**, much as "red" and "orange" are names on a continuous
spectrum of light.

### What we found
- **A continent, not an archipelago.** Four independent tests for "real gaps" all return one
  connected mass. Each of the three AI systems does independently sort the 7.2 million photos into
  **about 100–120 recurring looks** (116, 103 and 113), and those looks broadly **correspond across
  the three models** — but they are recognizable recurring looks (alpine pasture, lakeshore town)
  that *blend into one another*: peaks and ridges on a continuous surface, not separate islands.
- **A few meaningful dials.** Although each photo carries thousands of numbers, the real variation
  lives along only **~13–25 degrees of freedom** (the exact figure depends on which AI), with
  **~32 axes shared across all three AIs**, the first 16 of them exactly reproducing the set we
  originally registered. The leading ones are interpretable (a *naturalness ↔ urbanization*
  gradient, *forest enclosure*, and so on), verified against official environmental indicators.
- **The axes are named, and the names were fact-checked.** Two independent AI describers
  captioned thousands of quality-checked images at each end of every axis, and the words both
  agree on define the poles (an earlier naming pass was thrown off by glitches in how some photos
  were captured; we caught it, cleaned the images, and re-named from scratch). We then tested the
  names the hard way: **digitally erase the named thing from a photo and check whether that
  axis's score actually moves**, against erasing a random patch of the same size. For **20 of the
  32 axes**, the image regions we attributed are demonstrably what the models respond to; **50 of
  the 125 pole descriptions carry at least one word proven causal**. Erase the fields and the
  "agricultural" score drops, and *specifically* that score, ~4× more than any other axis. Words
  that describe the scenes without driving the score, and words that cannot be pointed at in an
  image ("rural"), are labelled exactly that: every name now carries its validation grade.
- **Not an artifact: a property of the landscape.** Three independent models, including one of a
  *completely different design*, see the **same** low-dimensional continuum. They agree on the big
  structure and differ only on fine detail: the signature of a *real* gradient, not a model quirk.
- **"How many types?" is the wrong question, twice over.** Demand genuine separation and
  **essentially none qualify**; the count slides from dozens to zero as you move the threshold, so
  it is a dial, not a measurement. We checked this a second, independent way: the analysis also
  summarizes the data as a set of 48 "extreme" reference looks (every photo a blend of these, never
  a hard match to one). We tested whether 48 is the *right* number and found there isn't one.
  Fewer or more "extreme looks" work just as well, with no natural stopping point, and, tellingly,
  at large counts even *randomly chosen* photos work almost as well as carefully chosen extremes.
  That is exactly what you'd expect on a continuum with no true extremes to find. Yet the regions
  that do appear are **reproducible across models**: real *regions of a continuum*, not separate
  *kinds*.
- **It is geographically real.** The map of visual distinctiveness beats a "where-the-cars-drove"
  null, reproduces across models, **aligns with the official Swiss typology far above chance**, and
  its sharpest edges match real typological boundaries **~2.4–2.7× more than chance**.
- **Adaptive, and not a hierarchy.** Landscape complexity *grows with the area you examine*, and
  finer regions do **not** nest inside coarser ones: a municipality's character is not a sub-case
  of its canton's. The continuum **reorients smoothly** across space rather than stacking into a
  taxonomy.

### Why it is trustworthy
Multiple mathematically-independent tests *converge*; each was first validated on synthetic data
with a *known* answer (one of our own statistics failed that check and was rebuilt); everything ran
on the **full 7.2 million points** across 160+ parameter settings without the verdict flipping;
three models agree; and we found and fixed our own errors in the open. We also asked the sharpest
remaining question directly: *could the AI's millions of numbers per photo be hiding real islands
under a haystack of irrelevant ones?* We built a synthetic test that hides real islands under
exactly that much irrelevant haystack and confirmed our tools still find them there; and, in the
other direction, we reran the whole analysis using *only* the handful of numbers known to carry
landscape meaning, discarding everything else. Both checks agree with the headline: no islands, in
either direction.

### Why it matters
If the reality is a continuous, low-dimensional, smoothly-reorienting field, then the right
instruments are **gradients, axes, and thresholds, not hard categories.** Typologies remain useful
*summaries of the dominant axis*, but they are conventions, not cuts at natural joints.

> **In one line:** *We went looking for an archipelago of distinct Swiss landscape types and found a
> single continent: a continuous spectrum with a few interpretable axes, reproducible across three
> independent AI systems and aligned with the official maps, in which the "types" are names we place
> on a gradient.*

*Caveats: the type-count is threshold-dependent (report the curve, not a single number), and the
most independent of the three models shows weaker (though still significant) geographic
alignment. The predictive landscape model is trained: it maps a location to a smooth,
deliberately coarse field of expected looks (a continuous field rather than a pinpoint locator)
and beats a "where-the-cars-drove" baseline, confirming it tracks the landscape itself; one
refinement is still open, as its confidence estimates run somewhat over-sure and are being
calibrated. The name fact-check has limits of its own: it can only judge words a segmenter can
point at, and erasing was tested; inserting was not.*
