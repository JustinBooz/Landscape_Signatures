# The Finding

## The question

What is the territorial structure of Switzerland's visual landscape? The country has an official
landscape typology, an expert classification that partitions it into named types. This study
measures the structure directly, from how places actually look, at national scale, and compares the
result against that official partition.

If the visual landscape comes in distinct types, then a method that measures how places look,
run over the whole country, should find well-separated groups with empty space between them: an
archipelago of islands. If instead the landscape is a continuum, the same method will still return
groups, because any grouping method always returns something, but those groups will behave like
arbitrary slices through a gradient. They shift when you change the settings, and there are no real
gaps separating one from the next.

Telling these two cases apart is the whole point, and it matters for practice: you map, regulate,
and communicate a continuum with gradients and thresholds, not with hard boundaries.

## The approach, in plain terms

We took **7.2 million street-level photographs** covering Switzerland and used **three independent
artificial-intelligence vision systems** to convert each photograph into a string of numbers, a
"visual fingerprint," such that places that look alike get similar fingerprints. We then examined
the shape of the resulting cloud of 7.2 million points and asked a geometric question: whether it
breaks into separate islands or forms one connected, smoothly-varying mass.

Using three different vision systems, including one built on a completely different principle, lets
us check whether any finding is a quirk of one model or a genuine property of the landscape.

## The answer: a continuum, not a set of types

**Switzerland's visual landscape is a continuous spectrum, not a set of discrete types.** Four
independent geometric tests for "real gaps" all return the same verdict: one connected mass, with no
empty space between would-be types. There are recognizable recurring looks, such as alpine pasture,
lakeshore town, and agrarian plateau, but they blend into one another, like peaks and ridges on a
continuous surface rather than separate islands. Official landscape "types" are useful names placed
on a gradient, much as "red" and "orange" are names on the continuous spectrum of light.

## A few meaningful dimensions

Although each photograph carries thousands of numbers, the real variation lives along only **about a
dozen to two dozen independent dimensions** (the exact figure depends on which vision system).
Roughly **32 of these dimensions are shared across all three systems**, and the leading ones are
interpretable: a *naturalness ↔ urbanization* gradient, a sense of *forest enclosure*, the openness
of agrarian land, the presence of snow and high terrain, and so on. These were checked against
official environmental indicators and line up with them.

## The dimensions are named, and the names were tested

Two independent AI describers wrote captions for thousands of quality-checked photographs at each end
of every dimension, and the words they both agreed on define what each end means. We then tested
those names the hard way: digitally erase the named thing from a photograph and check whether the
corresponding score actually moves, compared with erasing a random patch of the same size. For **20
of the 32 dimensions**, the parts of the image we attributed are demonstrably what the models respond
to: erase the fields, and specifically the "agricultural" score drops, several times more than any
other. Words that merely describe a scene without driving the score, and words that cannot be
pointed at in an image, are labelled as exactly that. Every name carries its grade.

## Not a quirk of one model

If the continuum were an artifact of one particular vision system, a different system would disagree.
It does not. Three independent models, including one of a completely different design, see the same
low-dimensional continuum. They agree strongly on the big structure and differ only in fine detail,
which is the signature of a real gradient rather than a model quirk.

## "How many types?" is the wrong question

Demand genuine separation between groups, and essentially none of them qualify: the number of "real"
types slides from dozens down to nearly zero as you tighten the standard. It is a dial, not a
measurement. We checked this a second, independent way, by summarizing the data as a set of
"extreme" reference looks with every photograph a blend of them, and found no natural number there
either. Fewer or more reference looks work equally well, with no natural stopping point, and at large
counts even randomly chosen photographs work almost as well as carefully chosen extremes. That is
exactly what a continuum with no true extremes looks like. The regions that do appear are
reproducible across models: they are real regions of a continuum, not separate kinds.

## It is geographically real

The continuum is not noise. A map of how visually distinctive each place is beats a "where the
cameras happened to go" baseline, reproduces across models, and aligns with the official Swiss
landscape typology far above chance. The places where visual character changes fastest, the
perceptual edges, line up with real typological boundaries about 2.4 to 2.7 times more often than
chance.

## Adaptive, and not a hierarchy

Landscape complexity grows with the area you examine. A whole canton mixes many regimes and needs
more dimensions to describe; a small area of a few dozen square kilometres is usually one regime and
needs fewer. And finer regions do not nest inside coarser ones: a town's character is not a sub-case
of its canton's. The continuum reorients smoothly across space rather than stacking into a neat
taxonomy.

## Ruling out hidden types

The sharpest remaining objection is that each photograph carries thousands of numbers, most of which
describe things other than landscape, so genuine islands could in principle be buried under a
haystack of irrelevant dimensions, invisible to the tests. We checked this from both directions. First, we built synthetic
data that hides real, well-separated islands under exactly that much irrelevant haystack, and
confirmed the tests still find them. Second, we reran the entire analysis using only the handful of
dimensions known to carry landscape meaning, discarding the rest, and still found no islands. Both
checks agree with the headline: the continuum is not an artifact of drowning.

## Why it is trustworthy

Several mathematically independent tests converge on the same answer. Each was first validated on
synthetic data with a known answer, and when one of our own statistics failed that check, we retired
it and built a replacement. Everything ran on the full 7.2 million points, across more than 160
different settings, without the verdict flipping. Three models agree. And we found and fixed our own
errors in the open.

## A predictive model of the landscape field

On top of the analysis we trained a model that maps location to expected look and back. Given a
photograph, it estimates a smooth, deliberately coarse distribution of where in Switzerland that
look belongs: a continuous field, not a pinpoint locator, with a typical error on the order of twenty
kilometres. It beats a "where the cameras drove" baseline, confirming that it tracks the landscape
itself rather than sampling patterns. One refinement is still open: its confidence estimates run
somewhat over-sure and are being calibrated.

## What it means

If the reality is a continuous, low-dimensional, smoothly-reorienting field, then the right
instruments for describing it are gradients, axes, and thresholds, not hard categories. Official
typologies remain useful summaries of the dominant axis, but they are conventions, not cuts at
natural joints. Mapping, regulation, and communication are best served by treating type boundaries
as contour lines on a gradient, with special attention to the places where that gradient is
genuinely steep.

## Caveats

The count of discrete types is threshold-dependent, so it should be reported as a curve, not a single
number. The most independent of the three vision systems aligns with geography more weakly than the
other two: still significantly, but the strongest claims rest on the closely-related pair. The
predictive model is deliberately coarse, and its confidence estimates are still being calibrated. The
name test can only judge words that can be pointed at in an image, and it tested erasing a feature,
not inserting one.
