# Methods & Evidence

A short, non-technical account of how the finding was reached and why it can be trusted. The
emphasis is on the ideas; the study itself was run at full scale on all 7.2 million photographs.

## From a photograph to a "visual fingerprint"

Each photograph is passed through a pretrained vision model that turns the image into a long string
of numbers, a vector. These models learn, from vast amounts of unlabelled imagery, to place
similar-looking scenes close together, so two photographs of comparable places end up with similar
vectors. Crucially, the models are never told anything about Switzerland, its landscape types, or its
geography while producing these vectors; they only encode how each scene looks.

We use **three independent vision systems**: two closely-related models of different sizes, and a
third built on a completely different learning principle. Repeating everything on all three lets us
separate genuine properties of the landscape from quirks of any one model.

## Looking for structure

To search for groups, we connect each photograph to the handful of others whose fingerprints are most
similar, forming a large similarity network, and then find densely-connected communities within it.
This reliably returns on the order of a hundred communities per model. But finding communities does
not prove the landscape is made of discrete types: any grouping method returns groups whether or not
real divisions exist. The scientific work is distinguishing "groups because the data is genuinely
discrete" from "groups because we cut a gradient."

## Four independent tests for gaps

To make that distinction, four mathematically independent instruments each ask, from a different
angle, whether the cloud of fingerprints is genuinely lumpy or a smooth gradient:

1. **Is the distribution single-peaked?** If the data were several distinct types, the distribution of similarities would be multi-peaked. It is essentially single-peaked.
2. **How many genuinely separate pieces are there?** A topological test counts the truly disconnected components of the cloud. It finds one connected piece holding virtually all of the data.
3. **Do density valleys separate the groups?** A density-based method looks for low-density gaps between dense regions. It finds none; the density flows together rather than separating.
4. **How many persistent density peaks are there?** A test tuned to count genuine, persistent peaks in the density finds zero on every model.

All four agree: one connected continuum, no real gaps. The result holds across more than 160
different parameter settings without flipping.

## The same picture across independent models

The three vision systems agree on the overall geometry of the cloud and on the leading directions of
variation. The two closely-related models agree strongly, sharing roughly three-quarters of the
recoverable structure; the third, different-family model agrees on the dominant low-dimensional
gradient while differing more on fine detail. Independent systems converging on the same
low-dimensional continuum is what a real property of the landscape looks like, as opposed to an
artifact of one model.

## Validating the instruments on known answers

Before believing any instrument on real data, we first ran it on synthetic data whose answer we knew
in advance: truly separate clusters, a true continuum, datasets of known dimensionality, and
graduated blends in between. An instrument that misread a known answer was disqualified. This process
worked as intended: one of our own early statistics was found to measure the wrong thing, so it was
retired and rebuilt, and the replacement was re-validated. The instruments read true clusters as
clusters and a true continuum as a continuum.

## Ruling out a hidden archipelago

A subtle worry is that each fingerprint carries thousands of numbers, most describing things other
than landscape, so genuine islands might be "drowned" by irrelevant dimensions and missed. We tested
this from both sides. We planted real, well-separated islands inside synthetic data carrying exactly
as much irrelevant variation as the real fingerprints do, and confirmed the instruments still detect
them. And we reran the whole analysis using only the dimensions known to carry landscape meaning,
discarding the rest, and still found no islands. The instruments can see through the noise, and there
is nothing discrete hiding behind it.

## Honest uncertainty

Nearby photographs are not independent observations, so raw statistics would overstate certainty. We
account for this by measuring how many genuinely independent regions the data is really worth and by
building confidence intervals that resample whole geographic areas rather than single images. We also
state, up front, the smallest amount of discrete structure the instruments could still have detected,
so the absence of gaps is a bounded statement rather than a bare claim.

## What is deliberately not claimed

No single vision model, and no compressed version of the data, is ever treated as "the" answer; the
models are a comparison axis, and compression is used only for cross-checks. The number of discrete
"types" is reported as a curve against how strict a standard you apply, not as a single figure,
because that number is a dial rather than a measurement.
