# The Landscape Between Types: What 16.6 Million Photographs Reveal About the Visual Structure of a Nation

**Author:** Justin Booz *(affiliation line to confirm)*
**Proposed theme:** 4 — VIA Technology Advances and Visual Mitigation (with direct bearing on Theme 1, regulatory defensibility)
**Category:** Empirical / Experimental Study · **Format:** Oral presentation
**Submission deadline:** August 30, 2026 → Jsecter@anl.gov

*Draft v3 (2026-08-26) — prospectus register. Not for submission until wording is approved.*

---

## The question

Every landscape inventory, visual impact baseline, siting study, and scenic-quality
classification rests on the same quiet assumption: that a territory's visible landscape
comes in types — discrete, nameable kinds with boundaries between them. The assumption is
centuries old, professionally indispensable, and almost entirely untested, because there
has never been a way to measure what a whole country looks like.

Now there is. We took the complete street-level photographic record of Switzerland —
16.6 million images, every one located to the meter, resolving to 7.6 million distinct
places — and put a simple question to it: **does the visible landscape actually come in
types?**

## How we asked it

Modern vision models convert a photograph into a rich numerical description of its visual
content. Analyze millions of those descriptions and the landscape becomes a measurable
object: you can look for the clusters that types would form, the gaps that boundaries
would leave, the gradients that would betray a continuum.

We did not trust any single model to answer. Three vision systems, built by three
unrelated training philosophies, independently read every image — and a finding counts
only where they agree. We did not trust our own instruments either: every analysis that
renders a verdict had to first prove itself on synthetic landscapes with planted, known
answers — planted types must be found, planted gradients must not be mistaken for
boundaries — and refuses to run until it passes. And we did not trust the archive: a
spot photographed five hundred times counts once, cameras and platforms and seasons are
measured and subtracted, and the whole analysis was pre-registered before it ran.

That discipline is not decoration. It caught corrupted frames masquerading as a
discovery, statistical tests that could not have fired, and — most importantly — it is
what lets the answer below be carried into rooms where evidence gets cross-examined.

## What we found

**The landscape is a continuum.** Over 7.6 million places, the visual similarity
structure of Switzerland is one connected fabric — 100.000% of places in a single piece
that merges gradually, with none of the gaps that discrete types would carve. All three
model families read it the same way. It holds at every analysis scale we tested. It
appears identically in vehicle-mounted street imagery and in deliberately composed
photographs — two completely different ways of pointing a camera at the same country.
And it is not a limitation of the method: tunnel interiors, a genuinely discrete visual
world hiding inside the corpus, light up at forty-two-fold concentration the moment the
pipeline meets real separation. The instrument can see islands. Switzerland isn't one.

We can also say how big a hidden archipelago would have to be for us to have missed it —
we planted increasingly difficult artificial type-structures in the data and measured
exactly where detection fails. "There are no types" is not an absence of evidence here;
it is a bounded measurement.

**But the continuum is anything but featureless.** Places differ enormously — and
measurably — in how *many kinds of different* they contain. Our national visual-variety
field reproduces from disjoint halves of the data at 0.93–0.97 and agrees across all
three models: the visual richness of a place is as mappable as its elevation. The space
is also folded, like terrain: two scenes can appear similar while lying far apart along
the landscape's own internal geometry — which is precisely why naive similarity search
misleads, and measured structure is needed.

**Thirty shared dimensions of visual variation — discovered, not chosen.** Where our
earlier work hand-picked the axes of analysis, the axes are now found by the data itself,
under a rule that keeps a dimension only when all three models independently agree on it,
in held-out data, stably. Thirty survive. They are legible: road corridor against forest
interior; alpine openness against built settlement; winter against lush green; rural
countryside against steep mountain; clear light against overcast. Each pole carries its
meaning in measured words drawn from the photographs themselves — no human picked the
vocabulary, and no prompt told a model what to say.

**A hard limit on global description — perhaps the most consequential result.** We tested
how well any single national frame of reference can describe what individual places
contain. The answer: about half of every place's visual structure is place-specific —
unreachable by *any* global scheme, ours included. This is not a defect of the method; it
is a property of landscape. It quantifies, for the first time we know of, exactly how
much a national typology must miss — and it is an argument, from measurement, that
landscape description needs local instruments, not only national ones.

**The language of the landscape, uninstructed.** Four vision-language models wrote
223,884 free descriptions of the same 56,000 places — with no prompt at all, because we
first proved that instructions distort: under detailed prompting, one state-of-the-art
model refused to describe up to 70% of ordinary Swiss streets; shown the same images
silently, it described every single one. The lesson generalizes to every AI-assisted
workflow in this field: the prompt is part of the instrument. From those uninstructed
descriptions, a certified statistical chain distills which concepts genuinely
characterize which places — with each concept required to survive agreement across
independent model lineages before we quote it.

## What we expect to complete by conference time

The three models' internal *vocabularies* are the final piece now being computed. Each
model, examined with sparse dictionary methods, turns out to describe Switzerland with a
finite inventory of recurring visual elements — but at wildly different resolutions:
roughly nine hundred elements for one, four thousand for another, thirty thousand for the
richest. The matching now underway asks whether these are three different languages or
one language at three magnifications — whether the small vocabularies nest inside the
large one the way species nest into genera.

If they nest — and the agreement we already observe at the level of dimensions suggests
they will — the result completes the picture in the most satisfying way available:
**a continuum composed of discrete, shared, nameable elements.** No boundaries between
scene-types, but a finite inventory of ingredients, mixed in continuously varying
proportions from the Rhône valley to the Engadin. Chemistry is the exact analogy:
matter presents continuously — alloys, solutions, gradients — yet is built from a
periodic table. Typology fails at the level of scenes and succeeds at the level of
ingredients. That is what practice needed from typology all along: not "this valley is
Type 7," but *what is visually here, what would a project add or remove, and how does
the mixture compare?*

## Where this goes: a landscape foundation model

The measurements point somewhere specific. If the landscape is a continuum, if half its
local structure escapes any global frame, and if general-purpose models disagree
thirty-fold on how much visual vocabulary the same country contains, then the right
instrument for landscape is not a general-purpose model. It is a model built for
landscape.

That is this project's destination: a **Swiss Landscape Foundation Model** — one trained
encoder binding image, place, and language in a single representation, distilled from
the three models already applied to the full corpus, and supervised by assets no
general system has: the national caption corpus, the federal landscape-monitoring
indicators joined to every image, and the certified structure described above.
Its representation is deliberately organized — vegetation and architecture in designated
subspaces, camera and platform identity adversarially stripped out — so its axes carry
landscape character rather than capture circumstance.

Beyond it, two extensions are already designed. An **Element Atlas**: every validated
visual element mapped nationally, with graded — never categorical — membership in
cultural geographies, including the open question of whether Switzerland's famous
language borders are visible in the landscape itself. And a **spatial modality**: panoramic
viewpoints rendered from the national LiDAR survey, adding three-dimensional form as a
first-class input beside imagery and language — geometry that is free of cameras,
seasons, and coverage bias by its very construction, and that finally lets us separate
which parts of visual character are *form* and which are *surface*.

The model is governed by a rule we commend to the field: **instrument, never evidence.**
No finding in this project is ever re-derived from the model we built; it is a tool for
practitioners, evaluated by the same certified apparatus as everything else — and a
version of it that suddenly "discovered" landscape types would be diagnosed as a
training artifact, not published as a result.

## Why this matters here

For VIA practitioners: continuous national maps of visual character, variety,
distinctiveness, and rate-of-change at kilometer resolution — transition zones as
measured visual-sensitivity surfaces, directly relevant to siting and mitigation for
energy development. For agencies stewarding typologies: the first measured account of
where official landscape types coincide with visible transitions and where they are
conventions — with a constructive replacement vocabulary at the element level rather
than a purely deflationary verdict. For everyone bringing AI into visual resource
practice: a working demonstration that these methods can be held to evidentiary
standards — pre-registration, certification against known answers, bias measurement,
cross-model replication — strong enough for the regulatory future this field is
walking into.

The landscape between types is real. We can measure it, map it, name its ingredients,
and — soon — hand practitioners a purpose-built instrument for it.

---

*Body ≈ 1,560 words. Call requirements covered: conceptual approach and practice
context; questions; results and anticipated results; significance and intended
audience; conclusions and lessons learned.*
