# Claude Fable interpretation review

Returned before the corrections described in [review.md](../review.md). This is an interpretation review, not independent numerical validation.

**Disposition: REVISE (text only), then accept. No new experiment is needed for the restricted paper.**

## 1. Does the central claim match the evidence?

Yes, in substance. The manuscript keeps operators, populations and families separate. It does not rank scores, uses "model attention" throughout, and states that content independence, long-term persistence and national five-family coverage are unresolved. Every figure I can check against results reviewed earlier in this session agrees: the scale shares, the arrangement score and interval, the attention and relationship bands, and the temporal scores.

I have not seen the Task 1, Task 6 or Task 9 results beyond the summaries supplied here, so I take those as given.

## 2. Material problems and fixes

**A. The scale result omits two qualifiers the evidence requires (error of omission).**
The capture-weighted "majority within cells" is dominated by one source: about 62% of captures, with a 500 m between share near 0.3, while most other sources were well above that on their own support. The between-cell part also carries acquisition differences, not only the within-cell part.

- *Abstract fix:* "With each capture weighted equally, between-cell differences account for 31.81–35.59%…"
- *Results fix, after "Thus most observed variation remains within geographic cells…":* "This capture-weighted figure is dominated by the largest source group; between-cell differences likewise include which source, campaign and season photographed each cell."
- *Also:* print the random-assignment reference values beside the shares, as the source reports do.

**B. The development-panel magnitudes did not transfer, and the manuscript does not say so (error of omission).**
The earlier three-area Google panel gave much larger same-provider arrangement scores than the new Google temporal arm (0.088).

- *Fix, after the sentence on the earlier sector-reassignment experiment:* "Same-provider scores in the new areas are far smaller than in that earlier three-area panel; its magnitudes therefore do not transfer, and the cause is not identified."

**C. The temporal section's heading and one clause outrun the evidence (wording error).**
"Temporal recurrence is weaker than cross-provider correspondence" reads as an effect, while the paragraph correctly says it is not isolated. "Often by more than one year" for cross-provider date gaps is not in the evidence supplied to me.

- *Heading fix:* "Same-provider repeats a year or more apart show smaller scores."
- *Clause fix:* bind the date-gap statement to its source figure, or say "nearly all cross-provider pairs also differ in date".

**D. The mapped-type result needs its unit and noise stated where the number appears (estimand clarity).**
The 61.92% concerns variation among 1 km cell summaries in fitted directions. Sampling noise in cell means and acquisition differences sit in the within-type part. A variance share also says nothing about whether types are separated or graded.

- *Fix:* "…61.92% of variation among 1 km cell summaries lies within the mapped types; this share includes cell-level sampling and acquisition variation and does not describe the shape of the distribution between types."

**E. The abstract's cross-provider sentence lacks the pairing conditions (scope).**

- *Fix:* "…recur between Apple and Google observations of nearly co-located positions taken on different dates in 43 selected areas."

**Minor, not blocking:**

- State that the two photographic examples were chosen by score extremes after outcomes and are not representative.
- Replace "independently sourced photographic pools" with "two providers' photographic pools".
- Replace "preregistered" in the matrix with "pre-specified", and record the bootstrap seed and draw-count change there.

**Desirable future work, not errors:**

- per-source references for the scale shares;
- a per-coordinate view of the trace shares;
- attribution for the examples.

## 3. Is another experiment necessary?

Not for this paper. Its claims are descriptive and measurement-qualified, and the evidence covers them once the fixes above are made.

An experiment is needed only for stronger claims:

- **Durable place property across years:** same-provider temporal comparisons with offsets and support comparable to the cross-provider arm, as the manuscript already proposes.
- **Contribution beyond content:** a designed conditional test; the content-similar subset does not provide it.
- **National attention or relationship prevalence:** a sampling frame of eligible panoramas and a probability sample.
- **Human relevance:** separate human evidence.

The manuscript's own "Decision on further experiments" section states this correctly. Add one line there saying that quartet overlap means more quartets from the same captures would not add support.

## 4. Checks you asked for

- **Acquisition and temporal confounding:** acknowledged; fixes A and C close the gaps.
- **Selection:** stated for the 43 areas and the admitted territory.
- **Overlapping quartets and blocks:** handled in methods and captions, with intervals suppressed below ten blocks.
- **Grid sensitivity:** reported with ratios, including the positive-but-grid-bound touching endpoint.
- **Within-category variance versus topology:** needs fix D; the continuum is otherwise correctly left untouched.
- **Unequal family coverage:** clear in the text and the matrix.
- **Content-independent claims:** none made.
- **Human-attention language:** none.

With fixes A to E applied, the package is a defensible finite release.
