# Measured caption terms for new F3-L axes

Create descriptive candidate pole terms from payload-corrected captions and new
F3-L DINO-anchor scores. Keep each caption model separate. On saved caption folds
0/1, freeze each axis's unweighted 10th/90th score percentiles and each model's
eligible literal vocabulary (at least 200 present and 200 absent captions).
Exclude empty/unsupported caption records. On folds 2/3 report weighted term
presence rates at each pole, their signed difference, unweighted counts and total
pole support. Do not report coefficients for poles with fewer than 200 captions.
Rank candidates by signed rate difference, with literal-term tie breaking; retain
every supported term association, and display ten terms per side. No p-values or
claims of validated names, independent discovery replication or confound purity.
These caption folds can overlap axis discovery; actual overlap stays in score
receipts. No language prompts, invented names or semantic blacklist are introduced.

This is a descriptive candidate reader for the new fit, not the historical naming
certification. Producer `scripts/one_off/f3_landscape_terms.py`; separate output under
each new arm's common panel. Require hashed completed scores and corrected caption
generation. Numerical fixtures cover weighted presence rates and differences.

End-to-end fixture additionally passes training-only vocabulary, reversed poles,
known rate differences, support counts and stale-caption refusal. It exposed and
fixed a NumPy-boolean JSON serialization defect before production. Receipt:
`review_2026-09-24/f3_landscape_term_adapter_checks.json`.
