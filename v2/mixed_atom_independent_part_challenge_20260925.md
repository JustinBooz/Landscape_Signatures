# Prospective mixed-atom part challenge from a separate source-balanced sample

Registered 25 September 2026 before candidate selection. The 192-photo
landscape-role-extremes panel revealed contrasting mixed-atom behavior:
1109 frequently localizes at a lower image edge, while 1404 often
follows exterior paved surfaces. Those interpretations are hypotheses,
not atom classes. This challenge uses the already frozen 4,096-photo,
eight-source ViT-L regional-context sample, which preceded the 192
panel. Exclude any overlap with the 192 panel and with its earlier held
out samples before selection.

For each of eight sources and each atom 1109 and 1404, read its positive
mean response from the exact original-row pooled region-code CSR.
Select two distinct photos from the top quartile of positive responses
using a deterministic SHA-256 rank over source, atom, global row and a
fixed seed. Select one further photo nearest the median positive
response, with deterministic hash tie-breaking. Keep three distinct
photos per source×atom where support permits, allowing one photograph
to appear for both atoms but not duplicate within an atom. This
samples strong and ordinary activations without selecting on caption,
geodata, photograph appearance or reviewed semantic outcome. Save all
eligible positive counts, source quantiles, selected original rows,
UIDs, code-shard identity and input hashes before photographic review.

Render exact original photographs and 8×8 target-atom response overlays
only after selection. An independent part review should classify the
**firing cells** as visible exterior, capture/interior, mixed or
uncertain, retaining exterior roads and buildings. Report atom×source
contingencies and counterexamples; the small fixed-source panel will
not estimate national precision. A generic bottom-row rule or atom
identity cannot be promoted without this review and a separate
geographic/seasonal transfer check. No segmentation or exclusion is
authorized by the selector alone.

Archive rendering is checkpointed per selected original embedding
shard. Resolve each tar through the certified corpus-tar index, store
the exact member name and source image SHA-256, and cache a normalized
224-pixel review copy with its own hash. On restart, verify receipts
before skipping. Overlay each atom's 8×8 positive response on its
photograph, retaining the unmarked review copy too. Do not use a
caption or geodata to produce the visual verdict.
