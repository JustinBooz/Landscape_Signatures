> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# Attention-fields literature verification (tourist/local Flickr metadata analysis)

**Date: 2026-08-07.** This document fulfils the §18 item-7 registered obligation: verify that the
planned "tourist/local attention fields" design is consistent with Eric Fischer's original
Locals and Tourists methodology and its later improvements. Web-verified citations only;
unverifiable items are listed at the end.

## 1. Eric Fischer's Locals and Tourists — classification rule (VERIFIED)

Verified verbatim from Fischer's own Flickr album description ("Locals and Tourists", user
walkingsf, album 72157624209158632, part of *The Geotaggers' World Atlas*, 2010,
https://www.flickr.com/photos/walkingsf/albums/72157624209158632/):

- **Blue (locals):** "people who have taken pictures in this city dated over a range of a month or more."
- **Red (tourists):** "people who seem to be a local of a different city and who took pictures in this city for less than a month."
- **Yellow (undetermined):** "pictures where it can't be determined whether or not the photographer was a tourist (because they haven't taken pictures anywhere for over a month)."

Data: public Flickr + Picasa search APIs, 126 cities. Secondary coverage: FlowingData (2010-06-08,
https://flowingdata.com/2010/06/08/where-the-tourists-really-flock/); MoMA *Talk to Me* (2011).
The 2013–2015 successor ("Locals & Tourists", Mapbox + Gnip, ~3B geotagged tweets Sept 2011–May 2013,
https://labs.mapbox.com/labs/twitter-gnip/locals/; Bloomberg 2015-02-23) applied the **same rule** to Twitter:
local = tweeting from the same city region for ≥1 month; tourist = <1 month there and local elsewhere.
**Precursor (predates Fischer):** Girardin, Calabrese, Dal Fiore, Ratti & Blat (2008), "Digital
Footprinting: Uncovering Tourists with User-Generated Content", *IEEE Pervasive Computing* 7(4) —
used a **30-day span between first and last photo** to separate tourists from residents in Rome.
The one-month convention is theirs first; credit both.

## 2. Photo-user-days (PUD) counting convention (VERIFIED)

Wood, S.A., Guerry, A.D., Silver, J.M. & Lacayo, M. (2013). "Using social media to quantify
nature-based tourism and recreation." *Scientific Reports* 3:2976, doi:10.1038/srep02976
(https://www.nature.com/articles/srep02976). Defines PUD: **each user contributes at most one
photo-user-day per day per cell/site**; validated against empirical visitation at 836 sites.
Operationalized in the Natural Capital Project's **InVEST "Visitation: Recreation and Tourism"
model** (https://naturalcapitalproject.stanford.edu/software/invest-models/recreation), which
computes PUD from Flickr. Our "owner-visit" (one owner, one place, one day) **is** a PUD at
place granularity — cite Wood et al. 2013 and use the PUD term.

## 3. Statistical successors and regional/national-scale precedents (VERIFIED)

- **García-Palomares, J.C., Gutiérrez, J. & Mínguez, C. (2015).** "Identification of tourist hot
  spots based on social networks: A comparative analysis of European metropolises using
  photo-sharing services and GIS." *Applied Geography* 63:408–417. Fischer-style month rule,
  **Getis-Ord Gi\*** hot/cold spots, 8 European cities. **Caution: data source is Panoramio, NOT
  Flickr** — do not cite it as a Flickr precedent.
- **Paldino, S., Bojic, I., Sobolevsky, S., Ratti, C. & González, M.C. (2015).** "Urban magnetism
  through the lens of geo-tagged photography." *EPJ Data Science* 4:5,
  doi:10.1140/epjds/s13688-015-0043-3. Flickr; city attractiveness for visitors vs residents.
- Regional/national, non-urban (directly precedent our scale):
  - **van Zanten, B.T. et al. (2016).** "Continental-scale quantification of landscape values using
    social media data." *PNAS* 113(46):12974–12979. Flickr/Panoramio/Instagram densities as
    landscape values across Europe; **accessibility, population density, terrain among explanatory
    covariates** — direct precedent for reporting an accessibility covariate beside the field.
  - **Mancini, F., Coghill, G.M. & Lusseau, D. (2018).** *PLOS ONE* 13(7):e0200565. Scotland,
    national scale; Flickr counts track surveyed nature recreation **reliably down to ~10 km** —
    a useful floor for interpreting our kriged field's resolution.
  - **Tenkanen, H. et al. (2017).** "Instagram, Flickr, or Twitter: Assessing the usability of social
    media data for visitor monitoring in protected areas." *Scientific Reports* 7:17615. 56 parks,
    Finland + South Africa, validation vs official counts; Flickr weakest of the three; performs
    worse in less-visited areas.
- **Switzerland specifically:** no Fischer-style tourist/local attention-field study for CH was
  found (a novelty point for us). Adjacent Swiss work is descriptive-language-based: Derungs &
  Purves, "Characterising landscape variation through spatial folksonomies," *Applied Geography*
  (Flickr tags/texts, Swiss mountain regions); Purves-group tag/free-list landscape comparisons
  (IJGIS 2018). Closest national-scale analog: Austrian scenic-beauty modelling from social media,
  *Humanities & Social Sciences Communications* (2024, https://www.nature.com/articles/s41599-024-04317-2).

## 4. Classification robustness (PARTIALLY VERIFIED — this is the weak flank)

- **Bojic, I., Massaro, E., Belyi, A., Sobolevsky, S. & Ratti, C. (2015).** "Choosing the Right
  Home Location Definition Method for the Given Dataset." *SocInfo 2015* (arXiv:1510.03715).
  Five home-location definitions (max photos, max user-days, max span, etc.) agree well on bank-card
  data but are **highly inconsistent on Flickr specifically** — Flickr captures travel more than
  home-range behavior. Directly relevant: our "local elsewhere" step is a home-location inference.
- **Derdouri, A. & Osaragi, T. (2021).** "A machine learning-based approach for classifying tourists
  and locals using geotagged photos: the case of Tokyo." *Information Technology & Tourism*
  23:575–609. Explicitly critiques heuristic period-of-stay rules and Shannon-entropy variants;
  proposes ML with weather/mobility/content features.
- **Not found:** any study validating span-based tourist/local labels against per-user ground truth
  (self-reported residence), or publishing a misclassification **rate** for the one-month rule.
  Existing validation (Wood, Tenkanen, Mancini) is of **aggregate counts vs visitation**, never of
  the labels. No canonical minimum-photo floor exists in the literature; Fischer's yellow
  (undetermined) class is the de facto treatment of low-activity users.

## 5. Current critiques, 2020–2026 (VERIFIED) — limitation language, not reassurance

- **Leppämäki, T., Heikinheimo, V., Eklund, J., Hausmann, A. & Toivonen, T. (2025).** "The rise and
  fall of the social media platform Flickr: Implications for nature recreation research." *Journal
  of Outdoor Recreation and Tourism* 50:100880. 229M georeferenced uploads, 1.5M users, 2010–2022:
  Flickr volume and active users **more than halved from the 2011 peak by 2022**; strong Europe/
  North-America bias; scarce data in less-visited areas. Flickr today measures a shrinking,
  demographically narrow, camera-enthusiast population; recent-year fields are thin. Any claim we
  make is about attention **during the corpus window**, not present-day visitation.
- **Platform access collapse:** Instagram's research-usable API was shut down April 2018
  (TechCrunch 2018-04-04); the "post-API age" (Freelon et al. 2024, *Sage* journals) is why studies
  fell back to Flickr — availability, not superiority (Leppämäki 2025 makes the same point).
  Panoramio itself closed in 2016. Recent alternatives in the literature: iNaturalist observation
  metadata, Strava Metro, mobile-network data (each with its own bias; a locals/tourists split on
  iNaturalist exists so far only as a non-academic demonstration, exclav.es 2023-03-22).
- **Ethics/GDPR:** Di Minin, E. et al. (2021). "How to address data privacy concerns when using
  social media data in conservation science." *Conservation Biology* 35:437–446,
  doi:10.1111/cobi.13708. GDPR-oriented guidelines: data minimization, aggregation, no
  re-publication of identifiable per-user trajectories. Our metadata-only, where-not-what design
  with aggregated field outputs is aligned, but owner IDs are personal data while held — store
  minimally, publish only aggregates.

## 6. Verdict

**The claim is supportable with two corrections.** Our design is consistent with the Fischer rule
family — local = ≥~30-day activity span in a region, tourist = short span there **and** local
elsewhere, an explicit undetermined class (Fischer 2010; same rule reused on Twitter/Mapbox 2013–15)
— and with the field's standard counting unit (owner-visit = PUD; Wood et al. 2013 / InVEST). The
statistical upgrades we invoke are real (García-Palomares 2015 Getis-Ord; Paldino 2015), and
national/non-urban application is precedented (van Zanten 2016; Mancini 2018; Tenkanen 2017).
Corrections: (a) credit **Girardin et al. 2008** as the origin of the 30-day convention, not only
Fischer; (b) García-Palomares used **Panoramio**, not Flickr. Deviations that are extensions, not
conflicts: the explicit **25 km region** (Fischer's "city" was never radius-defined — ours is more
reproducible but has no canonical value, so sensitivity must be shown); the **kriged contrast
field** (beyond hot-spot practice but in the spirit of Paldino's intensity surfaces; note PUD counts
are non-Gaussian — transform or model accordingly); the **accessibility covariate** (precedented by
van Zanten); and the association against measured visual-geometry fields (novel; no conflicting
practice). The honest weaknesses are §4 (span labels never validated per-user anywhere in the
literature) and §5 (Flickr decline/bias) — state both as limitations.

## Implications for our registered design

1. Call the counting unit **PUD** (Wood et al. 2013) explicitly; it is the recognized standard.
2. Keep the **undetermined class** and report its share; never fold it into tourist or local.
3. Keep the 30-day span (Girardin/Fischer convention) but **pre-register a sensitivity grid**
   (e.g. 21/30/60 days × 10/25/50 km) — Bojic 2015 shows Flickr home-location inference is
   method-sensitive, and no ground-truth validation exists to lean on.
4. Add an explicit **minimum-activity floor** (e.g. <2 active days ⇒ undetermined); no canonical
   value exists, so the choice must be documented, not inherited.
5. Stratify or window by **era** (e.g. pre/post-2019) and report contrast-field stability across
   eras; frame all claims as attention during the corpus window (Leppämäki 2025).
6. Report the ~10 km empirical reliability floor (Mancini 2018) next to the kriged field's
   effective resolution; treat finer structure as unvalidated.
7. Ethics: metadata-only + aggregate-only outputs, minimal retention of owner IDs (Di Minin 2021).

## Not verified

- Any per-user ground-truth validation or misclassification rate for span-based tourist/local
  rules (none found — absence of evidence, not evidence of adequacy).
- A canonical minimum-photo/activity threshold in the literature (none found).
- Any Fischer-style tourist/local study for Switzerland specifically (none found).
- Paldino et al. 2015's internal visitor/resident classification details (bibliographic
  verification only; full text not retrieved).
- Leppämäki et al. 2025's specific stance on pre-2019 data validity (paywalled; the authors' blog
  does not state one).
- Fischer's own technical write-up of the Twitter-era rule (verified only via Mapbox labs page and
  press coverage, not a first-person methods post).
