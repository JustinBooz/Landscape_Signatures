# Geodatenshop order — AGIS LiDAR 2024 point cloud, large municipalities (DRAFT 2026-09-06)

**Why an order.** The AGIS direct download (`api.geo.ag.ch`, perimeter = Gemeinde) cuts every stream at 1,201 s,
so archives above ~10.5 GB never complete; the Geodatenshop manual (Anleitung Geodatenshop, Juli 2024, §1, §3, §4.3)
states that the direct download offers only the predefined perimeters *Kanton und/oder Gemeinde*, that custom
extents are ordered through the shop (2 coordinate pairs, administrative boundaries incl. several Gemeinden, or a
drawn polygon), and that deliveries above 15 GB go by post on a data carrier supplied by the customer
(Pauschale CHF 100, 5–7 Arbeitstage; download link ≤ 15 GB within ~3 Arbeitstage). User ruling 2026-09-06:
"Probe, then ask AGIS" — the probe is answered by the manual (no sub-municipal unit exists), so this is the ask.

**What to order.** Dataset **AGIS.kai_lidarpoint24** (LiDAR-Punktwolke 2024, classified LAZ, LV95), perimeter =
the 43 municipalities below (administrative-boundary selection, several Gemeinden in one Ausschnitt), or —
simpler and future-proof — the **whole canton** (≈ 1.3–1.5 TB), which also replaces the Euler/local partial fetches
with one consistent delivery. Delivery on the user's empty 2 TB drive by post. Format: LAZ 1.4 (as delivered by the
direct download: km tiles `<E>_<N>.laz`, point format 6, classes 1/2/3/6/7/64).

**Large municipalities (43; direct-download archive sizes, ≈ 824 GB):**

| Gemeinde | archive GB | corpus frames |
|---|---|---|
| Zurzach | 78.4 | 27477 |
| Brugg | 51.9 | 10756 |
| Baden | 40.6 | 145722 |
| Mettauertal | 29.8 | 14519 |
| Rheinfelden | 29.1 | 57481 |
| Murgenthal | 26.9 | 4657 |
| Sins | 24.8 | 8578 |
| Laufenburg | 24.8 | 13880 |
| Aarau | 24.6 | 15102 |
| Leuggern | 23.1 | 6767 |
| Suhr | 23.0 | 30225 |
| Gipf-Oberfrick | 22.0 | 5474 |
| Schinznach | 19.2 | 10365 |
| Vordemwald | 19.0 | 2100 |
| Lenzburg | 18.9 | 45507 |
| Wettingen | 18.1 | 51992 |
| Endingen | 17.4 | 3728 |
| Wittnau | 17.2 | 2048 |
| Boswil | 16.2 | 2509 |
| Obersiggenthal | 15.7 | 4413 |
| Rothrist | 15.4 | 16665 |
| Herznach-Ueken | 15.4 | 2467 |
| Oftringen | 15.2 | 28230 |
| Zofingen | 15.2 | 5556 |
| Frick | 14.6 | 15460 |
| Brittnau | 14.4 | 10207 |
| Oberkulm | 13.5 | 2148 |
| Seengen | 12.9 | 2714 |
| Zeiningen | 12.9 | 12106 |
| Unterkulm | 12.4 | 2652 |
| Schlossrued | 12.3 | 1944 |
| Gontenschwil | 12.1 | 3657 |
| Seon | 12.1 | 8861 |
| Zeihen | 11.7 | 2187 |
| Lupfig | 11.7 | 12875 |
| Schneisingen | 11.6 | 2150 |
| Gebenstorf | 10.7 | 4058 |
| Merenschwand | 10.6 | 5672 |
| Spreitenbach | 10.2 | 95063 |
| Dürrenäsch | 9.8 | 1856 |
| Sarmenstorf | 9.7 | 2578 |
| Schmiedrued | 9.6 | 3003 |
| Schupfart | 9.6 | 1958 |

**Add to the order (API returns 404 for every name variant tried):** Beinwil (Freiamt), Villmergen.

**Order text (German, for the Bemerkungen field):**

> Bestellung der LiDAR-Punktwolke 2024 (AGIS.kai_lidarpoint24, klassifizierte LAZ-Kacheln, LV95) für die oben
> aufgeführten Gemeinden (bzw. für den ganzen Kanton). Verwendungszweck: Forschungsprojekt zur schweizweiten
> Landschaftstypologie (ETH Zürich); die Daten werden nur als Eingabe für 3-D-Encoder verwendet und nicht
> weiterverbreitet. Da die Datenmenge 15 GB übersteigt, bitte Lieferung auf dem beigelegten Datenträger (2 TB,
> ext4) per Post; die Pauschale von CHF 100 wird akzeptiert. Der Direktdownload per Gemeinde bricht bei grossen
> Gemeinden nach 1200 s ab, weshalb der Bezug über den Geodatenshop nötig ist.

**Notes.** Attribution to confirm with the Nutzungsbedingungen (registry: open). The ≤ 10.5 GB municipalities
already fetched (Euler + local) remain valid; a whole-canton delivery supersedes them (one provenance).
