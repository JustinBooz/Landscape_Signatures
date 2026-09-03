#!/usr/bin/env python
"""WS-C feasibility projection — storage + GPU arithmetic from MEASURED inputs.

Every constant below is either measured today (and tagged with how) or carried
from PROGRAM_SPEC/STAGING and tagged as such. Nothing is invented. Companion to
`wsc_download_probe.py` (which measures the rate + bytes) and `v2/WSC_FEASIBILITY.md`
(which reports the verdict).

Run: python scripts/one_off/wsc_feasibility_project.py
"""
from __future__ import annotations

GB = 1e9
TB = 1e12

# ---------------------------------------------------------------- MEASURED (2026-07-15)
# Live crop tree, `du -sb` + status-ledger pano counts.
LANES = {   # name: (bytes_on_disk, panos_done, panos_target, note)
    "google/fov90":          (38_033_337_685, 108_849, 809_087, "transient: deleted after M1 7B"),
    "google/fov72":          (38_730_664_168, 108_849, 809_087, "persistent"),
    "apple/fov_capped":      ( 5_361_921_045,  30_009, 486_867, "persistent"),
    "mapillary_pano/fov90":  (13_594_449_920,  41_798,  41_798, "transient: deleted after M1 7B"),
    "mapillary_pano/fov72":  (13_040_322_560,  41_798,  41_798, "persistent"),
    "mapillary_sequence/native": (43_861_841_920, 183_005, 494_270, "persistent"),
}
ROOT_AVAIL_NOW = 1_150 * GB          # df, 2026-07-15 22:20
DISK_1_AVAIL = 546 * GB          # internal NVMe, the only external with room
CROP_FILL_RATE_GB_H = 14.18          # measured over two windows (14.16 / 14.18)
NET_FILL_RATE_GB_DAY = 382.0         # measured (net of all writers)

# Probe: 1,380 fresh frames from the exact expansion pool (thinned motorway/0/new, flat).
DL_MEAN_B = 92_102                   # bandwidth uses the MEAN
DL_MEDIAN_B = 83_403
NATIVE_Q90_MEAN_B = 132_929          # re-encode @q90 (the mapillary_sequence convention)
CROP518_Q90_MEAN_B = 57_605          # pre-cropped 518^2 @q90
RATE_CONTENDED_LO = 30.1             # f/s, c=16 graph=2, live lanes running
RATE_CONTENDED_HI = 40.2             # f/s, c=48 graph=4, live lanes running
NIC_MBIT = 100                       # /sys/class/net/*/speed -- the hard ceiling
LIVE_LANES_MB_S = 5.61               # measured RX with probe off

# ---------------------------------------------------------------- SPEC constants
POOL_FLAT = 6_832_545                # verified: probe reproduced the ladder exactly
EXPANSION_B = 6_617_232              # Policy B (exclude fisheye, keep imputed nulls)
EXPANSION_A = 6_237_713              # Policy A
CORE_FRAMES = 5_460_700              # google+apple+pano images (v1 manifest)
SEQ_FRAMES = 1_531_942
EMB_B_PER_FRAME = 39_400             # (4096+4096+1664) x fp16 x (.pt + mmap), PROGRAM_SPEC
PIPELINE_TB_AT_138M = 0.3            # PROGRAM_SPEC D14

RATE_7B = 14.87                      # img/s compiled, MEASURED (PROGRAM_SPEC)
RATE_AIM = 104.9                     # img/s @224 stop-at-19
VJEPA_MS = 13.4                      # ms/img
DAY = 86_400


def sec_to_d(s):
    return s / DAY


def main():
    out = []
    p = out.append

    p("=" * 78)
    p("1. CROP FOOTPRINT — measured bytes/pano x target panos")
    p("=" * 78)
    total_now = total_final = transient = 0.0
    for name, (b, done, target, note) in LANES.items():
        per = b / done
        final = per * target
        total_now += b
        total_final += final
        if "transient" in note:
            transient += final
        p(f"  {name:28} {b/GB:7.1f} GB now  {done:7,}/{target:7,} panos "
          f"({done/target*100:5.1f}%)  {per/1e3:6.1f} kB/pano  -> {final/GB:7.1f} GB final   [{note}]")
    p(f"  {'TOTAL':28} {total_now/GB:7.1f} GB now  ->  {total_final/GB:7.1f} GB final "
      f"(+{(total_final-total_now)/GB:.0f} GB still to write)")
    p(f"  of which transient (fov90, freed after M1 7B extraction): {transient/GB:.0f} GB")
    p(f"  PLAN said crops ~0.6 TB @13.8M (43.4 kB/frame). MEASURED core+seq alone = "
      f"{total_final/TB:.2f} TB at {CORE_FRAMES+SEQ_FRAMES:,} frames.")
    p("")

    p("=" * 78)
    p("2. EXPANSION STORAGE — three designs, all measured on the same 250 frames")
    p("=" * 78)
    designs = {
        "verbatim raw passthrough (lossless, re-croppable)": DL_MEAN_B,
        "native re-encode q90 (mapillary_sequence convention)": NATIVE_Q90_MEAN_B,
        "pre-cropped 518^2 q90 (bakes the crop -- NOT v2-safe)": CROP518_Q90_MEAN_B,
    }
    for d, b in designs.items():
        p(f"  {d:54} {b/1e3:6.1f} kB/f -> {b*EXPANSION_B/GB:6.0f} GB")
    p(f"  (brief's figure: ~730 GB, from the census median 110,935 B on a DIFFERENT"
      f" population)")
    p("")

    p("=" * 78)
    p("3. TOTAL DISK — does it fit?")
    p("=" * 78)
    emb_no_exp = (CORE_FRAMES + SEQ_FRAMES) * EMB_B_PER_FRAME
    emb_exp = EXPANSION_B * EMB_B_PER_FRAME
    pipe_no_exp = PIPELINE_TB_AT_138M * TB * (CORE_FRAMES + SEQ_FRAMES) / 13.8e6
    pipe_exp = PIPELINE_TB_AT_138M * TB * EXPANSION_B / 13.8e6

    crops_left = total_final - total_now
    base = crops_left + emb_no_exp + pipe_no_exp
    p(f"  [A] campaign as-is (M1+M2, NO expansion), still to write:")
    p(f"        crops remaining      {crops_left/GB:7.0f} GB")
    p(f"        embeddings (6.99M)   {emb_no_exp/GB:7.0f} GB")
    p(f"        pipeline artifacts   {pipe_no_exp/GB:7.0f} GB  (0.3 TB pro-rated)")
    p(f"        SUBTOTAL             {base/GB:7.0f} GB   vs {ROOT_AVAIL_NOW/GB:.0f} GB free"
      f"  -> {'FITS' if base < ROOT_AVAIL_NOW else 'DOES NOT FIT'}"
      f"  (margin {(ROOT_AVAIL_NOW-base)/GB:+.0f} GB)")
    p(f"        note: {transient/GB:.0f} GB of fov90 is reclaimable after the M1 7B pass")
    p("")
    for label, cb in (("verbatim", DL_MEAN_B), ("native-q90", NATIVE_Q90_MEAN_B)):
        exp_total = cb * EXPANSION_B + emb_exp + pipe_exp
        tot = base + exp_total
        p(f"  [B] + WS-C expansion ({label}): crops {cb*EXPANSION_B/GB:.0f} + emb "
          f"{emb_exp/GB:.0f} + pipe {pipe_exp/GB:.0f} = {exp_total/GB:.0f} GB")
        p(f"        GRAND TOTAL needed   {tot/GB:7.0f} GB ({tot/TB:.2f} TB)")
        p(f"        root free            {ROOT_AVAIL_NOW/GB:7.0f} GB")
        p(f"        + DISK_1 NVMe    {DISK_1_AVAIL/GB:7.0f} GB  = "
          f"{(ROOT_AVAIL_NOW+DISK_1_AVAIL)/GB:.0f} GB all-in")
        short = tot - (ROOT_AVAIL_NOW + DISK_1_AVAIL)
        p(f"        SHORTFALL (even w/ NVMe) {short/GB:+7.0f} GB"
          f"   -> {'DOES NOT FIT' if short > 0 else 'fits'}")
        p("")

    p("  [C] + WS-C expansion, CHUNKED-STREAMING (download -> all 3 backbones -> delete")
    p("      the chunk's crops, retain a QC sample). PROGRAM_SPEC already marks expansion")
    p("      crops transient, and v2stream-7b proves the retrieve||extract pattern works.")
    chunk_working = 100 * GB          # a generous in-flight working set
    exp_persist = emb_exp + pipe_exp
    peak_C = base + exp_persist + chunk_working
    p(f"        expansion crops PEAK   {chunk_working/GB:7.0f} GB  (working chunk only, "
      f"not {DL_MEAN_B*EXPANSION_B/GB:.0f} GB)")
    p(f"        expansion embeddings   {emb_exp/GB:7.0f} GB  (persistent)")
    p(f"        expansion pipeline     {pipe_exp/GB:7.0f} GB  (persistent)")
    p(f"        PEAK TOTAL needed      {peak_C/GB:7.0f} GB   vs {ROOT_AVAIL_NOW/GB:.0f} GB free"
      f"  -> short {(peak_C-ROOT_AVAIL_NOW)/GB:+.0f} GB")
    after_reclaim = peak_C - transient
    p(f"        after fov90 reclaim    {after_reclaim/GB:7.0f} GB   -> short "
      f"{(after_reclaim-ROOT_AVAIL_NOW)/GB:+.0f} GB on root alone")
    allin = ROOT_AVAIL_NOW + DISK_1_AVAIL
    p(f"        with DISK_1 NVMe   {allin/GB:.0f} GB available -> margin "
      f"{(allin-after_reclaim)/GB:+.0f} GB  -> "
      f"{'FITS (thin)' if after_reclaim < allin else 'DOES NOT FIT'}")
    p("        NB requires ONE download feeding all 3 backbones before deletion;")
    p("        3 separate passes would re-download 609 GB each (bandwidth, not disk).")
    p("")

    p("=" * 78)
    p("4. GPU — gated expansion across 3 backbones")
    p("=" * 78)
    for label, n in (("Policy B (recommended)", EXPANSION_B), ("Policy A", EXPANSION_A),
                     ("STAGING's M3 line", 6_840_000)):
        s7 = n / RATE_7B
        sa = n / RATE_AIM
        sv = n * VJEPA_MS / 1000
        p(f"  {label:24} n={n:9,}  7B {sec_to_d(s7):5.2f} d | AIM {sec_to_d(sa):4.2f} d | "
          f"vjepa2 {sec_to_d(sv):4.2f} d | TOTAL {sec_to_d(s7+sa+sv):5.2f} GPU-d")
    p(f"  STAGING says '+6.84M ~ 6.6 d' for 7B. At the compiled {RATE_7B} img/s that is "
      f"{sec_to_d(6.84e6/RATE_7B):.2f} d;")
    p(f"  6.6 d implies {6.84e6/(6.6*DAY):.1f} img/s = the EAGER rate. The doc's own budget "
      f"table uses 14.87.")
    p(f"  Corrected for the gate (6,617,232): 7B = {sec_to_d(EXPANSION_B/RATE_7B):.2f} d "
      f"-> STAGING's M3 7B line is ~{6.6-sec_to_d(EXPANSION_B/RATE_7B):.1f} d pessimistic.")
    p("")

    p("=" * 78)
    p("5. DOWNLOAD WALL-CLOCK — measured, not assumed")
    p("=" * 78)
    bw = DL_MEAN_B * EXPANSION_B
    p(f"  bandwidth to move: {bw/GB:.0f} GB ({DL_MEAN_B/1e3:.1f} kB/frame mean x {EXPANSION_B:,})")
    for label, r in (("contended lo (c=16,g=2)", RATE_CONTENDED_LO),
                     ("contended hi (c=48,g=4)", RATE_CONTENDED_HI)):
        p(f"  @ {label:24} {r:5.1f} f/s -> {sec_to_d(EXPANSION_B/r):5.2f} d "
          f"({EXPANSION_B/r/3600:5.1f} h)")
    link_mb = NIC_MBIT / 8 * 0.92     # ~92% of line rate is a normal TCP ceiling
    free_now = link_mb - LIVE_LANES_MB_S
    p(f"  NIC link {NIC_MBIT} Mbit/s = {NIC_MBIT/8:.1f} MB/s theoretical, ~{link_mb:.1f} MB/s practical")
    p(f"  live lanes consume {LIVE_LANES_MB_S:.2f} MB/s -> {free_now:.2f} MB/s free now "
      f"= {free_now*1e6/DL_MEAN_B:.0f} f/s ceiling while they run")
    p(f"  after lanes finish, full link -> {link_mb*1e6/DL_MEAN_B:.0f} f/s ceiling = "
      f"{sec_to_d(bw/(link_mb*1e6)):.2f} d  [EXTRAPOLATION to the link, not measured]")
    p("")
    print("\n".join(out))


if __name__ == "__main__":
    main()
