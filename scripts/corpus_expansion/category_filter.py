#!/usr/bin/env python3
"""Category/title pre-filter for Wikimedia candidates (Stage 1b, cheap first pass).

The corpus fills Mapillary's VEHICLE/dashcam gap = off-road nature AND pedestrian/car-free
BUILT environments (squares, alleys, village cores). So the axis is **outdoor place-view vs
non-scene**, NOT landscape-vs-built — built streetscapes are KEPT.

Coarse metadata triage: DROP only when a candidate carries a clear NON-SCENE signal
(indoor / ice-cave / museum-exhibit; object close-up statue/clock/sign/emblem/logo;
reproduction/document/advertising; aerial/satellite) AND no outdoor-scene signal —
conservative, so ambiguous frames survive for the later visual scene triage. The visual
classifier is the real arbiter (categories can't tell church-exterior from -interior).

Optionally downloads a labelled KEEP/DROP image sample (scaled thumbs) for eyeballing.
"""
import os, re, sys, argparse, urllib.parse, urllib.request

UA = "landscape-signatures-research/0.1 (justinbooz@gmail.com)"

# NON-SCENE signals → drop (indoor / object close-up / reproduction / aerial)
DROP = [
    "interior", "indoor", "innen", "intérieur", "interno", "ice palace", "eispalast",
    "ice cave", "ice tunnel", "museum", "exhibition", "ausstellung", "exhibit",
    "statue", "sculpture", "skulptur", "coat of arms", "wappen", "emblem", "logo",
    "plaque", "clock", "painting", "gemälde", "fresco", "stained glass", "mosaic",
    "manuscript", "document", "stamp", "banknote", "coin", "advertising",
    "advertisement", "werbung", "poster", "aerial view", "satellite", "from space",
    "portrait of",
]
# OUTDOOR-SCENE signals → rescue (natural landscape OR built/pedestrian streetscape)
KEEP = [
    # natural
    "glacier", "gletscher", "ghiacciaio", "mountain", "berg", "montagne", "montagna",
    "alps", "alpen", "alpi", "alpine", "peak", "summit", "gipfel", "cima", "lake",
    "see", "lago", "lac", "river", "fluss", "fiume", "rivière", "waterfall",
    "wasserfall", "cascade", "pass", "valley", "tal", "val", "vallée", "valle",
    "meadow", "wiese", "alp", "pasture", "weide", "forest", "wald", "foresta",
    "forêt", "wood", "landscape", "landschaft", "paysage", "paesaggio", "panorama",
    "view", "aussicht", "viewpoint", "nature", "natur", "snow", "schnee", "neige",
    "firn", "moor", "wetland", "gorge", "schlucht", "plateau", "hill", "hügel",
    # built / pedestrian scenes (also vehicle-road gaps)
    "square", "platz", "piazza", "old town", "altstadt", "village", "dorf", "town",
    "stadt", "city", "street", "strasse", "gasse", "alley", "lane", "fountain",
    "brunnen", "tower", "turm", "houses", "rooftops", "bridge", "brücke", "harbour",
    "harbor", "hafen", "promenade", "vineyard", "rebberg", "church", "kirche", "chiesa",
]


def has(text, kws):
    t = (text or "").lower()
    return any(k in t for k in kws)


def main():
    ap = argparse.ArgumentParser()
    base = "/home/jubooz/landscape_signatures/graph_pipeline/outputs/corpus_expansion"
    ap.add_argument("--in", dest="inp", default=f"{base}/wikimedia_candidates_test_alpine.parquet")
    ap.add_argument("--sample-keep", type=int, default=10)
    ap.add_argument("--sample-drop", type=int, default=4)
    ap.add_argument("--imgdir", default=f"{base}/sample_images")
    args = ap.parse_args()
    import pandas as pd

    df = pd.read_parquet(args.inp)
    blob = (df["categories"].fillna("") + " || " + df["title"].fillna(""))
    df["has_drop"] = blob.apply(lambda s: has(s, DROP))
    df["has_keep"] = blob.apply(lambda s: has(s, KEEP))
    df["keep_flag"] = ~(df["has_drop"] & ~df["has_keep"])
    df["filter_reason"] = df.apply(
        lambda r: "kept" if r.keep_flag else "drop:nonlandscape_no_nature", axis=1)
    outp = args.inp.replace(".parquet", "_filtered.parquet")
    df.to_parquet(outp, index=False)

    n = len(df); k = int(df["keep_flag"].sum())
    print(f"[filter] {args.inp}")
    print(f"  total={n}  kept={k} ({100*k/n:.1f}%)  dropped={n-k} ({100*(n-k)/n:.1f}%)")
    print(f"  written → {outp}")
    print("\n  --- sample KEPT ---")
    for t in df[df.keep_flag]["title"].sample(min(12, k), random_state=1):
        print("    +", t)
    print("\n  --- sample DROPPED ---")
    dd = df[~df.keep_flag]
    for t in dd["title"].sample(min(12, len(dd)), random_state=1):
        print("    -", t)

    if args.sample_keep or args.sample_drop:
        os.makedirs(args.imgdir, exist_ok=True)
        def dl(sub, prefix, n_):
            sub = sub[sub["mime"] == "image/jpeg"]
            if len(sub) == 0: return
            for i, (_, r) in enumerate(sub.sample(min(n_, len(sub)), random_state=2).iterrows()):
                fn = r["title"].replace("File:", "")
                thumb = "https://commons.wikimedia.org/wiki/Special:FilePath/" + \
                        urllib.parse.quote(fn) + "?width=1024"
                safe = re.sub(r"[^A-Za-z0-9._-]", "_", fn)[:70]
                dst = os.path.join(args.imgdir, f"{prefix}_{i:02d}_{safe}")
                try:
                    req = urllib.request.Request(thumb, headers={"User-Agent": UA})
                    with urllib.request.urlopen(req, timeout=40) as resp, open(dst, "wb") as f:
                        f.write(resp.read())
                    print("    saved", dst)
                except Exception as e:
                    print("    [warn]", fn, e)
        print("\n  --- downloading sample images ---")
        dl(df[df.keep_flag], "KEEP", args.sample_keep)
        dl(df[~df.keep_flag], "DROP", args.sample_drop)


if __name__ == "__main__":
    main()
