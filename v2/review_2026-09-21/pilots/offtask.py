import json, re
ST = "/media/jubooz/DISK_1/v2_caption_stores/region_crops/captions"
pats = {"markdown_bold": r"\*\*", "reminder/disclaimer": r"reminder|disclaimer|always follow|consult", "question_mark": r"\?",
        "refusal/cannot": r"\bI (can't|cannot|am unable)|\bimpossible to (say|determine|tell)", "second_person_you": r"\byou\b",
        "blurry/low-res": r"blurr|low[- ]resolution|pixelat", "close-up": r"close[- ]up"}
for fam in ("gemma4", "molmo2"):
    n = 0; c = {k: 0 for k in pats}
    with open(f"{ST}/arm-empty_{fam}.jsonl") as f:
        for line in f:
            if '"type": "caption"' not in line[:40]: continue
            t = json.loads(line).get("text") or ""; n += 1
            for k, p in pats.items():
                if re.search(p, t, re.I): c[k] += 1
    print(fam, n, {k: round(v / n, 3) for k, v in c.items()})
