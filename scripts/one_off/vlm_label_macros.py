#!/usr/bin/env python
"""vlm_label_macros.py — targeted binary labels for CLOSE-UP/MACRO subjects in the core subset.

Why separate from vlm_label_subset_sample.py: the general pass lumped flora macros, fauna
close-ups, vehicle portraits and food into one `other_nonlandscape` class, which is NOT one
visual class — its one-vs-rest head could not reach the 0.98 precision bar (2026-08-04), so
macros survived the gate and the user flagged them. A binary question on a single coherent
class gives a head that separates.
"""
import argparse
import glob
import io
import json
import os
import random
import tarfile

PROMPT = (
    "Look at this photograph. Is the subject a CLOSE-UP of a single plant, flower, fungus, "
    "lichen, insect, bird, animal, vehicle or object that fills the frame, with no surrounding "
    "landscape and no sense of place visible?\n"
    "Answer with exactly one word: macro_closeup or has_place\nAnswer:")

REPO = "/home/jubooz/landscape_signatures"
LANES = {"flickr": f"{REPO}/v2_data/corrected_crops/flickr_core/native",
         "commons": f"{REPO}/v2_data/corrected_crops/commons_core/native"}
OUT = f"{REPO}/v2_data/curation/vlm_macro_labels.jsonl"


def sample_images(n_total, seed):
    rng = random.Random(seed)
    got = {}
    for lane, pool in LANES.items():
        tars = sorted(glob.glob(f"{pool}/*.tar"))
        rng.shuffle(tars)
        for t in tars:
            if len(got) >= n_total:
                break
            try:
                with tarfile.open(t) as tf:
                    members = [m for m in tf.getmembers() if m.name.endswith(".img.jpg")]
                    rng.shuffle(members)
                    for m in members[:40]:
                        k = m.name[:-len(".img.jpg")]
                        if k not in got:
                            got[k] = (lane, tf.extractfile(m).read())
                            if len(got) >= n_total:
                                break
            except Exception:
                continue
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--model", default="google/gemma-4-E4B-it")
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            try:
                done.add(json.loads(line)["sample_key"])
            except Exception:
                pass
        print(f"[resume] {len(done):,} already labelled", flush=True)
    imgs = {k: v for k, v in sample_images(a.n, a.seed).items() if k not in done}
    print(f"{len(imgs):,} to label", flush=True)
    if not imgs:
        print("VLM_MACRO_DONE")
        return

    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    keys = list(imgs)
    with open(OUT, "a") as fout:
        for i in range(0, len(keys), a.batch):
            chunk = keys[i:i + a.batch]
            msgs, pil = [], []
            for k in chunk:
                im = Image.open(io.BytesIO(imgs[k][1])).convert("RGB")
                im.thumbnail((512, 512))
                pil.append(im)
                msgs.append([{"role": "user", "content": [{"type": "image"},
                                                          {"type": "text", "text": PROMPT}]}])
            texts = [proc.apply_chat_template(m, add_generation_prompt=True) for m in msgs]
            inputs = proc(text=texts, images=[[p] for p in pil], return_tensors="pt",
                          padding=True).to("cuda")
            with torch.inference_mode():
                gen = model.generate(**inputs, max_new_tokens=6, do_sample=False)
            outs = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)
            for k, o in zip(chunk, outs):
                low = o.lower().replace(" ", "_")
                lab = ("macro_closeup" if "macro" in low
                       else ("has_place" if "place" in low else "unparsed"))
                fout.write(json.dumps({"sample_key": k, "lane": imgs[k][0], "label": lab,
                                       "raw": o.strip()[:30]}) + "\n")
            fout.flush()
            if (i // a.batch) % 25 == 0:
                print(f"  {i + len(chunk):,}/{len(keys):,}", flush=True)
    print("VLM_MACRO_DONE", flush=True)


if __name__ == "__main__":
    main()
