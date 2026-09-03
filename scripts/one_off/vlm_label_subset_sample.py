#!/usr/bin/env python
"""vlm_label_subset_sample.py — VLM labels a stratified sample of the Flickr/Commons core subset
into the content-gate taxonomy, producing the probe sets the gate's classifier fits on.

Why a VLM and not clustering: the corpus is a CONTINUUM (the project's central finding), so
k-means over the subset returns BLENDED clusters — verified 2026-08-04, the largest cluster
(9,392 imgs) spanned helicopters, portraits, malls, churches and owls. Cluster-level labelling
therefore cannot produce clean probes; per-image labels can.

Cost shape: the 7B embeddings for all ~300k subset images already exist, so this script only
labels a SAMPLE (default 4,000); the gate's linear probe then scores all 300k from the existing
embeddings in seconds. No human time required.

Env: vlm_gemma4 (transformers 5.10.2 + nightly cu128 torch). One model at a time; pin the GPU
with CUDA_VISIBLE_DEVICES.
"""
import argparse
import glob
import io
import json
import os
import random
import tarfile

CLASSES = ["landscape_scene", "portrait_group", "indoor", "document_artwork",
           "screenshot_render", "other_nonlandscape"]
PROMPT = (
    "Classify this photograph into exactly one category. Answer with the category word only.\n"
    "landscape_scene = an outdoor view of terrain, settlement, vegetation, water, sky or "
    "infrastructure seen as part of a place (including streets, villages, farmland, forest, "
    "mountains, lakeshores).\n"
    "portrait_group = people are the subject (portrait, selfie, group photo, sports action).\n"
    "indoor = taken inside a building (room, hall, shop, restaurant, church interior, vehicle "
    "interior, museum).\n"
    "document_artwork = a document, map, diagram, painting, drawing, sculpture, sign or "
    "close-up object photographed as an artefact.\n"
    "screenshot_render = a screenshot, computer rendering, satellite or orbital image, or an "
    "image with overlaid graphics/text.\n"
    "other_nonlandscape = an outdoor close-up of an animal, plant, food or vehicle where no "
    "sense of place is visible.\n"
    "Category:")

REPO = "/home/jubooz/landscape_signatures"
LANES = {"flickr": f"{REPO}/v2_data/corrected_crops/flickr_core/native",
         "commons": f"{REPO}/v2_data/corrected_crops/commons_core/native"}
OUT = f"{REPO}/v2_data/curation"


def sample_images(n_total, seed):
    """Stratified by lane and by cluster (clusters.parquet from the curation pass, if present)."""
    import pandas as pd
    rng = random.Random(seed)
    strata = {}
    cl_path = f"{OUT}/clusters.parquet"
    if os.path.exists(cl_path):
        cl = pd.read_parquet(cl_path)
        for r in cl.itertuples(index=False):
            strata.setdefault((r.lane, int(r.cluster)), []).append(r.sample_key)
    per = max(1, n_total // max(1, len(strata))) if strata else None
    want = set()
    if strata:
        for _, keys in strata.items():
            rng.shuffle(keys)
            want.update(keys[:per])
    got = {}
    for lane, pool in LANES.items():
        tars = sorted(glob.glob(f"{pool}/*.tar")); rng.shuffle(tars)
        for t in tars:
            if len(got) >= n_total:
                break
            try:
                with tarfile.open(t) as tf:
                    members = [m for m in tf.getmembers() if m.name.endswith(".img.jpg")]
                    rng.shuffle(members)
                    for m in members:
                        k = m.name[:-len(".img.jpg")]
                        if (not want or k in want) and k not in got:
                            got[k] = (lane, tf.extractfile(m).read())
                            if len(got) >= n_total:
                                break
            except Exception:
                continue
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="google/gemma-4-E4B-it")
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    out_path = f"{OUT}/vlm_labels.jsonl"
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                done.add(json.loads(line)["sample_key"])
            except Exception:
                pass
        print(f"[resume] {len(done):,} already labelled", flush=True)

    print("sampling …", flush=True)
    imgs = {k: v for k, v in sample_images(a.n, a.seed).items() if k not in done}
    print(f"  {len(imgs):,} to label", flush=True)
    if not imgs:
        print("VLM_LABEL_DONE"); return

    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    keys = list(imgs)
    with open(out_path, "a") as fout:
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
                gen = model.generate(**inputs, max_new_tokens=8, do_sample=False)
            outs = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)
            for k, o in zip(chunk, outs):
                lab = next((c for c in CLASSES if c in o.lower().replace(" ", "_")), "unparsed")
                fout.write(json.dumps({"sample_key": k, "lane": imgs[k][0],
                                       "label": lab, "raw": o.strip()[:40]}) + "\n")
            fout.flush()
            if (i // a.batch) % 20 == 0:
                print(f"  {i + len(chunk):,}/{len(keys):,}", flush=True)
    print("VLM_LABEL_DONE", flush=True)


if __name__ == "__main__":
    main()
