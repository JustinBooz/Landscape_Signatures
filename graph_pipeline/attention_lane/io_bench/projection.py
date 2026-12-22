#!/usr/bin/env python
"""Single-read corpus pass: projection from the io_bench measurements (no model, no I/O beyond reading the jsons).

Every number carries a label: MEASURED (a file in this folder, the stream's own log/records, or the MoGe-3 reliability
outputs) or ESTIMATE (an assumption stated next to it). Writes io_bench/projection.json and prints a plain summary.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = "/home/jubooz/landscape_signatures"
N = 16_576_564


def J(name):
    return json.load(open(os.path.join(HERE, name)))


inv, shard, peek, graph = J("corpus_inventory.json"), J("decode_bench_shard.json"), J("decode_bench_peek.json"), \
    J("graph_bench_graph.json")
speed = json.load(open(os.path.join(R, "graph_pipeline/outputs_v2_vitl/attention_lane/depth_reliability/speed_bench.json")))
rel = json.load(open(os.path.join(R, "graph_pipeline/outputs_v2_vitl/attention_lane/depth_reliability_t1369_r0/summary.json")))

# ---------------------------------------------------------------- GPU rates
# MEASURED: ViT-L stream (backbone + dino.txt head + 8x8 pooling, tf32, batch 32), steady per card, from its log
# (v2_data/logs/vitl_patch_stream.log; per-shard img/s grouped by worker tag; W0 = 5090 alone, W1 + W2 share the 4090)
VITL_5090 = 71.6          # W0 steady on expansion / pano_ch / apple / flickr shards (img/s)
VITL_4090 = 21.5 + 21.4   # W1 + W2 (two processes on the 4090)
moge = {(r["num_tokens"], r["refine_steps"], r["batch"]): r.get("images_per_s") for r in speed["results"]}
MOGE_5090_B8 = moge[(1369, 0, 8)]              # MEASURED 5090 speed bench, batch 8
MOGE_5090_B1 = round(1 / rel["projection"]["moge_call_s_median"], 1)   # MEASURED reliability run, batch 1 (962 calls)
RATIO_4090 = round(VITL_4090 / VITL_5090, 3)   # ESTIMATE: the stream's 4090/5090 ratio applied to MoGe-3 (never timed on the 4090)
EXTRA = 0.10     # ESTIMATE: hooked attention in 4 layers + 4 affinities + pooling + depth cell pooling on the GPU, as a
                 # share of the ViT-L time (by FLOPs ~ +3-4 %; 10 % allows for materialising the attention matrices)
EFF_STREAM = round(16_496_270 / (47.2953 * 3600) / 115.3, 3)   # MEASURED: stream average / steady aggregate


def card(vitl, moge_rate):
    t = (1 / vitl) * (1 + EXTRA) + 1 / moge_rate
    return round(1 / t, 1)


gpu = {}
for label, mb in (("optimistic (MoGe-3 batch 8)", MOGE_5090_B8), ("conservative (MoGe-3 batch 1)", MOGE_5090_B1)):
    r5 = card(VITL_5090, mb)
    r4 = card(VITL_4090, mb * RATIO_4090)
    tot = round(r5 + r4, 1)
    h = N / tot / 3600
    gpu[label] = {"5090_img_s": r5, "4090_img_s": r4, "both_img_s": tot,
                  "corpus_hours_steady": round(h, 1), "corpus_days_steady": round(h / 24, 2),
                  "corpus_days_at_stream_efficiency": round(h / EFF_STREAM / 24, 2)}

# ---------------------------------------------------------------- CPU per photo
by_src = {g["source_group"]: g["rows"] for g in inv["by_source"]}
ms_src = {g: v["ms_per_image"]["mean"] for g, v in peek["groups"].items()}
ms_src["expansion-mapillary_expansion"] = shard["one_worker"]["ms_per_image"]["mean"]     # the one-shard figure
dec_ms = sum(by_src[g] * ms_src[g] for g in by_src) / sum(by_src.values())
ipc = shard["one_worker"]["images_per_s"] / shard["pool_scaling"][0]["images_per_s"]      # pool(1) vs direct
cp = graph["cpu_s_per_photo_4_layers"]
cuts_d3, cuts_d5 = cp["cuts_only_eigsh_depth3_given_affinity_from_gpu"], cp["cuts_only_eigsh_depth5_given_affinity_from_gpu"]
cuts_d3_eigh = round(4 * graph["ms_per_layer"]["cuts3_eigh"]["mean"] / 1e3, 3)
aff32 = round(4 * graph["ms_per_layer"]["aff32"]["mean"] / 1e3, 3)
pool_cpu_d3 = round(4 * graph["ms_per_layer"]["pool3"]["mean"] / 1e3, 3)
depth_code_now = round((graph["depth_attrs_ms"]["pool33_loop_depth"]["mean"] + graph["depth_attrs_ms"]["pool33_normal_loop"]["mean"]
                        + 4 * graph["depth_attrs_ms"]["parts_attrs_8parts"]["mean"]) / 1e3, 3)
cpu = {"decode_ms_per_frame_corpus_weighted_E_core": round(dec_ms, 2),
       "decode_ipc_overhead_factor": round(ipc, 2),
       "cuts_eigsh_4_layers_s": {"depth3": cuts_d3, "depth5": cuts_d5},
       "cuts_quicklook_eigh_4_layers_s_depth3": cuts_d3_eigh,
       "affinity_fp32_on_cpu_4_layers_s": aff32,
       "attention_pooling_on_cpu_4_layers_s_depth3": pool_cpu_d3,
       "depth_attributes_reliability_code_as_is_s (pool33 + normals + parts_attrs x 4 layers x 8 parts)": depth_code_now}

ATTRS_REWRITE_S, WRITER_S, DRIVER_CORES = 0.010, 0.005, 1.0   # ESTIMATES (cell-level attributes; packing; per GPU process)
cores = {}
for label, g in gpu.items():
    R_ = g["both_img_s"]
    row = {"img_s": R_}
    row["decode_cores"] = round(R_ * dec_ms * ipc / 1e3, 2)
    row["feeder_parent_cores"] = round(2 * 0.1, 2)     # ESTIMATE from the measured parent share 0.13 at 101 img/s
    for d, c in (("depth3", cuts_d3), ("depth5", cuts_d5)):
        row[f"cut_cores_{d}"] = round(R_ * c, 1)
    row["cut_cores_quicklook_eigh_depth3"] = round(R_ * cuts_d3_eigh, 1)
    row["attr_writer_cores"] = round(R_ * (ATTRS_REWRITE_S + WRITER_S), 2)
    row["gpu_driver_cores"] = 2 * DRIVER_CORES
    row["total_cores_depth3"] = round(row["decode_cores"] + row["feeder_parent_cores"] + row["cut_cores_depth3"]
                                      + row["attr_writer_cores"] + row["gpu_driver_cores"], 1)
    row["total_cores_depth5"] = round(row["decode_cores"] + row["feeder_parent_cores"] + row["cut_cores_depth5"]
                                      + row["attr_writer_cores"] + row["gpu_driver_cores"], 1)
    row["if_cpu_also_computed_affinity_extra_cores"] = round(R_ * aff32, 1)
    row["if_cpu_also_pooled_attention_extra_cores"] = round(R_ * pool_cpu_d3, 1)
    row["if_depth_attributes_used_todays_code_extra_cores"] = round(R_ * depth_code_now, 1)
    cores[label] = row
# CPU-bound ceiling for a given number of free cores after drivers/decode/writer (~3 cores)
ceiling = {f"{k}_free_cores": {"depth3_img_s": round((k - 3) / cuts_d3, 1), "depth5_img_s": round((k - 3) / cuts_d5, 1)}
           for k in (8, 10, 12, 14)}

# ---------------------------------------------------------------- I/O, RAM, disk
data1_share = next(m for m in inv["by_mount"] if m["mount"] == "/media/jubooz/Data_1")
io = {"read_total_TB": round(inv["tar_GB_total"] / 1e3, 2),
      "Data_1_read_MB_s_measured": shard["scan"]["MB_per_s"],
      "Data_1_TB": round(data1_share["tar_GB"] / 1e3, 2),
      "Data_1_pure_read_hours_at_measured_rate": round(data1_share["tar_GB"] * 1e3 / shard["scan"]["MB_per_s"] / 3600, 1),
      "read_MB_s_needed_at_50_img_s": round(50 * inv["mean_tar_kB_per_frame"] / 1e3, 1)}

KB = 1024


def per_photo_bytes(K, heads=16, both_vectors=True, per_head=True, dtype_bytes=1):
    per_layer = (1089                                          # leaf label per patch (uint8)
                 + (K - 1) * 2                                 # split normalized-cut costs (fp16)
                 + (heads if per_head else 1) * K * K * 2      # part-to-part attention (fp16)
                 + heads * K * 2                               # CLS -> part mass per head (fp16)
                 + K * (2 if both_vectors else 1) * (1024 * dtype_bytes + (2 if dtype_bytes == 1 else 0))  # node vectors
                 + K * 2)                                      # patch count per leaf (uint16)
    common = 1089 * (2 + 1 + 3) + 256                          # cell depth fp16, valid share u8, normal 3 x int8; FOV etc.
    return 4 * per_layer + common


layouts = {}
for name, kw in (("8 leaves/layer, both vectors int8, per-head attention", dict(K=8)),
                 ("16 leaves/layer, both vectors int8, per-head attention", dict(K=16)),
                 ("32 leaves/layer, both vectors int8, per-head attention", dict(K=32)),
                 ("32 leaves/layer, text-aligned vector only int8, head-mean attention", dict(K=32, both_vectors=False, per_head=False)),
                 ("8 leaves/layer, both vectors fp16, per-head attention", dict(K=8, dtype_bytes=2))):
    b = per_photo_bytes(**kw)
    layouts[name] = {"kB_per_photo": round(b / KB, 1), "corpus_TB": round(b * N / 1e12, 2),
                     "write_MB_s_at_50_img_s": round(b * 50 / 1e6, 1)}
free_now = {"DISK_1 (NTFS, nvme)": 501, "DISK_2 (ext4, nvme)": 81, "EXTERNAL_4 (ext4, usb ssd)": 59,
            "root (ext4; rule: nothing large)": 62, "Data_1 (exFAT usb hdd; the read source)": 844}
words = {"vocabulary_terms": 13460, "forms": 2, "text_vectors": 26920,
         "leaf_vectors_at_8_leaves": 32 * N,
         "GFLOP_per_scoring_pass_at_8_leaves": round(32 * N * 26920 * 1024 * 2 / 1e9),
         "note": ("ESTIMATE: one GPU pass is minutes of arithmetic; reading the stored text-aligned vectors "
                  "(~0.54 TB at 8 leaves/layer, int8) dominates; a matched null doubles the arithmetic")}
ram = {"per_gpu_process_GB": "4-6 (ESTIMATE: CUDA context, pinned buffers; the CPU backbone forward bench peaked at "
                             f"{J('graph_bench_forward.json')['max_rss_GB']} GB)",
       "decode_parent_GB_measured": shard["max_rss_GB_parent"], "decode_child_GB_measured": shard["max_rss_GB_children"],
       "cut_worker_GB": "~0.2 each (ESTIMATE: 1089 x 1089 fp64 = 9.5 MB per matrix)",
       "shard_buffers_GB": "~1.7 per process for a 20,000-row shard at 86 kB/photo (ESTIMATE; less if flushed in chunks)",
       "total_GB": "~15-20 (ESTIMATE)"}
out = {"built_from": ["corpus_inventory.json", "decode_bench_shard.json", "decode_bench_peek.json", "graph_bench_graph.json",
                      "depth_reliability/speed_bench.json", "depth_reliability_t1369_r0/summary.json",
                      "v2_data/logs/vitl_patch_stream.log (per-worker rates)"],
       "measured_gpu_inputs": {"vitl_5090_img_s": VITL_5090, "vitl_4090_img_s": VITL_4090,
                               "moge3_1369_r0_5090_batch8_img_s": MOGE_5090_B8, "moge3_1369_r0_5090_batch1_img_s": MOGE_5090_B1,
                               "stream_efficiency_average_over_steady": EFF_STREAM},
       "estimates": {"ratio_4090_over_5090_applied_to_moge3": RATIO_4090, "extra_gpu_share_over_vitl": EXTRA,
                     "attrs_rewrite_s": ATTRS_REWRITE_S, "writer_s": WRITER_S, "gpu_driver_cores_each": DRIVER_CORES},
       "gpu": gpu, "cpu_per_photo": cpu, "cores": cores, "cpu_bound_ceiling": ceiling, "io": io,
       "layouts": layouts, "free_GB_now": free_now, "word_scoring": words, "host_ram": ram}
json.dump(out, open(os.path.join(HERE, "projection.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
