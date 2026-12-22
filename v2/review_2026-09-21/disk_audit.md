# Disk audit — 2026-09-21 20:45 (read-only; 9 inventory agents + 9 adversarial reviewers; nothing touched)

Root: 65 GB free of 3.6 TB. Per-item evidence (readers with file:line, regeneration cost, reviewer verdict) is in the workflow journal `wf_5b720914-e90`. Before any tier is executed, each item gets a final consumer check at execution time.

## Tier 1 — delete: superseded or re-derivable, no reader found, checked by a second agent: 638 GB on root, 125 GB on other drives

| GB | item | drive | note |
|---|---|---|---|
| 104.9 | `graph_pipeline/outputs_v2_vitl/region_axes/gather/fit8_7b.npy` | / (root NVMe | Delete, but only while EXTERNAL_4/v2_patch_vitl/patch_sample_7b (98 GB) is kept, so any other audit group must not reclaim it. Record in results_1_audit / CAMPAIGN_STATUS that a cr |
| 62.3 | `graph_pipeline/outputs_v2_vitl/graph_snn_jaccard_k200_native1024.npz (+ .inputs.json)` | / (root NVMe | 62.33 GB verified. Readers are s06_leiden / leiden_parallel via graph_path_tag. The k=200 Leiden arm is recorded as oomd-killed and 'left MISSING (no gate consu |
| 59.8 | `/media/jubooz/EXTERNAL_4/caption_targeted_fd_atoms_images` | EXTERNAL_4 ( | Delete, keeping the audit's precaution: wait until seq-gpu0b writes a passing identity_check.json newer than extract_report.json. The copy is not a fallback even if the check fails |
| 59.7 | `v2/spatial/euler/out/dsm2_blocks` | / (root NVMe | Delete as proposed. Tell the user that the Euler scratch copy is purged (15-day purge, about 09-19), so after deletion the national DSM exists once, on DISK_2. Rebuilding means re- |
| 26.2 | `graph_pipeline/outputs_v2_vitl/region_axes/gather/fit8_raw.npy` | / (root NVMe | 26.21 GB verified. Only s35 gather writes it and derive reads it (:804, the raw-token sensitivity, done; the number is kept in derive_report.json). No other cod |
| 26.2 | `graph_pipeline/outputs_v2_vitl/region_axes/gather/fit8_aligned.centered.npy` | / (root NVMe | 26.21 GB verified. Only s35 derive reads it (:755-758). cmd_score reads fit8_aligned.cell_means.npy (kept). The s37 'raw/centered' loops read lattice8/<variant> |
| 26.1 | `graph_pipeline/outputs_synthetic_opdim4096/{blobs12,continuum1d,humpedcontinuum,rampcontinuum,bridged3,overlap` | / (root NVMe | keep-small-delete-large. Moving to Data_1 is optional if the user wants strict archiving, because regeneration takes about 13 h of CPU. |
| 23.9 | `graph_pipeline/outputs_v2_{7b,aim,vjepa2}/{neighbors,distances}_k{5,10,25}_native*.npy` | / (root NVMe |  |
| 23.3 | `/media/jubooz/DISK_1/v2_caption_stores/region_crops` | DISK_1 (NTFS |  |
| 18.2 | `/media/jubooz/DISK_1/v2_caption_stores/region_crops/frames_full/images` | /media/juboo | Delete only if the user wants DISK_1 space: it frees nothing on the full root disk. Keep sample.parquet, images_manifest.parquet, extract_report.json and identity_check.json. Run t |
| 17.8 | `graph_pipeline/outputs_synthetic_opdim4096_n500k/{blobs12,continuum1d}` | / (root NVMe | keep-small-delete-large. Moving to Data_1 is reasonable if the user wants strict archiving, because regeneration is about 9 h of CPU and sparse HDBSCAN on CPU is unreliable at n=50 |
| 17.0 | `graph_pipeline/outputs_v2_vitl/pca_256.mmap (+ pca_256_model.pkl, pca_256_shape.json)` | / (root NVMe | 16.97 GB verified. It is reached only through config.pca_path / reduced_embeddings_path when REDUCTION_TAG=pca*; every ViT-L chain runs native1024. The trio hav |
| 16.2 | `graph_pipeline/outputs_synthetic_opdim512 (10 datasets)` | / (root NVMe | The size is confirmed at 16.153 GB. The only readers are backfill_battery_sentinels.py (one-off, small files) and harvest(). This interim arm is superseded by D |
| 16.0 | `v2_data/shadow_lineages/graph_pipeline/outputs_v2_7b/local_axes/_cache + local_axes_FD/_cache` | / (root NVMe |  |
| 15.5 | `graph_pipeline/outputs_synthetic/{bridged3,continuum1d,humpedcontinuum,rampcontinuum,idim6,idim14,idim6dup,ove` | / (root NVMe | keep-small-delete-large, but only after an explicit user go. The 08-25 campaign log puts outputs_synthetic inside the registered post-validation v1 purge. DECISIONS 2026-07-18 says |
| 14.9 | `graph_pipeline/outputs_synthetic/b6{an,ua,um}_s{18,30,55}` | / (root NVMe | The byte total is confirmed at 14.880 GB. The file count is 144, not 126, which does not matter. The only reader is harvest(), which reads small files. The only |
| 14.9 | `bidirectional_model/checkpoints/*/step_*.pt (74 files; keep phase3_scaled/step_0005000.pt)` | / (root NVMe |  |
| 14.6 | `/media/jubooz/DISK_3/caption_targeted_regional_atoms_images` | DISK_3 (exFA | Delete, as the audit says: single-threaded, with no other writer on DISK_3 (exFAT unindexed directory, F27 class). Tell the user so the regional_atoms/images symlink can be removed |
| 14.1 | `v2/spatial/euler/out/euler_identity` | / (root NVMe | Delete as proposed. One note: the 5 swissSURFACE3D 2018 Rorschach LAZ here are the only non-empty local copies, because pilot/data/2757-1260/surface3d holds 0-byte stubs for them.  |
| 13.7 | `graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s{0,1,2}_e{5,10,20,40} (12 fit-budget sweep` | / (root NVMe |  |
| 11.3 | `training_data_v2_7b/<stem>.patchfull256.pt + .patchfull256.rows.json (96 + 96; Layer B) + VOID_2026-08-02_patc` | / (root NVMe |  |
| 10.7 | `graph_pipeline/outputs_v2_vitl/regional_atoms/s39c_checkpoint/ (acc.npz, progress.json)` | / (root NVMe |  |
| 10.4 | `graph_pipeline/outputs_synthetic/drowned_t{025,050,100,200,400,800}` | / (root NVMe | keep-small-delete-large, with a regeneration caveat. The claim that it regenerates deterministically is conditional. gen_drowned (synthetic_validation.py:290-300) reads graph_pipel |
| 10.3 | `graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m{16384,32768}_k{32,64}_s{0,1,2} (12 registered 2-epoc` | / (root NVMe |  |
| 9.5 | `v2/spatial/euler/out/cantonal/ag_lidar2024/_municipalities/Aarau/_download.zip.part` | / (root NVMe | Delete. Keep provenance.json.deferred and provenance.json.failed.prev. |
| 8.6 | `graph_pipeline/outputs_v2_vitl/interrogation/sae_native1024_m32768_k64_* (untagged pre-convergence ViT-L scene` | / (root NVMe |  |
| 7.5 | `graph_pipeline/outputs_v2_aim/interrogation/sae_native4096_m32768_k64_seed{1,2}_{ckpt.pt,atoms.npy}` | / (root NVMe | Delete, but coordinate with whichever audit covers the conv-named AIM seed copies, so that both copies are not deleted. |
| 6.8 | `/media/jubooz/DISK_1/v2_caption_stores/region_crops/images` | /media/juboo | Delete, keeping captions/ (0.84 GB), terms/ (with HOLD_S37C_TERMS), sample*.parquet, frames.parquet, images_manifest.parquet, crop_check.json, identity_check.json and qc_montages/. |
| 6.7 | `graph_pipeline/outputs_synthetic/seqprobe_7b` | / (root NVMe | The size is confirmed at 6.654 GB. It is referenced only by its own builder, _run_seqprobe_s07g.sh, plus comments in v2_dedup, and no unit is running it. RESULT |
| 6.6 | `graph_pipeline/outputs_v2_vitl/region_axes/gather/fit8_aligned_p256.npy (+ .meta.npz)` | / (root NVMe | 6.56 GB verified. The only reader is the p256() cache in s35 crosscheck (:855-872), which rebuilds it from fit8_aligned.npy (kept) if it is missing. No doc cite |
| 6.2 | `graph_pipeline/outputs_v2_vitl/interrogation/sae_native1024_m32768_k64_codes.npz` | / (root NVMe | Delete, but rewrite RESULTS §4c to the converged match in the same change, following the delete-superseded policy. |
| 6.2 | `graph_pipeline/outputs_{v2_7b/variety_field/native4096,v2_aim/variety_field/native4096,v2_vjepa2/variety_field` | / (root NVMe |  |
| 5.9 | `graph_pipeline/outputs_v2_7b/interrogation/sae_native4096_m131072_k64_codes.npz` | / (root NVMe | 5.948 GB, verified. The only pointer to it is the 'codes' key in the anchor summary, and no code reads that key (grep for summary['codes'] and get('codes') find |
| 5.5 | `graph_pipeline/outputs_v2_vitl/regional_atoms/pool_parts/ (2,028 per-shard .npz)` | / (root NVMe |  |
| 5.5 | `graph_pipeline/outputs_v2_vitl/region_sae_PARTIAL_DRYRUN + region_axes_PARTIAL_DRYRUN + region_terms_PARTIAL_D` | / (root NVMe | du gives 3,790 + 1,474 + 19 MiB = 5.54 GB, matching the audit. They are reached only when S35/S36/S37_ALLOW_PARTIAL=1. The only setter is scripts/one_off/_s36_d |
| 5.5 | `graph_pipeline/outputs_synthetic_opdim4096/{dedupcert_blobs,dedupcert_continuum,dedupcert_blobs_deduped,dedupc` | / (root NVMe | keep-small-delete-large. One caveat: the deduped arms regenerate through the live v2_dedup selector and exporter (synthetic_validation.py:498-547). If that code has changed since 0 |
| 5.4 | `graph_pipeline/outputs_v2_7b/env_axes/_cache/fit8_frame_term_profile_42d4ae94d68d.f16.npy` | / (root NVMe |  |
| 5.0 | `graph_pipeline/outputs_synthetic_opdim4096_n500k/bridged3` | / (root NVMe | Confirmed: 5.009 GB in 12 files. The folder holds only an mmap, partial k50/k100 kNN, a manifest, labels, truth, logs and reports; there is no steps_done.json a |
| 4.9 | `graph_pipeline/outputs_v2_vitl/region_axes/gather/fit4_{7b,aim,vjepa2}.centered.npy` | / (root NVMe | 3 x 1.638 GB = 4.915 GB verified. Readers: s35 derive (:755, done) and _repro_s35_assert.py (a finished one-off). s36 view_path (:403) reads only the non-center |
| 4.6 | `graph_pipeline/outputs_v2_7b/env_axes/_cache/fit8_frame_term_profile_00cc6c554fca.f16.npy` | / (root NVMe |  |
| 3.2 | `graph_pipeline/outputs_v2_aim/interrogation/sae_native4096conv_m32768_k64_seed1_{ckpt.pt,summary_e5.json}` | / (root NVMe | Delete now; no need to wait for the AIM unit, which is already stopped. Do not touch the AIM seed-0 conv files. |
| 3.2 | `graph_pipeline/outputs_v2_aim/interrogation/sae_native4096conv_m32768_k64_seed2_{ckpt.pt,summary_e5.json}` | / (root NVMe | Delete now; the timing caveat no longer applies. |
| 3.2 | `graph_pipeline/outputs_v2_7b/interrogation/sae_native4096_m{16384_k32,16384_k64,32768_k32}{,_seed1,_seed2}_ato` | / (root NVMe | 3.221 GB, verified. They are W_dec copies of the ckpts being moved, and nothing loads them. |
| 3.2 | `graph_pipeline/outputs_v2_aim/interrogation/sae_native4096_m{16384_k32,16384_k64,32768_k32}{,_seed1,_seed2}_at` | / (root NVMe | 3.221 GB, verified. They are W_dec copies of the moved ckpts, with no reader. |
| 3.1 | `graph_pipeline/outputs_v2_vjepa2/interrogation/sae_native1664_m32768_k64_seed{1,2}_{ckpt.pt,atoms.npy}` | / (root NVMe | Delete. Keep the conv-side seed2 copy (one side only). |
| 2.5 | `v2/spatial/euler/out/rasters_region + raw_rasters` | / (root NVMe | Delete. |
| 2.3 | `v2_data/caption_campaign/targeted/fd_lineages/images` | / (root NVMe | Delete images/ only. Keep captions/, caption_terms_cache.parquet(.provenance.json), frames.parquet, sample.parquet, images_manifest.parquet, identity_check.json and TARGETED_CAPTIO |
| 2.1 | `graph_pipeline/outputs_v2_7b/interrogation/sae_native4096_m131072_k64_atoms.npy` | / (root NVMe | 2.147 GB, verified. It is written by iio.save_tag_matrix, and no load_tag_matrix or other reader exists. It is a copy of the ckpt's W_dec. |
| 1.9 | `graph_pipeline/outputs_v2_vitl/interrogation/sae_native1024_m32768_k64_seed{1,2}_{ckpt.pt,atoms.npy}` | / (root NVMe | 1.880 GB, verified. Conv seeds 1 and 2 are COOLED (09-21 02:26 and 06:47), and the ViT-L conv chain (fit plus 7B match) is complete, so the prereg §2 clause no  |
| 1.9 | `graph_pipeline/outputs_v2_7b/manifest.parquet.pre_subset` | / (root NVMe |  |
| 1.6 | `/media/jubooz/DISK_2/{pip_cache,conda_pkgs}` | DISK_2 (ext4 | Delete via tools, not rm. Run 'PIP_CACHE_DIR=/media/jubooz/DISK_2/pip_cache pip cache purge' and 'CONDA_PKGS_DIRS=/media/jubooz/DISK_2/conda_pkgs conda clean --all'. Without the en |
| 1.5 | `graph_pipeline/outputs_v2_vjepa2/interrogation/sae_native1664conv_m32768_k64_seed1_{ckpt.pt,atoms.npy,summary.` | / (root NVMe | Sizes check out (1,309,042,763 + 218,103,936 B = 1.53 GB). sae-scene-conv-vjepa2 is inactive and no driver restarts it: seq-gpu0b has no SAE references, and the |
| 1.5 | `v2/spatial/euler/out/cantonal/ne_lidar2022` | / (root NVMe | Delete. Keep cantonal/ne_lidar2022_catalog.json. |
| 1.3 | `graph_pipeline/outputs_v2_vjepa2/interrogation/sae_native1664conv_m32768_k64_seed2_{ckpt.pt,summary_e5.json}` | / (root NVMe | cmp -s confirms it is IDENTICAL to the untagged Aug 25 sae_native1664_m32768_k64_seed2_ckpt.pt (1.31 GB). The unit is stopped and nothing reads it. |
| 1.3 | `graph_pipeline/outputs_v2_vjepa2/interrogation/sae_native1664_m{16384_k32,16384_k64,32768_k32}{,_seed1,_seed2}` | / (root NVMe | 1.309 GB, verified. They are W_dec copies with no reader. |
| 0.5 | `graph_pipeline/outputs_synthetic_opdim4096_k50cert/{blobs12,bridged3,continuum1d,humpedcontinuum,rampcontinuum` | / (root NVMe | Confirmed: 0.450 GB of real files (neighbors_k50 and distances_k50). The embeddings, manifest, truth and true_labels files are symlinks into opdim4096. The resu |
| 0.3 | `/media/jubooz/DISK_1/v2_patch_vitl/region_sae_codes_PARTIAL_DRYRUN` | DISK_1 (NTFS | Delete. Correction: the root side is not only a link. region_sae_PARTIAL_DRYRUN on root holds six config directories of real files (ckpt.pt 0.8 GB, params.pt, fit_codes and so on,  |

## Tier 2 — move to another drive (reversible; symlinks where code has fixed paths): 1,043 GB on root, 98 GB on other drives

| GB | item | drive | note |
|---|---|---|---|
| 136.3 | `training_data_v2_7b/<stem>.patch16x256.pt + .patch16x256.rows.json (2,028 + 2,028; Layer A)` | / (root NVMe |  |
| 136.3 | `training_data_v2_aim/<stem>.patch16x256.pt + .patch16x256.rows.json (2,028 + 2,028; Layer A)` | / (root NVMe |  |
| 136.3 | `training_data_v2_vjepa2/<stem>.patch16x256.pt + .patch16x256.rows.json (2,028 + 2,028; Layer A)` | / (root NVMe |  |
| 97.7 | `/media/jubooz/EXTERNAL_4/v2_patch_vitl/patch_sample_7b` | EXTERNAL_4 ( | Move, and leave a symlink at the old path or rewrite the index, then update RESULTS §7 line 337. Do not silently rely on the index. certify_patch_stream._sample_7b_files() drops st |
| 97.3 | `v2/spatial/euler/out/cantonal/ag_lidar2024 (the 225 <tx>-<ty> tile dirs; excludes _municipalities)` | / (root NVMe |  |
| 92.4 | `geodata/LABES/labes_neu_14_staedtischesgruen/LABES_NEU_14_GIS` | / (root NVMe | Move as proposed. A future labes_inventory.py run would list NEU_14 without its GIS, which is cosmetic. |
| 67.9 | `graph_pipeline/outputs_v2_vitl/cls_gather/global_by_7b_row.f16.mmap (+ present_global.npy, gather_report_globa` | / (root NVMe |  |
| 52.6 | `graph_pipeline/outputs_v2_vitl/graph_snn_jaccard_k100_native1024.npz, graph_snn_jaccard_k50_native1024.npz, gr` | / (root NVMe | Move to /media/jubooz/DISK_1, not Data_1 (see the 2026-09-21 exFAT ruling), using rsync -a so the mtimes are preserved. s05/s06 check a name/size/mtime fingerprint and raise on a m |
| 39.8 | `graph_pipeline/outputs_v2_vitl/neighbors_k200_native1024.npy + distances_k200_native1024.npy` | / (root NVMe | Move to DISK_1 with rsync -a and symlinks, in the same pass as the smaller-k arrays (which should also be moved, not deleted; see that check). Not Data_1 exFAT. |
| 37.8 | `graph_pipeline/outputs_v2_vitl/neighbors_k{5,10,25,50,100}_native1024.npy + distances_k{5,10,25,50,100}_native` | / (root NVMe | Move them together with the k200 pair to /media/jubooz/DISK_1 using rsync -a (preserves mtime, so the fingerprints stay valid) and leave symlinks, following the relocate_cold_artif |
| 33.7 | `geodata/SWISSBUILDINGS3D_3_0.gdb` | / (root NVMe | Move as proposed. |
| 25.9 | `v2/spatial/pilot/data (the real subdirs 2500-1117, 2611-1266, 2623-1096, 2719-1081, 2757-1260, 2817-1186, alti` | / (root NVMe |  |
| 19.3 | `graph_pipeline/outputs_v2_7b/interrogation/sae_native4096_m{16384_k32,16384_k64,32768_k32}{,_seed1,_seed2}_ckp` | / (root NVMe | 19.330 GB, verified. Only the archived _run_sae_grid.sh names these stems, and it skips on the summary. They are not resume sources for any conv run. Moving fol |
| 19.3 | `graph_pipeline/outputs_v2_aim/interrogation/sae_native4096_m{16384_k32,16384_k64,32768_k32}{,_seed1,_seed2}_ck` | / (root NVMe | 19.330 GB, verified. There is no reader, and a centred refit would not resume from them. |
| 16.2 | `v2/spatial/pilot/out/rasters and rasters_<tile> (7 dirs)` | / (root NVMe | MOVE instead of delete. The root reclaim is the same 16.18 GB. Move all 7 dirs to /media/jubooz/Data_1/v2_spatial/pilot_out_rasters/<dir> next to pilot/data, with symlinks back (th |
| 15.5 | `graph_pipeline/outputs_v2_7b/local_axes/_cache` | / (root NVMe |  |
| 12.9 | `graph_pipeline/outputs_v2_7b/interrogation/sae_native4096_m131072_k64_ckpt.pt` | / (root NVMe | Move as proposed. /media/jubooz/Data_1/landscape_archive does not exist yet and must be created. Data_1 is exFAT with 844 GiB free, which is fine for about 40 large files. |
| 9.2 | `graph_pipeline/outputs_v2_{7b,aim,vjepa2}/hdbscan_{mst,sl}_native*_k*_ms*.npy` | / (root NVMe |  |
| 9.0 | `graph_pipeline/outputs_v2_aim/interrogation/sae_native4096_m32768_k64_{ckpt.pt,codes.npz,atoms.npy}` | / (root NVMe | Move as proposed, and point the RESULTS §4 provenance for the AIM matches at the archive path. |
| 8.0 | `graph_pipeline/outputs_v2_7b/local_axes_FD/_cache` | / (root NVMe |  |
| 7.9 | `graph_pipeline/outputs_v2_vjepa2/interrogation/sae_native1664_m{16384_k32,16384_k64,32768_k32}{,_seed1,_seed2}` | / (root NVMe | 7.854 GB, verified. No reader. |
| 7.5 | `graph_pipeline/outputs_v2_7b/interrogation/sae_native4096_m32768_k64_seed{1,2}_{ckpt.pt,atoms.npy}` | / (root NVMe | Move to /media/jubooz/Data_1/landscape_archive/sae_scene_preconvergence_2026-08/outputs_v2_7b/interrogation/ instead of deleting. That frees the same 7.517 GB on root. Delete later |
| 7.4 | `graph_pipeline/outputs_v2_vjepa2/interrogation/sae_native1664_m32768_k64_{ckpt.pt,codes.npz,atoms.npy}` | / (root NVMe | Move as proposed. |
| 6.8 | `data` | / (root NVMe | Move to /media/jubooz/Data_1. It is not regenerable, so do not delete it without the user's confirmation. |
| 6.6 | `graph_pipeline/outputs_synthetic/m1_flickr_block + m1_street_block` | / (root NVMe | Move as proposed. Data_1 is exFAT (df -T). That is acceptable here: only 32 files, each at most 2.5 GB, and exFAT has no 4 GiB file limit. The target /media/jubooz/Data_1/landscape |
| 6.4 | `graph_pipeline/outputs_v2_{7b,aim}/geodesics/native4096/geo_probe_rows.npy + outputs_v2_vjepa2/geodesics/nativ` | / (root NVMe |  |
| 5.8 | `geodata/ch (buildings.geojson 2.66, data.sqlite 1.70, entrances.geojson 0.69, eingang_entree_entrata.csv 0.43,` | / (root NVMe |  |
| 4.1 | `graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_random` | / (root NVMe | Move to /media/jubooz/DISK_1, not Data_1, using rsync -a and a directory symlink. The user's 2026-09-21 10:10 ruling ('avoid getting stuck on the exfat drive again'; DECISIONS head |
| 3.9 | `geodata/LABES/labes_neu_12_landwirtschaftliche_intensitaet/LABES_NEU_12_GIS` | / (root NVMe | Move as proposed. |
| 3.8 | `graph_pipeline/outputs_v2_7b/interrogation/sae_native4096_m32768_k64_{ckpt.pt,atoms.npy}` | / (root NVMe | Move, with the user's explicit OK citing prereg §2. The atoms file (0.537 GB) is a W_dec copy and could be dropped instead of archived. |
| 3.4 | `models/weights/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth` | / (root NVMe | Move to /media/jubooz/DISK_2 and leave a symlink at the old path, as proposed. |
| 3.2 | `graph_pipeline/outputs_v2_7b/interrogation/sae_native4096conv_m32768_k64_seed1_ckpt.pt` | / (root NVMe | Move to /media/jubooz/Data_1 (exFAT; fine for a few large files). Copy, verify with cmp, then remove the root copy. Record the archive path in v2/CAMPAIGN_STATUS.md so a later seed |
| 3.2 | `graph_pipeline/outputs_v2_7b/interrogation/sae_native4096conv_m32768_k64_seed2_ckpt.pt` | / (root NVMe | Move to Data_1 with a cmp check before removing the original, and record the new location in CAMPAIGN_STATUS. |
| 2.5 | `v2_data/flickr/photos.jsonl` | / (root NVMe | Move to Data_1; do not delete. Note the new location beside the design-doc citation. |
| 1.4 | `v2_data/caption_campaign/images_VOID_F16` | / (root NVMe | Pack the directory into a single tar (the images are already compressed JPEGs) and write it to Data_1. Check that the member count is 12,543 and that the checksums match before rem |
| 1.4 | `v2/spatial/pilot/out/records_main` | / (root NVMe | Move as proposed, together with the pilot data. |
| 0.9 | `graph_pipeline/outputs_v2_vitl/interrogation/sae_native1024_m32768_k64_{ckpt.pt,atoms.npy}` | / (root NVMe | 0.940 GB, verified. The conv ViT-L fit is COOLED, the copy step cannot fire, and there is no reader. |
| 0.8 | `graph_pipeline/outputs_v2_vitl/interrogation/sae_native1024conv_m32768_k64_seed1_ckpt.pt` | / (root NVMe | Move to Data_1 with a cmp check. Given the small size, keeping it in place is also acceptable. |
| 0.8 | `graph_pipeline/outputs_v2_vitl/interrogation/sae_native1024conv_m32768_k64_seed2_ckpt.pt` | / (root NVMe | Move to Data_1 with a cmp check, or keep it in place (small). |

## Tier 3 — your decision: 400 GB on root, 947 GB on other drives

| GB | item | drive | note |
|---|---|---|---|
| 733.2 | `/media/jubooz/EXTERNAL_4/v2_offload/flickr (native, 1,780 tars)` | EXTERNAL_4 ( |  |
| 166.0 | `/media/jubooz/DISK_1/v2_patch_vitl/region_scores` | DISK_1 (NTFS |  |
| 136.4 | `training_data_v2_7b/<stem>.pt (2,028 pooled shards, excluding *.patch16x256.pt / *.patchfull256.pt)` | / (root NVMe |  |
| 136.4 | `training_data_v2_aim/<stem>.pt (2,028 pooled shards, excluding *.patch16x256.pt)` | / (root NVMe |  |
| 55.8 | `training_data_v2_vjepa2/<stem>.pt (2,028 pooled shards, excluding *.patch16x256.pt)` | / (root NVMe |  |
| 48.1 | `/media/jubooz/DISK_2/hf_cache/hub/models--google--gemma-4-26B-A4B-it` | DISK_2 (ext4 | needs-user. Deleting it means an approximately 52 GB re-download if 26B captioning ever returns. |
| 34.0 | `graph_pipeline/outputs_v2_vitl/cls_gather/cls_raw_by_7b_row.f16.mmap (+ present.npy, gather_report.json)` | / (root NVMe | needs-user as proposed. If the user does not approve the s38 repoint, move it to DISK_1 with rsync -a and a symlink, never to exFAT. |
| 20.9 | `graph_pipeline/outputs_v2_7b/regional_atoms_P/fields` | / (root NVMe |  |
| 13.8 | `.git/objects/pack/pack-{159705a6,1bf53e09,288f129c}*.pack (three packs dated 2026-06-03)` | / (root NVMe |  |
| 2.5 | `graph_pipeline/outputs_v2_7b/localizability_per_image_fix.parquet` | / (root NVMe |  |

