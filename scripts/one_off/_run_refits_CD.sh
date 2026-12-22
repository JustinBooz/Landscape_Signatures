#!/usr/bin/env bash
# F49 (2026-10-02 01:05): the arm C and arm D drivers lacked --refit-heads. This driver adds the matched-exposure head refits post hoc:
# arm D (main + hold-outs) on card 1 once the expansion-row extraction has released it, then arm C (main + hold-outs) on card 0 once
# its own chain has ended, then the four-arm contrast is rerun (the common-target json is reused when present).
R=/home/jubooz/landscape_signatures; PM=$R/graph_pipeline/attention_lane/place_model; PMO=$R/graph_pipeline/outputs_v2_vitl/attention_lane/place_model
OUT=/media/jubooz/DISK_3/biel_native33; LOG=$R/v2_data/logs/biel_native33_armD.log; PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
ROOTDIR=$R/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929; ROWS=$OUT/matched_rows_30000.txt
A=$PMO/exp2_biel_armA_rows30000_20261001; B=$PMO/exp2_biel_cells11_region8_20260930; C=$PMO/exp2_biel_cells11_biel33_20260930; D=$PMO/exp2_biel_native33_biel33_20261001
TA=$PMO/tokens_scene_graph_cities_U8E8_20260929; TB=$PMO/tokens_native33_cells11_region8_20260930; TC=$PMO/tokens_native33_cells11_biel33_20260930; TD=$OUT/tokens_native_biel33
say(){ echo "[refits-CD $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=6 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ACCEPT="--accept-code-change F49_post-hoc_matched-exposure_refit_stage_(evaluation_code_only)"
# arm D on card 1 after the extraction (no extractor process and the card below 2 GB)
until ! pgrep -f extract_native33.py >/dev/null && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)" -lt 2000 ]; do sleep 120; done
say "card 1 free; arm D refits (main + hold-outs)"
( cd $PM && CUDA_VISIBLE_DEVICES=1 $PY -u -m eval2.run_experiment2 --root $ROOTDIR --tokens $TD --out $D --city biel --seed 20260930 --device cuda --population city --rows-file $ROWS --refit-only --holdouts apple,google,mapillary_expansion $ACCEPT >> "$LOG" 2>&1 ); say "arm D refits rc=$?"
# arm C after its chain
until ! systemctl --user is-active --quiet biel-armC6; do sleep 300; done
say "arm C chain ended; arm C refits (main + hold-outs) on card 0"
( cd $PM && CUDA_VISIBLE_DEVICES=0 $PY -u -m eval2.run_experiment2 --root $ROOTDIR --tokens $TC --out $C --city biel --seed 20260930 --device cuda --population city --rows-file $ROWS --refit-only --holdouts apple,google,mapillary_expansion $ACCEPT >> "$LOG" 2>&1 ); say "arm C refits rc=$?"
until [ -f $PMO/arm_contrast_ABCD_common_targets_20261001.json ]; do sleep 300; done
( cd $PM && CUDA_VISIBLE_DEVICES="" $PY -m eval2.arm_contrast --arm A=$A --arm B=$B --arm C=$C --arm D=$D --common $PMO/arm_contrast_ABCD_common_targets_20261001.json --out $R/v2/arm_contrast_ABCD_20261001 >> "$LOG" 2>&1 ); say "four-arm contrast rerun with refit margins rc=$?"
say "REFITS C+D DONE"
