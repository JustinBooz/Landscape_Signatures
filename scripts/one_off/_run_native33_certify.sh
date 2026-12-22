#!/usr/bin/env bash
# Native 33x33 certification on cache shard 0 (Goal 12 stage 2, card 1): precision rule, pixel identity vs the city store, int8 fidelity.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
cd /home/jubooz/landscape_signatures && /home/jubooz/anaconda3/envs/dinotxt/bin/python -u graph_pipeline/attention_lane/native33/extract_native33.py --certify --shards 0:1 >> v2_data/logs/biel_native33.log 2>&1
