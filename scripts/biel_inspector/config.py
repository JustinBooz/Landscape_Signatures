"""Local, frozen Biel inspection configuration; no corpus test reads."""
from pathlib import Path
REPO=Path(__file__).resolve().parents[2]
ROOT=REPO/'v2_data/biel_inspector'
STATIC=REPO/'webapp_v2/biel-inspector'
FIT=REPO/'v2_data/biel_full_local_20261013_r2'
MODEL=FIT/'fit/full_model.pt'
MODEL_SHA='fcb413cecbf4c929a00a567ba0d6865435e10dd2b36573109c631bdf4004c622'
ASSETS=Path('/media/jubooz/Data_1/cloud_biel_full_20261005/teachers')
PYTHON=Path('/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python')
GPU='GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef'
MAX_FILES=12
MAX_BYTES=24*1024*1024
MAX_PIXELS=40_000_000
