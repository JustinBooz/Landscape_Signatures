import json
from types import SimpleNamespace
import pytest
import extract_selected as E
from common import sha,save_json


def fixture(tmp_path,monkeypatch):
    images=tmp_path/'images';images.mkdir();(images/'images.parquet').write_bytes(b'metadata')
    save_json(images/'images.json',dict(status='image_payload_complete',selected_renditions=445563,files={'images.parquet':dict(bytes=8,sha256=sha(images/'images.parquet'))}))
    assets=tmp_path/'assets';assets.mkdir();(assets/'assets.json').write_text('{}')
    bench=tmp_path/'benchmark';(bench/'worker-0/round-0').mkdir(parents=True)
    save_json(bench/'worker-0/round-0/checkpoint.json',dict(status='teacher_batch_measured',rows=[{}]*768,bytes=76800))
    gate=bench/'summary.json';save_json(gate,dict(stable=True,parity_pass=True,workers_per_gpu=4,code={'version':1},input_assets_sha256=sha(assets/'assets.json'),steady_images_per_second=42))
    selection=tmp_path/'selection.json';save_json(selection,dict(ready_for_extraction=True,status='complete',best_workers_per_gpu=4,parity_gate=str(gate)))
    monkeypatch.setattr(E,'code_binding',lambda:{'version':1})
    monkeypatch.setattr(E.shutil,'disk_usage',lambda _:SimpleNamespace(free=1<<40))
    return SimpleNamespace(images=images,assets=assets,selection=selection,out=tmp_path/'production',max_seconds=16200),gate


def test_production_preflight_rejects_stale_or_incomplete_selection(tmp_path,monkeypatch):
    a,gate=fixture(tmp_path,monkeypatch)
    assert E.preflight(a)['selected_renditions']==445563
    d=json.loads(gate.read_text());d['code']={'version':2};save_json(gate,d)
    with pytest.raises(ValueError,match='stale'):E.preflight(a)


def test_production_preflight_storage_and_changed_input(tmp_path,monkeypatch):
    a,gate=fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(E.shutil,'disk_usage',lambda _:SimpleNamespace(free=1))
    with pytest.raises(ValueError,match='space'):E.preflight(a)
    (a.images/'images.parquet').write_bytes(b'changed!')
    with pytest.raises(ValueError,match='checksum'):E.preflight(a)
