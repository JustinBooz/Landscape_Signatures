"""Cheap geometry and identity fixtures; no source PBF or visual outcomes read."""
import sqlite3
import json
import os
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import bodily_connection_source_audit as audit
from pyproj import Transformer
from shapely.geometry import box, mapping

from bodily_connection_source_audit import SOURCE_ORDER, WayAudit, connect_db, control_indices, exact_distance, nearest


def test_isolated_stage_path_requires_source_named_registered_child(tmp_path, monkeypatch):
    out=tmp_path/'evidence';out.mkdir()
    bulk=tmp_path/'bulk';bulk.mkdir()
    (out/'registration.json').write_text(json.dumps({'bulk_dir':str(bulk),'source_binding':{}}))
    monkeypatch.setattr(audit,'source_binding',lambda:{})
    with pytest.raises(RuntimeError,match='source-named child'):
        audit.stream(out,'germany',stage_bulk=tmp_path/'unrelated'/'germany_stage')
    with pytest.raises(RuntimeError,match='source-named child'):
        audit.stream(out,'germany',stage_bulk=bulk/'france_stage')
    selected=bulk/'germany_stage'
    def inspect_db(path):
        assert path==selected/'geometry.sqlite'
        raise ValueError('fixture reached isolated database')
    monkeypatch.setattr(audit,'connect_db',inspect_db)
    with pytest.raises(ValueError,match='fixture reached isolated database'):
        audit.stream(out,'germany',stage_bulk=selected)
    assert selected.is_dir()


class Tags(list):
    def __contains__(self, key):
        return any(t.k == key for t in self)


def fake_way(way_id, version, points_lv95, tags):
    tr = Transformer.from_crs(2056, 4326, always_xy=True)
    refs = []
    for i, (x, y) in enumerate(points_lv95):
        lon, lat = tr.transform(x, y)
        loc = SimpleNamespace(valid=lambda: True)
        refs.append(SimpleNamespace(ref=1000+i, lon=lon, lat=lat, location=loc))
    return SimpleNamespace(id=way_id, version=version, nodes=refs,
                           tags=Tags(SimpleNamespace(k=k, v=v) for k,v in tags.items()))


def test_segment_crosses_polygon_with_both_endpoints_outside(tmp_path):
    db = connect_db(tmp_path/'fixture.sqlite')
    polygon = box(2600000,1200000,2600100,1200100)
    way = fake_way(71, 2, [(2599900,1200050),(2600200,1200050)],
                   {'highway':'motorway','foot':'no','bridge':'yes','layer':'1'})
    handler = WayAudit(db,polygon,'fixture',1)
    handler.way(way)
    assert handler.stats['crossings_both_endpoints_outside'] == 1
    assert handler.stats['unique_segments_audit'] == 1
    assert handler.used_nodes == {1000,1001}
    seg = db.execute('SELECT * FROM segments').fetchone()
    distance, fraction = exact_distance(2600050,1200060,seg)
    assert distance == pytest.approx(10,abs=.01)
    assert fraction == pytest.approx(.5,abs=.01)
    assert db.execute('SELECT tags_json FROM ways WHERE id=71').fetchone()[0].find('motorway') >= 0


def test_duplicate_way_identity_and_conflict(tmp_path):
    db = connect_db(tmp_path/'fixture.sqlite')
    poly = box(2600000,1200000,2600100,1200100)
    args = (73,3,[(2599900,1200050),(2600200,1200050),(2600300,1200050)],{'highway':'path'})
    a = WayAudit(db,poly,'a',1);a.way(fake_way(*args))
    assert a.used_nodes == {1000,1001,1002}  # whole selected way, including outside tail
    b = WayAudit(db,poly,'b',2);b.way(fake_way(*args))
    assert b.stats['duplicate_identical_ways'] == 1
    assert b.used_nodes == {1000,1001,1002}
    assert db.execute('SELECT COUNT(*) FROM segments').fetchone()[0] == 1
    assert db.execute('SELECT source_mask FROM ways WHERE id=73').fetchone()[0] == 3
    with pytest.raises(RuntimeError,match='conflicting OSM way'):
        b.way(fake_way(73,4,args[2],args[3]))


def test_control_rule_has_strata_and_exact_limit():
    status=np.ones(10000,dtype=np.uint8)
    source=np.zeros(10000,dtype=np.int8);source[5000:]=1
    e=np.full(10000,2600000.);e[7500:]=2620000.
    n=np.full(10000,1200000.)
    selected=control_indices(status,source,e,n,1000)
    assert len(selected)==1000 and len(set(selected))==1000
    assert {0,5000,7500}.issubset(set(selected))


def test_nearest_labels_certainty_and_outside_controls(tmp_path):
    out=tmp_path/'evidence';out.mkdir()
    bulk=tmp_path/'bulk';bulk.mkdir()
    (out/'registration.json').write_text(json.dumps({'bulk_dir':str(bulk)}))
    (out/'resource_baseline.json').write_text(json.dumps({'disk1_free_bytes':os.statvfs(bulk).f_bavail*os.statvfs(bulk).f_frsize}))
    (out/'audit_polygon_lv95.geojson').write_text(json.dumps({'geometry':mapping(box(0,0,100,100))}))
    (out/'unsupported_cells.json').write_text(json.dumps({'cells':[[0,0]]}))
    columns={'capture_id':[1,2,3],'e':[55.,150.,5.],'n':[55.,50.,5.],
             'status':[4,1,1],'source_code':[0,0,0],'cell_e':[0,0,0],'cell_n':[0,0,0]}
    pq.write_table(pa.Table.from_pydict(columns),out/'capture_audit_population.parquet')
    db=connect_db(bulk/'geometry.sqlite')
    db.execute('INSERT INTO segments(way_id,seq,u,v,x0,y0,x1,y1,length_m) VALUES (?,?,?,?,?,?,?,?,?)',
               (7,0,101,102,50.,50.,60.,50.,10.))
    sid=db.execute('SELECT id FROM segments').fetchone()[0]
    db.execute('INSERT INTO segment_bounds VALUES (?,?,?,?,?)',(sid,50.,60.,50.,50.))
    for source in SOURCE_ORDER:
        db.execute('INSERT INTO source_progress VALUES (?,?,?,?)',(source,1,1,'{}'))
    db.commit()
    report=nearest(out)
    saved=pq.read_table(out/'nearest.parquet').to_pydict()
    assert saved['support']==['certified_source_nearest','control_outside_audit_region','uncertified_audit_boundary']
    assert saved['nearest_m'][0]==pytest.approx(5)
    assert saved['nearest_m'][1] is None
    assert report['independent_distance_validation']['sample']==1
