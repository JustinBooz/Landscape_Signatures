import json
import pytest
from common import save_json
from full_handoff import file_entry,verify,check_files,safe_path


def test_complete_transfer_and_same_size_corruption(tmp_path):
    root=tmp_path/'kit';root.mkdir();(root/'worker.py').write_bytes(b'worker')
    components={};roots={}
    for name in ('images','teachers'):
        folder=tmp_path/name;folder.mkdir();roots[name]=folder
        (folder/'data.bin').write_bytes(b'payload')
        manifest=folder/'manifest.json'
        save_json(manifest,dict(status='complete',files={'data.bin':file_entry(folder/'data.bin')}))
        components[name]=dict(manifest='manifest.json',status='complete',**file_entry(manifest))
    save_json(root/'handoff.json',dict(status='full_input_handoff_sealed',components=components,
                                    files={'worker.py':file_entry(root/'worker.py')}))
    receipt=tmp_path/'verified.json'
    out=verify(root,roots['images'],roots['teachers'],receipt)
    assert out['status']=='transferred_input_bytes_verified' and out['production_extraction']=='not_armed'
    (roots['images']/'data.bin').write_bytes(b'changed')
    with pytest.raises(ValueError,match='checksum mismatch'):verify(root,roots['images'],roots['teachers'],receipt)
    assert json.loads(receipt.read_text())['status']=='verification_pending'
    (roots['images']/'manifest.json').write_text('{}')
    with pytest.raises(ValueError,match='manifest changed'):verify(root,roots['images'],roots['teachers'],receipt)


def test_manifest_paths_cannot_escape_or_hide_missing_files(tmp_path):
    root=tmp_path/'kit';root.mkdir();outside=tmp_path/'outside';outside.write_bytes(b'x')
    (root/'link').symlink_to(outside)
    for name in ('../outside','/outside','link',''):
        with pytest.raises(ValueError):safe_path(root,name)
    with pytest.raises(ValueError,match='missing'):check_files(root,{'absent':dict(bytes=1,sha256='x')})
