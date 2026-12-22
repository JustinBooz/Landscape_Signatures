import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import numpy as np
import pandas as pd
from PIL import Image
import pytest
from pack_images import decode, pack_one, select_for_transfer,inspect_jpeg
from archive_index import stat_key


def jpeg(width,height,orientation=None):
    rng=np.random.default_rng(width+height)
    image=Image.fromarray(rng.integers(0,256,(height,width,3),dtype=np.uint8))
    stream=io.BytesIO();exif=Image.Exif()
    if orientation:exif[274]=orientation
    image.save(stream,format='JPEG',exif=exif)
    return stream.getvalue()


def test_decoder_exact_upstream_for_shapes_and_exif():
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts/archive_ingestion'))
    import extract_vitl_patch_stream as X
    for w,h in ((518,518),(120,321),(729,223),(800,600)):
        b=jpeg(w,h,6);got,gw,gh=decode(b)
        _,ref=X._decode((0,b))
        np.testing.assert_array_equal(got,ref);assert (gw,gh)==(w,h)


def test_native_exclusions_survive_merge_while_new_masks_remain_pending():
    candidates=pd.DataFrame(dict(generation=['native_corpus','native_corpus','acquisition'],
        metadata_admissible=[True,True,True],historical_mask_eligible=pd.array([True,False,None],dtype='boolean')))
    assert list(select_for_transfer(candidates).index)==[0,2]


def test_cached_native_teacher_reuse_requires_exact_pixels():
    b=jpeg(518,518)
    row=dict(observation_id='one',reference_pixel_sha256='0'*64)
    with pytest.raises(ValueError,match='verified native scene'):inspect_jpeg(row,b)
    row=dict(observation_id='one',reference_jpeg_sha256='0'*64)
    with pytest.raises(ValueError,match='original cache receipt'):inspect_jpeg(row,b)


def test_original_bytes_offsets_resume_and_corruption(tmp_path):
    p=tmp_path/'original.tar'; good=jpeg(120,100);bad=b'not a JPEG'
    with tarfile.open(p,'w') as tf:
        for name,b in (('good',good),('bad',bad)):
            i=tarfile.TarInfo(name);i.size=len(b);tf.addfile(i,io.BytesIO(b))
    with tarfile.open(p) as tf:
        rows=[dict(observation_id=hashlib.sha256(m.name.encode()).hexdigest(),verified_offset=m.offset_data,verified_size=m.size)
              for m in tf]
    out=tmp_path/'out'
    for name in ('images','pixel_checkpoints'):(out/name).mkdir(parents=True)
    stamp=stat_key(p);frame,receipt=pack_one(p,rows,out,'binding',stamp)
    assert receipt['decoded']==1 and len(frame)==2
    q=frame[frame.pixel_status.eq('decoded')].iloc[0]
    with open(out/q.payload_archive,'rb') as f:
        f.seek(int(q.payload_offset));assert f.read(int(q.payload_size))==good
    with tarfile.open(out/q.payload_archive) as tf:assert tf.extractfile(q.payload_member).read()==good
    second,_=pack_one(p,rows,out,'binding',stamp);pd.testing.assert_frame_equal(frame,second)
    with pytest.raises(ValueError,match='stale'):pack_one(p,rows,out,'changed',stamp)
    with open(out/q.payload_archive,'r+b') as f:f.seek(int(q.payload_offset));f.write(b'x')
    with pytest.raises(ValueError,match='corrupt'):pack_one(p,rows,out,'binding',stamp)
