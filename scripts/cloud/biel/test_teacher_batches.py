import hashlib
import json
import numpy as np
import pytest
from teacher_batches import checkpoint_batch,read_image
from test_pack_images import jpeg
from pack_images import decode


def test_teacher_checkpoint_resume_staleness_and_pixel_binding(tmp_path):
    data=jpeg(518,518);(tmp_path/'one.jpg').write_bytes(data);chw,w,h=decode(data)
    row=dict(observation_id='one',payload_archive='one.jpg',payload_offset=0,payload_size=len(data),
        jpeg_sha256=hashlib.sha256(data).hexdigest(),pixel_sha256=hashlib.sha256(chw.tobytes()).hexdigest(),
        stored_width=w,stored_height=h)
    class Engine:
        calls=0
        def batch(self,images,rows,check_hooks):
            self.calls+=1
            return [dict(observation_id='one',status='measured',camera={'missing':None},
                         depth=np.array([np.nan,2.],np.float32))]
    engine=Engine();out=tmp_path/'out';out.mkdir()
    first=checkpoint_batch(engine,tmp_path,[row],out,'binding')
    assert checkpoint_batch(engine,tmp_path,[row],out,'binding')==first and engine.calls==1
    with pytest.raises(ValueError,match='stale'):checkpoint_batch(engine,tmp_path,[row],out,'new binding')
    wrong=dict(row,pixel_sha256='0'*64)
    with pytest.raises(ValueError,match='pixel identity'):read_image(tmp_path,wrong)
    npz=next(out.glob('*.npz'));npz.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='corrupt'):checkpoint_batch(engine,tmp_path,[row],out,'binding')
