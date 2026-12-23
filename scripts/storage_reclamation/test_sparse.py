"""Failure-oriented exact-transport fixtures; every mutation is in tmp_path."""
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import pytest
from .sparse import FlatBank, TransportError, container_template, dump, exact_source_file, restore, sha_file, verify

def fixture(tmp_path):
    source=tmp_path/'source';flat=tmp_path/'flat';cert=tmp_path/'cert'
    source.mkdir();flat.mkdir();(flat/'parts').mkdir()
    ptrs=[];ids=[];bits=[];norms=[];parts=[];offset=0
    for n in range(2):
        stem=f'cohort-{n:06d}';ptr=np.array([0,3,3,5]+[5]*61,dtype='<i8')
        ix=np.array([7,2,32767,0,7],dtype='<i2');v=np.array([0x3c00,0x8000,0x3555,0x0001,0x7bff],dtype='<u2').view('<f2')
        # Empty cells, unsorted IDs, negative-zero and subnormal fp16 bits.
        if n==1:ptr[:]=0;ix=ix[:0];v=v[:0]
        raw=io.BytesIO();np.savez(raw,shape=np.array([64,32768],'<i8'),indptr=ptr,indices=ix,data=v)
        path=source/f'{stem}.codes.npz'
        if n==0:
            # Preserve arbitrary ZIP metadata without relying on np.savez replay.
            with zipfile.ZipFile(io.BytesIO(raw.getvalue())) as src,zipfile.ZipFile(path,'w') as dst:
                dst.comment=b'original container comment'
                for name in src.namelist():
                    z=zipfile.ZipInfo(name,date_time=(2002,3,4,5,6,8));z.external_attr=0o600<<16;z.comment=b'member comment'
                    dst.writestr(z,src.read(name))
        else:path.write_bytes(raw.getvalue())
        np.save(source/f'{stem}.global_index.npy',np.array([n],'<i8'))
        np.save(source/f'{stem}.norms.npy',np.arange(64,dtype='<f2'))
        p=dict(stem=stem,row_start=n,row_end=n+1,token_start=n*64,token_end=(n+1)*64,nnz_start=offset,nnz_end=offset+len(ix),source_bytes=path.stat().st_size,source_mtime_ns=path.stat().st_mtime_ns)
        parts.append(p);ptrs.append(ptr[:-1]+offset);ids.append(ix.view('<u2'));bits.append(v.view('<u2'));norms.append(np.zeros(64,'<f4'))
        h=hashlib.sha256()
        for a in (ptrs[-1],ids[-1],bits[-1],norms[-1]):h.update(a.tobytes())
        dump(flat/'parts'/f'{stem}.json',{**{k:p[k] for k in ('token_start','token_end','nnz_start','nnz_end')},'source_sha256':sha_file(path),'output_sha256':h.hexdigest()})
        offset+=len(ix)
    np.save(flat/'indptr.npy',np.r_[np.concatenate(ptrs),np.int64(offset)])
    np.concatenate(ids).tofile(flat/'indices_uint16.mmap');np.concatenate(bits).tofile(flat/'values_uint16.mmap');np.save(flat/'token_l2.npy',np.concatenate(norms))
    dump(flat/'layout.json',dict(rows=2,tokens=128,nnz=offset,parts=parts))
    dump(flat/'complete.json',dict(complete=True,layout_sha256=sha_file(flat/'layout.json')))
    return source,flat,cert

def activate(cert):
    dump(cert/'ACTIVE.json',dict(active=True,complete_sha256=sha_file(cert/'COMPLETE.json')))

def test_full_verify_resume_and_exact_missing_access(tmp_path):
    source,flat,cert=fixture(tmp_path)
    verify(source,flat,cert,limit=1);assert not (cert/'COMPLETE.json').exists()
    verify(source,flat,cert);assert json.loads((cert/'COMPLETE.json').read_text())['shards']==2
    original=source/'cohort-000000.codes.npz';raw=original.read_bytes();original.unlink()
    with pytest.raises(FileNotFoundError):
        with exact_source_file(original,certificate=cert):pass
    activate(cert)
    with exact_source_file(original,certificate=cert) as p:
        assert p.read_bytes()==raw
        with np.load(p,allow_pickle=False) as z:
            assert z['indices'].tolist()==[7,2,32767,0,7]
            assert z['data'].view('<u2').tolist()==[0x3c00,0x8000,0x3555,1,0x7bff]
        cached=p
    assert not cached.exists() and not original.exists()
    assert (source/'cohort-000000.norms.npy').exists()
    with pytest.raises(TransportError):
        with exact_source_file(tmp_path/'wrong'/'cohort-000000.codes.npz',certificate=cert):pass

def test_restore_failure_does_not_publish_output(tmp_path):
    source,flat,cert=fixture(tmp_path);bank=FlatBank(flat);stem='cohort-000000';original=source/f'{stem}.codes.npz'
    template=container_template(original,bank,stem);dest=tmp_path/'restored.npz'
    with pytest.raises(TransportError):restore(bank,template,dest,'0'*64)
    assert not dest.exists() and not list(tmp_path.glob('restored.npz.*.partial'))
    restore(bank,template,dest,sha_file(original))
    with pytest.raises(TransportError):restore(bank,template,dest,sha_file(original))
    assert dest.read_bytes()==original.read_bytes()

def test_corrupt_canonical_or_certificate_refused(tmp_path):
    source,flat,cert=fixture(tmp_path);verify(source,flat,cert);activate(cert)
    original=source/'cohort-000000.codes.npz';original.unlink()
    with open(flat/'values_uint16.mmap','r+b') as f:f.write(b'\x02\x00')
    with pytest.raises(TransportError):
        with exact_source_file(original,certificate=cert):pass

def test_changed_source_refuses_resume(tmp_path):
    source,flat,cert=fixture(tmp_path);verify(source,flat,cert,limit=1)
    with open(source/'cohort-000000.codes.npz','ab') as f:f.write(b'x')
    with pytest.raises(TransportError):verify(source,flat,cert)

def test_wrong_identity_and_missing_norm_are_not_zero_filled(tmp_path):
    source,flat,cert=fixture(tmp_path)
    np.save(source/'cohort-000000.global_index.npy',np.array([99],'<i8'))
    with pytest.raises(TransportError):verify(source,flat,cert)
    np.save(source/'cohort-000000.global_index.npy',np.array([0],'<i8'))
    (source/'cohort-000000.norms.npy').unlink()
    with pytest.raises(FileNotFoundError):verify(source,flat,cert)

def test_member_schema_change_refused(tmp_path):
    source,flat,cert=fixture(tmp_path);bank=FlatBank(flat)
    bad=tmp_path/'bad.npz';np.savez(bad,wrong=np.array([1]))
    with pytest.raises(TransportError):container_template(bad,bank,'cohort-000000')

def test_legacy_helpers_and_exact_export(tmp_path):
    from .compat import load_npz, source_exists, source_record, source_sha, source_stems
    from .restore_sparse import export
    source,flat,cert=fixture(tmp_path);verify(source,flat,cert)
    original=source/'cohort-000000.codes.npz';raw=original.read_bytes();oldstat=original.stat()
    exported=tmp_path/'exported.npz';export('cohort-000000',exported,cert);assert exported.read_bytes()==raw
    original.unlink();assert not source_exists(original,certificate=cert)
    activate(cert)
    assert source_exists(original,certificate=cert)
    assert source_stems(source,certificate=cert)==['cohort-000000','cohort-000001']
    rec=source_record(original,certificate=cert)
    assert rec['bytes']==len(raw) and rec['mtime_ns']==oldstat.st_mtime_ns and rec['transport']=='exact_flat_csr_restore'
    assert source_sha(original,certificate=cert)==hashlib.sha256(raw).hexdigest()
    with load_npz(original,certificate=cert,allow_pickle=False) as z:
        assert z.files==['shape','indptr','indices','data']
        assert z['data'].view('<u2').tolist()==[0x3c00,0x8000,0x3555,1,0x7bff]
    assert not list((cert/'restore_cache').glob('reader-*'))
    assert source_stems(tmp_path/'unrelated',certificate=cert)==[]
