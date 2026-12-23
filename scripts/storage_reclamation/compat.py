"""Explicit legacy reader helpers, scoped only to a certified regional generation.

No global monkeypatching. Callers opt into these functions and retain their
scientific source hashes; physical migration has its own provenance record.
"""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import numpy as np
from .sparse import DEFAULT_CERT, TransportError, exact_source_file, require, sha_file

def _metadata(path, certificate=None):
    cert=Path(certificate or os.environ.get('LANDSCAPE_REGION_SPARSE_CERT',DEFAULT_CERT))
    active=json.loads((cert/'ACTIVE.json').read_text())
    require(active.get('active') is True and active.get('complete_sha256')==sha_file(cert/'COMPLETE.json'),'Transport is not activated')
    complete=json.loads((cert/'COMPLETE.json').read_text())
    require(complete.get('complete') is True and complete['contract_sha256']==sha_file(cert/'contract.json') and complete['manifest_sha256']==sha_file(cert/'manifest.json'),'Invalid complete certificate')
    contract=json.loads((cert/'contract.json').read_text())
    require(Path(path).resolve()==Path(contract['source']).resolve(),'Path is outside activated source generation')
    return cert,json.loads((cert/'manifest.json').read_text())

def source_exists(path, *, certificate=None):
    p=Path(path)
    if p.is_file():return True
    if not p.name.endswith('.codes.npz'):return False
    try:
        _,manifest=_metadata(p.parent,certificate)
        return p.name.removesuffix('.codes.npz') in manifest
    except (FileNotFoundError,TransportError):return False

def source_stems(directory, *, certificate=None):
    p=Path(directory);stems={x.name.removesuffix('.codes.npz') for x in p.glob('*.codes.npz')}
    try:
        _,manifest=_metadata(p,certificate);stems.update(manifest)
    except FileNotFoundError:pass
    except TransportError:
        # No activated certificate for an unrelated dictionary is not an error.
        # A known certificate belonging to this directory must not be bypassed.
        cert=Path(certificate or os.environ.get('LANDSCAPE_REGION_SPARSE_CERT',DEFAULT_CERT))
        if (cert/'contract.json').exists() and Path(json.loads((cert/'contract.json').read_text())['source']).resolve()==p.resolve():raise
    return sorted(stems)

def source_sha(path, *, certificate=None):
    """Fresh hash of actual original or exact restored bytes, never just a cached digest."""
    with exact_source_file(path,certificate=certificate) as physical:return sha_file(physical)

def source_record(path, *, certificate=None):
    """Original identity plus separate transport attestation, without pretending a file exists."""
    p=Path(path)
    if p.is_file():
        s=p.stat();return dict(path=str(p.resolve()),bytes=s.st_size,mtime_ns=s.st_mtime_ns,transport='original_file')
    cert,manifest=_metadata(p.parent,certificate);stem=p.name.removesuffix('.codes.npz')
    require(stem in manifest and p.name.endswith('.codes.npz'),'Uncertified source file')
    rp=cert/'parts'/f'{stem}.json';require(sha_file(rp)==manifest[stem]['receipt_sha256'],'Shard certificate changed')
    r=json.loads(rp.read_text())
    return dict(path=r['source_identity']['path'],bytes=r['source_identity']['bytes'],mtime_ns=r['source_identity']['mtime_ns'],
        transport='exact_flat_csr_restore',source_sha256=r['source_sha256'],certificate=str(cert),complete_sha256=sha_file(cert/'COMPLETE.json'))

class _RestoredNpz:
    def __init__(self,path,args,kwargs,certificate):
        self._stack=ExitStack()
        try:
            physical=self._stack.enter_context(exact_source_file(path,certificate=certificate))
            self._npz=self._stack.enter_context(np.load(physical,*args,**kwargs))
        except BaseException:self._stack.close();raise
    def __getitem__(self,key):return self._npz[key]
    def __iter__(self):return iter(self._npz)
    def __len__(self):return len(self._npz)
    def __contains__(self,key):return key in self._npz
    def __getattr__(self,key):return getattr(self._npz,key)
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def close(self):self._stack.close()
    def __del__(self):
        if '_stack' in self.__dict__:self._stack.close()

def load_npz(path,*args,certificate=None,**kwargs):
    """np.load-compatible handle with bounded restore lifetime; caller must close it."""
    if Path(path).is_file():return np.load(path,*args,**kwargs)
    require(not kwargs.get('allow_pickle',False),'Object arrays are not part of this transport')
    return _RestoredNpz(path,args,kwargs,certificate)
