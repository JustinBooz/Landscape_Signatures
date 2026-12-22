"""Prefer admitted GPU factor storage even when overlap is already maximal."""
import hashlib
from pathlib import Path
import numpy as np
SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
def promote(LG,head,result):
 p=dict(result,bytes=dict(result['bytes']))
 if p['route']!='schwarz' or head.device.type!='cuda':return p
 b=p['bytes'];space=p['device_free']
 base=(b['C'] if p['c_mode']=='stored' else 0)+b['factors']+b['blocks']+b['iterates']+b['rows']+.15*space
 room=.85*space-base
 subs,_=LG.subdomains(head,p['schwarz_margin'],p['schwarz_b']);sizes=np.array([len(f) for f in subs]);size=int(4*(LG._bucket(sizes)**2).sum())
 if size<=room:
  p.update(schwarz_dtype='float32',schwarz_store=str(head.device),gpu_storage_admission=dict(code=SHA,room=room,bytes=size,margin_unchanged=True))
  p['bytes']['schwarz_factors']=size
 return p
