"""Restore checksum-bound derived masks; never alter a canonical input."""
import os,sys,time,shutil
import numpy as np
import national_image_structure_20261014 as c
o=c.OUT;sys.stdout=(o/'integrity_repair.log').open('a',buffering=1);sys.stderr=sys.stdout
started=time.monotonic();q=np.load(o/'thresholds.npy');archive=o/'integrity_incident';archive.mkdir(exist_ok=True);repairs=[];verified=0;affected=set()
for t in c.read(o/'TILES.json'):
    rec=c.read(o/'bits'/f'{t["tile"]:05d}.json')
    for tail,entry in enumerate(rec['artifacts']):
        p=o/'bits'/f'{t["tile"]:05d}_t{tail}.npy';observed=c.file_sha(p)
        if observed!=entry['sha256']:
            raw=o/'tiles'/f'{t["tile"]:05d}.npy';assert c.file_sha(raw)==t['sha256']
            x=np.ascontiguousarray(np.load(raw).T,dtype=np.float32);b=np.zeros((c.M,(x.shape[1]+63)//64),np.uint64)
            for a in range(0,c.D,32):
                end=min(a+32,c.D);v=x[a:end]
                b[2*a:2*end:2]=c.packed(v<=q[tail,0,a:end,None]);b[2*a+1:2*end:2]=c.packed(v>=q[tail,1,a:end,None])
            temp=p.with_name(p.stem+'.repaired.npy');c.save_array(temp,b)
            assert c.file_sha(temp)==entry['sha256'], 'Rebuild must reproduce the ORIGINAL committed digest'
            shutil.copy2(p,archive/p.name);assert c.file_sha(archive/p.name)==observed
            old=np.load(p);xor=np.bitwise_xor(old,b);changed=int(np.unpackbits(xor.view(np.uint8)).sum())
            os.replace(temp,p);fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd)
            assert c.file_sha(p)==entry['sha256'];repairs.append(dict(tile=t['tile'],tail=tail,path=str(p),altered_sha256=observed,restored_original_sha256=entry['sha256'],changed_bits=changed,original_score_cache_sha256=t['sha256']))
            if tail==1:affected.add(t['tile'])
            del x,b,old,xor
        verified+=1
    if t['tile']%40==0:c.log('VERIFIED index tile',t['tile'],'repairs',len(repairs))
for tile in sorted(affected):
    for suffix in ('.npy','.json'):
        p=o/'pair_tiles'/f'{tile:05d}{suffix}'
        if p.exists():shutil.move(str(p),str(archive/('pair_'+p.name)))
c.write_json(o/'INDEX_INTEGRITY_REPAIR.json',dict(complete=True,verified_files=verified,repairs=repairs,recompute_pair_tiles=sorted(affected),seconds=time.monotonic()-started,cause='Stored derived mask no longer matched its committed SHA256; physical cause not established. Rebuild matches original committed SHA256 exactly.',canonical_inputs_changed=False,producer=c.file_sha(__file__)))
c.screen(o,c.lib(o))
