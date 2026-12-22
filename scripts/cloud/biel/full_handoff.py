"""Seal local full-input preparation or verify its three bundles after transfer.

Stdlib only. No provisioning, upload, model calls, package installs or spending.
Sealing copies the small worker/evidence bundle; image and model bytes stay in
their existing checksummed locations. Destination verification reads every byte.
"""
import argparse
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

from common import save_json, sha


def safe_path(root, name):
    part=Path(name)
    if part.is_absolute() or '..' in part.parts or name in ('', '.'):
        raise ValueError(f'unsafe bundle path: {name}')
    path=root/part
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'bundle link escapes root: {name}')
    return path


def file_entry(path):
    return dict(bytes=path.stat().st_size,sha256=sha(path))


def check_files(root, files, full=True):
    total=0
    for name,entry in files.items():
        path=safe_path(root,name)
        if not path.is_file() or path.stat().st_size!=entry['bytes']:
            raise ValueError(f'missing/size mismatch: {name}')
        if full and sha(path)!=entry['sha256']:
            raise ValueError(f'checksum mismatch: {name}')
        total+=entry['bytes']
    return total


def frozen_copy(source, dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    expected=file_entry(source)
    if dest.exists():
        if file_entry(dest)!=expected:raise ValueError(f'preserving different staged file: {dest}')
    else:
        tmp=dest.with_name(dest.name+'.tmp');shutil.copyfile(source,tmp)
        if file_entry(tmp)!=expected:raise ValueError(f'copy mismatch: {source}')
        tmp.replace(dest)
    return expected


def seal(repo, preparation, images, teachers, out):
    suites=ET.parse(preparation/'preparation_tests.xml').getroot().iter('testsuite')
    tests=list(suites)
    if not tests or sum(int(t.get('tests',0)) for t in tests)==0 or any(
        int(t.get('errors',0))+int(t.get('failures',0)) for t in tests):
        raise ValueError('CPU preparation battery is missing or failing')
    for filename in ('real_mask_oracle.json','teacher_cpu_runtime.json'):
        evidence=json.loads((preparation/filename).read_text())
        if evidence['status']!='passed':raise ValueError(f'{filename} did not pass')
        if filename=='teacher_cpu_runtime.json':
            for name,expected in evidence['code'].items():
                if sha(repo/'scripts/cloud/biel'/name)!=expected:raise ValueError('teacher CPU receipt is stale')
    sources={};components={}
    for name,root,manifest,status in (
        ('images',images,'images.json','image_payload_complete'),
        ('teachers',teachers,'assets.json','offline_teacher_assets_prepared')):
        rec=json.loads((root/manifest).read_text())
        if rec['status']!=status:raise ValueError(f'{name} is incomplete')
        # Creation stages already hashed bytes. Seal their manifests without
        # another full local pass; the destination must rehash after transfer.
        count=check_files(root,rec['files'],full=False)
        entry=file_entry(root/manifest)
        components[name]=dict(manifest=manifest,**entry,status=status,
            payload_bytes=count,files=len(rec['files']),
            local_source=str(root.resolve()),local_seal_check='manifest_hash_and_payload_sizes')
        sources[f'evidence/{manifest}']=root/manifest
        listing=out/'transfer'/f'{name}.txt';listing.parent.mkdir(parents=True,exist_ok=True)
        contents='\n'.join(sorted([manifest,*rec['files']]))+'\n'
        if listing.exists() and listing.read_text()!=contents:raise ValueError('stale transfer list')
        listing.write_text(contents)
    for name in ('collection.json','archive_index.json','candidates.parquet','indexed_candidates.parquet',
                 'preparation_tests.xml','real_mask_oracle.json','teacher_cpu_runtime.json',
                 'pixel_decoder_comparison.json','input_support_report.json'):
        sources['evidence/'+name]=preparation/name
    kit=repo/'scripts/cloud/biel'
    for path in sorted(kit.iterdir()):
        if path.is_file() and (path.suffix in ('.py','.sh','.slurm','.md') or path.name=='Dockerfile'):
            sources['tools/'+path.name]=path
    sources['registrations/biel_cloud_execution_plan_20261005.md']=repo/'v2/biel_cloud_execution_plan_20261005.md'
    out.mkdir(parents=True,exist_ok=True)
    files={name:frozen_copy(source,out/name) for name,source in sources.items()}
    for name in ('images','teachers'):files[f'transfer/{name}.txt']=file_entry(out/'transfer'/f'{name}.txt')
    rec=dict(status='full_input_handoff_sealed',components=components,files=files,
        bytes=sum(v['bytes'] for v in files.values()),
        states=dict(input_preparation='complete',cpu_engineering='passed',
                    destination_verification='not_run',real_teacher_parity='not_run',
                    full_training_adapter='unfinished',confirmation_partitions='unfinished',
                    production_extraction='not_armed',training='not_run',
                    empirical_validation='not_run',human_validation='not_run'))
    marker=out/'handoff.json'
    if marker.exists() and json.loads(marker.read_text())!=rec:raise ValueError('stale sealed handoff')
    save_json(marker,rec)
    print(json.dumps(dict(status=rec['status'],handoff_bytes=rec['bytes'],
        payload_bytes=sum(c['payload_bytes'] for c in components.values()))))
    return rec


def verify(handoff, images, teachers, receipt):
    save_json(receipt,dict(status='verification_pending',production_extraction='not_armed',training='not_run'))
    marker=handoff/'handoff.json';rec=json.loads(marker.read_text())
    if rec['status']!='full_input_handoff_sealed':raise ValueError('handoff incomplete')
    total=check_files(handoff,rec['files']);counts={}
    for name,root in (('images',images),('teachers',teachers)):
        component=rec['components'][name];manifest=safe_path(root,component['manifest'])
        if file_entry(manifest)!={k:component[k] for k in ('bytes','sha256')}:
            raise ValueError(f'{name} manifest changed')
        payload=json.loads(manifest.read_text())
        if payload['status']!=component['status']:raise ValueError(f'{name} incomplete')
        counts[name]=check_files(root,payload['files'])
        total+=counts[name]+manifest.stat().st_size
    output=dict(status='transferred_input_bytes_verified',handoff_sha256=sha(marker),
        bytes=total,component_payload_bytes=counts,
        real_teacher_parity='not_run',full_training_adapter='unfinished',
        production_extraction='not_armed',training='not_run',human_validation='not_run')
    save_json(receipt,output);print(json.dumps(output));return output


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='command',required=True)
    a=sub.add_parser('seal');a.add_argument('--repo',type=Path,required=True)
    a.add_argument('--preparation',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    b=sub.add_parser('verify');b.add_argument('--handoff',type=Path,required=True)
    b.add_argument('--receipt',type=Path,required=True)
    for parser in (a,b):
        parser.add_argument('--images',type=Path,required=True);parser.add_argument('--teachers',type=Path,required=True)
    args=ap.parse_args()
    if args.command=='seal':seal(args.repo,args.preparation,args.images,args.teachers,args.out)
    else:verify(args.handoff,args.images,args.teachers,args.receipt)
