"""Bounded C1 metadata adapter, with a separately admitted actual entry.

Generated qualification retains genuine generated producer receipts. No feature,
parameter, archive member or image decoding is authorized by this adapter.
"""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path, PurePosixPath
import ast
import json
import os
import signal
import sqlite3
import stat
import struct
import subprocess
import sys
import time
import resource
import ctypes

from . import reconstruction_preflight as P

VERSION = 'c1_actual_metadata_adapter_v2'
V = P.V
require = V.require
CLOSED = dict(P.CLOSED, actual_worker_implemented=True,
              actual_header_or_metadata_access_authorized=False)
ROOTS = ('/media/jubooz/DISK_1/v2_patch_vitl',
         '/media/jubooz/EXTERNAL_4/v2_patch_vitl')
STAT_FIELDS = {'path', 'resolved', 'device', 'inode', 'bytes', 'mtime_ns', 'ctime_ns'}


def path_text(value):
    require(type(value) is str and value.startswith('/') and
            str(PurePosixPath(value)) == value and '..' not in PurePosixPath(value).parts,
            'noncanonical absolute path')
    return value


def discovery_paths(candidates, layout, complete, index, layout_sha256, *, roots=ROOTS):
    """Validate already-derived candidate metadata; return stat-only names.

    This does not attest that candidates came from the query. The planned worker
    must run P.CANDIDATES after the entire C0/core reconciliation in its held
    snapshot; accepting arbitrary caller-provided candidates is not proposed.
    """
    require(type(candidates) is list and 0 < len(candidates) <= 128,
            'finite nonempty candidate list required')
    require(type(roots) is tuple and 0 < len(roots) <= 2 and len(set(roots)) == len(roots),
            'bounded distinct patch roots required')
    roots = tuple(path_text(p) for p in roots)
    parts = P.validate_layout(layout, complete, layout_sha256)
    require(type(index) is dict and set(index) == set(parts) and
            set(index.values()) <= set(roots), 'complete layout/index/root binding differs')
    seen = set(); paths = {}; order = []; strata = Counter()
    for r in candidates:
        require(type(r) is dict, 'candidate record required')
        for k in ('global_index', 'row_index_in_file', 'compact_array_row',
                  'capture_id', 'group_id', 'canonical_global_index'):
            require(V.integer(r.get(k)), 'candidate integer domain: ' + k)
        require(r['global_index'] not in seen, 'duplicate candidate global identity')
        seen.add(r['global_index'])
        for k in ('image_uid', 'sample_key', 'view_slot', 'capture_key', 'group_key'):
            require(type(r.get(k)) is str and 0 < len(r[k].encode()) <= 512,
                    'candidate text identity: ' + k)
        require(r.get('city') in ('biel', 'zurich') and r.get('source') in P.A.SOURCE_NAMES,
                'candidate city/source domain')
        require(r.get('image_type') in ('img', 'img1', 'img2'), 'candidate image type')
        for k in ('row_role', 'capture_track', 'support_status'):
            require(type(r.get(k)) is int and r[k] == 0, 'candidate fit/support/role domain')
        require(r['canonical_global_index'] == r['global_index'], 'candidate not self canonical')
        require(V.integer(r.get('n_usable'), 1, 64), 'supported candidate needs usable cells')
        retained, usable = V.bits(r.get('retained_bits')), V.bits(r.get('usable_bits'))
        require(usable.bit_count() == r['n_usable'] and usable & ~retained == 0,
                'candidate support masks differ')
        name = r.get('embedding_file')
        require(type(name) is str and name.endswith('.pt') and PurePosixPath(name).name == name,
                'unsafe candidate shard name')
        stem = name[:-3]
        require(stem in parts and r.get('root_path') == index[stem],
                'candidate root or shard absent from complete index')
        part = parts[stem]
        require(part['row_start'] <= r['global_index'] < part['row_end'] and
                r['row_index_in_file'] == r['global_index'] - part['row_start'],
                'candidate native/global/local identity differs')
        require(V.integer(r.get('shard_rank'), 1, 2) and V.integer(r.get('image_rank'), 1, 2),
                'candidate finite rank domain')
        key = (r['city'], r['source'], r['root_path'], r['shard_rank'], r['image_rank'])
        require(key not in order, 'duplicate stratum/rank slot'); order.append(key)
        strata[(r['city'], r['source'], r['root_path'])] += 1
        paths[name] = str(PurePosixPath(index[stem]) / (stem + '.vitl.patch8x8_1024.pt'))
    require(order == sorted(order) and max(strata.values()) <= 4,
            'candidate query order or stratum bound differs')
    require(len(paths) <= 64, 'candidate stat path ceiling')
    return dict(paths=dict(sorted(paths.items())), candidates=len(candidates),
                candidate_query_sha256=hashlib.sha256(P.CANDIDATES.encode()).hexdigest(),
                candidate_metadata_sha256=P.digest(candidates),
                candidate_origin_verified=False, permitted_action='proposed_stat_only', **CLOSED)


def nominate_bound(candidates, discovery, records):
    """Check supplied stat records then reuse the unchanged greedy nomination.

    Records must be produced by N.ident (single-link regular-file lstat) and
    mount checks in the future worker. This pure function does not verify the
    live filesystem or convert these ordinary records into an admission.
    """
    require(discovery.get('candidate_query_sha256') == hashlib.sha256(P.CANDIDATES.encode()).hexdigest()
            and all(discovery.get(k) == v for k, v in CLOSED.items()), 'discovery version/scope differs')
    require(discovery.get('candidate_metadata_sha256') == P.digest(candidates),
            'candidate metadata changed after path derivation')
    paths = discovery['paths']
    require(type(records) is dict and set(records) == set(paths) and len(records) <= 64,
            'exact candidate stat inventory required')
    identities = set(); sizes = {}
    for name, rec in records.items():
        require(type(rec) is dict and set(rec) == {'stat', 'parent_mount', 'regular_single_link'},
                'candidate stat record schema differs')
        s = rec['stat']; mount = rec['parent_mount']
        require(type(s) is dict and set(s) == STAT_FIELDS and s['path'] == s['resolved'] == paths[name],
                'candidate path substitution or alias')
        require(rec['regular_single_link'] is True and
                all(V.integer(s[k], 0 if k in ('mtime_ns', 'ctime_ns') else 1)
                    for k in ('device', 'inode', 'bytes', 'mtime_ns', 'ctime_ns')),
                'regular candidate file or stat domain differs')
        require(type(mount) is dict and set(mount) == {'device', 'inode', 'mount_id'} and
                all(V.integer(mount[k], 1) for k in mount) and mount['device'] == s['device'],
                'candidate parent mount domain differs')
        ident = (s['device'], s['inode']); require(ident not in identities, 'aliased candidate file identities')
        identities.add(ident); sizes[name] = s['bytes']
    rows, selection = P.nominate(candidates, sizes)
    missing = {name: str(PurePosixPath(paths[name]).with_name(name[:-3] + '.vitl.rows.json'))
               for name in selection['files']}
    return dict(rows=rows, selection=selection, selected_missing_ledger_paths=missing,
                selected_dense_records={name: records[name] for name in selection['files']},
                missing_ledger_content_hashes='not_observed', live_identities_verified=False,
                candidate_origin_verified=False, support_census_complete=False, **CLOSED)


def range_design(nomination):
    """Finite range classes, not a read allowlist; offsets require verified headers."""
    require(all(nomination.get(k) == v for k, v in CLOSED.items()), 'nomination scope differs')
    rows = nomination['rows']; names = nomination['selection']['files']
    require(0 < len(rows) <= 8 and 0 < len(names) <= 4 and
            len({r['global_index'] for r in rows}) == len(rows), 'nomination finite identity bound')
    return dict(version=VERSION, global_indices=[r['global_index'] for r in rows],
                mask_entry_bytes=16*len(rows),
                csr_image_span_bytes=520*len(rows),
                csr_boundary_bytes_upper=8*(2+2*len(names)),
                missing_json_bytes_upper=(1 << 20)*len(names),
                npy_header_bytes_upper=3*(10+4+65536),
                zip_container_count=1+len(names), zip_total_raw_header_bytes_cap=16 << 20,
                zip_per_container_member_cap=64, zip_per_directory_bytes_cap=1 << 20,
                raw_footer_may_overlap_tensor_storage=True,
                coefficients_q_scale_decoder_pickle_or_norm_reads=False,
                static_mask_and_pointer_paths_required=True,
                offsets='derive only after exact NPY dtype/shape/extent validation',
                zip_offsets='derive sequentially from checked footer/directory/local-header fields',
                reads_authorized=False, **CLOSED)


def cost_design(c0_bytes, core_bytes, *, full_reconciliations=1):
    """Forecast repeated full operations explicitly; no actual timing claim."""
    require(V.integer(c0_bytes, 1, V.LIMITS['source_bytes']) and
            V.integer(core_bytes, 1, V.LIMITS['table_bytes']), 'bounded source sizes required')
    require(type(full_reconciliations) is int and full_reconciliations in (1, 2),
            'only stated one- or two-reconciliation design')
    io = full_reconciliations*(5*c0_bytes + 3*core_bytes + (256 << 20))
    cpu_allowance = full_reconciliations*240
    estimate = 1.3*(io/(20 << 20)+cpu_allowance)
    return dict(full_reconciliations=full_reconciliations, full_c0_hash_bytes=full_reconciliations*c0_bytes,
                c0_query_read_allowance_bytes=full_reconciliations*4*c0_bytes,
                core_hash_decode_allowance_bytes=full_reconciliations*3*core_bytes,
                other_source_receipt_output_allowance_bytes=full_reconciliations*(256 << 20),
                io_allowance_bytes=io, cpu_stream_allowance_seconds=cpu_allowance,
                forecast_with_1_30_seconds=estimate, forecast_fits_600s=estimate <= 600,
                forecast_fits_6gib_rchar=io <= 6 << 30,
                full_operation_limits=dict(wall_seconds=600, cpu_seconds=450, own_rss_bytes=4 << 30,
                    process_rchar=6 << 30, output_bytes=32 << 20, attempts=1,
                    entry_headroom_bytes=28 << 30, host_headroom_bytes=24 << 30,
                    writable_mount_floor_bytes=40 << 30),
                external_deadline_required=True, whole_process_imports_cleanup_and_interruption_included=True,
                complete_cost_measured=False, sqlite_temp_decoder_amplification_measured=False, **CLOSED)


N, M = P.N, P.M
STATIC_KEYS = {'c0','core','core_end','core_summary','core_generation','core_claim',
               'layout','complete','index','primary','invalid','indptr','parameters'}
CORE_REVIEW_SHA = 'f84ff3c74e81838e272f714b4f83d94b31db208d6e4f742bef1fb45168c2cccd'
CORE_SHA = '73723ff266418e6f19fecb367b3f7ea0f2335ba2589e67ebc748ef7ac39343a1'
CORE_LOGICAL_SHA = '68d34d7b095a85a0b07b38cacecd43a3a96d8469efedbe9b437f3e2bb0bb8996'
WORKER_CLOSED = dict(P.CLOSED, actual_worker_implemented=True,
                     actual_header_or_metadata_access_authorized=False)


def binding(rec):
    """Producer receipts use nested stat + sha256, never flattened aliases."""
    return dict(stat=rec['stat'], sha256=rec['sha256'])


def core_chain(pack, end, summary, generation, claim, *, actual=False, review=None):
    """Pure exact producer-schema check; never relabels generated receipts."""
    scope = 'actual_c0_metadata' if actual else 'generated_fixture'
    f = pack['files']; plan = generation['plan']
    require(end.get('status') == 'complete' and end.get('scope') == scope and
            end.get('actual_metadata_acquired') is actual, 'core scope/acquisition differs')
    require(all(type(obj.get(k)) is type(v) and obj.get(k) == v
                for obj in (end, summary, generation, claim, plan)
                for k,v in V.CLOSED.items()), 'core closed flags differ')
    require(end['claim'] == binding(f['core_claim']) and
            claim['generation_sha256'] == f['core_generation']['sha256'] and
            claim['attempt'] == 1 and claim['source_verification_pending'] is True and
            claim['version'] == V.VERSION, 'core claim/generation chain differs')
    require(end['table'] == summary['table'] and end['table']['stat'] == f['core']['stat'] and
            end['table']['sha256'] == f['core']['sha256'], 'core table receipt identity differs')
    require(plan['version'] == V.VERSION and plan['model_id'] == V.MODEL and
            plan['scope'] == scope and plan['counts'] == pack['counts'] and
            binding(plan['source']) == binding(f['c0']) and
            plan['required_environment'] == V.REQUIRED_ENV and plan['runtime'] == runtime(),
            'core source/runtime/model/denominator differs')
    require(summary['rows'] == pack['counts']['observations'], 'core denominator differs')
    if actual:
        require(plan['fixture_id'] is None and pack.get('fixture_id') is None and
                pack['counts'] == V.COUNTS and f['c0']['sha256'] == V.C0_SHA and
                f['c0']['stat']['path'] == str(V.C0) and f['core']['sha256'] == CORE_SHA and
                end['table']['logical_rows_sha256'] == CORE_LOGICAL_SHA,
                'exact actual core identity differs')
        require(f['core_review']['sha256'] == CORE_REVIEW_SHA and review is not None and
                review.get('status') == 'frozen' and
                review.get('disposition') == 'accepted_closed_scope_core_city_metadata_projection' and
                review.get('feature_access_authorized') is False, 'accepted actual core review missing')
        require(f['core']['stat']['bytes'] <= V.LIMITS['table_bytes'], 'actual core size ceiling')
    else:
        require(plan['fixture_id'] == pack['fixture_id'] and
                pack['fixture_id'].startswith('generated:') and
                f['core']['stat']['bytes'] <= P.LIMITS['fixture_bytes'] and
                pack['counts']['observations'] <= P.LIMITS['fixture_rows'], 'generated core envelope differs')


def load_core_actual(files, snapshot, budget):
    require(files.pack['scope'] == 'actual_c1_metadata', 'actual wrapper requires actual pack')
    _load_core_bound(files, snapshot, budget, actual=True)


def load_core_generated(files, snapshot, budget):
    require(files.pack['scope'] == 'generated_fixture_only', 'generated wrapper requires generated pack')
    _load_core_bound(files, snapshot, budget, actual=False)


def _load_core_bound(files, snapshot, budget, *, actual):
    end,summary,generation,claim = (files.json(k, 1<<20) for k in
                                  ('core_end','core_summary','core_generation','core_claim'))
    review = files.json('core_review') if actual else None
    core_chain(files.pack,end,summary,generation,claim,actual=actual,review=review)
    require(generation['plan']['code']==V.code_bindings(),'current core producer source identity differs')
    P.reconcile_core(files,snapshot,budget,end,summary,row_group_ceiling=4096)


def runtime():
    return dict(M.runtime(), sqlite=sqlite3.sqlite_version)


def code_bindings():
    result=P.code_bindings(); result[str(Path(__file__).resolve())]=V.small(__file__)
    return result


class Output(V.Output):
    """Exclusive finite roles, with every published receipt pinned and read back."""
    ROLES={'generation.json':8<<20,'attempt_1.json':64<<10,'dynamic_sources.json':1<<20,
           'proposal.json':16<<20,'attempt_1_end.json':4<<20}
    def __init__(self,path,plan):
        self.pinned={};super().__init__(path,plan)
    def check(self):
        total=super().check()
        names={p.name for p in self.path.iterdir()}
        require(all(name.removesuffix('.pending') not in names for name in names if name.endswith('.pending')),
                'pending role already published')
        require(total<=32<<20, 'aggregate worker output cap')
        for name,b in self.pinned.items():
            require(N.ident(self.path/name)==b['stat'], 'pinned receipt missing or changed')
        return total
    def write(self,name,value,limit=1<<20):
        require(name not in self.pinned, 'immutable receipt already exists')
        b=super().write(name,value,limit);self.pinned[name]=b
        require(self.read(name,self.ROLES[name])==(value,b), 'receipt full readback differs')
        return b
    def close_required(self,required):
        require(set(self.pinned)==set(required), 'required final artifact set differs')
        for name in required:
            require(self.read(name,self.ROLES[name])[1]==self.pinned[name], 'final receipt readback differs')
        self.check()
    def failure(self,value):
        # Reporting failure must never prevent the caller from propagating failure.
        self.check()
        require(not os.path.lexists(self.path/'attempt_1_end.json') and
                not os.path.lexists(self.path/'attempt_1_end.json.pending'),'failure end role already occupied')
        require(self.check()+len(N.encoded(value))<=32<<20,'failure output cap')
        super().failure(value)


class Files(P.Files):
    """Capabilities derived from selected identities and parsed metadata only.

    `take` cannot invent a permission: the exact tuple must already exist.
    Incremental ZIP/NPY permits come only from the just-read parent header.
    """
    def __init__(self,pack,budget):
        super().__init__(pack,budget);self.phase='discovery';self.permits=set()
        self.rows=[];self.parts={};self.layout=None;self.offsets={};self.dynamic_bound=False
        self.selected=set();self.npy_pending={};self.zip_counts={}
    def allow(self,key,start,size,kind):
        require((key,start,size,kind) in self.permits, 'unapproved phase/key/range')
        super().allow(key,start,size,kind)
    def take(self,key,start,size,kind):
        tup=(key,start,size,kind)
        if self.phase=='discovery':
            if kind=='json_metadata' and key in STATIC_KEYS|{'core_review'} and key not in {'c0','core','primary','invalid','indptr','parameters'}:
                require(start==0 and size==self.pack['files'][key]['stat']['bytes'] and size<=1<<20,'static JSON range')
                self.permits.add(tup)
            elif kind=='core_metadata_hash' and key=='core':
                require(start==getattr(self,'core_hash_offset',0) and size==min(1<<20,self.pack['files'][key]['stat']['bytes']-start),'core hash range')
                self.core_hash_offset=start+size;self.permits.add(tup)
        elif self.phase=='missing_binding' and key in self.selected and key.startswith('missing:') and kind=='json_metadata':
            require(start==0 and size==self.pack['files'][key]['stat']['bytes'] and size<=1<<20,'selected ledger range')
            self.permits.add(tup)
        elif self.phase=='selected':
            require(self.dynamic_bound, 'durable dynamic binding required before selected reads')
        else:raise ValueError('read phase closed')
        self.allow(key,start,size,kind);data=self.read(key,start,size,kind)
        if self.phase=='selected': self._derived(key,start,size,kind,data)
        return data
    def begin_selected(self,discovery,rows,selection):
        require(self.phase=='missing_binding' and self.dynamic_bound, 'dynamic publication missing')
        self.phase='selected';self.permits=set();self.allowed={};self.rows=rows
        self.parts=discovery['parts'];self.layout=discovery['layout']
        self.selected={'dense:'+n[:-3] for n in selection['files']}|{'missing:'+n[:-3] for n in selection['files']}
        for k in ('primary','invalid','indptr'):self.permits.add((k,0,10,'npy_header'))
        for k in self.selected:
            if k.startswith('missing:'):self.permits.add((k,0,self.pack['files'][k]['stat']['bytes'],'json_metadata'))
        for k in {'parameters'}|{x for x in self.selected if x.startswith('dense:')}:
            n=self.pack['files'][k]['stat']['bytes'];start=max(0,n-65557)
            self.permits.add((k,start,n-start,'zip_footer_raw_window'))
    def _derived(self,key,start,size,kind,data):
        if kind=='npy_header':
            if start==0:
                require(data[:6]==b'\x93NUMPY' and data[6:8] in (b'\x01\x00',b'\x02\x00'),'NPY prefix')
                if data[6]==2:self.permits.add((key,8,4,kind));return
                self._npy_extent(key,10,struct.unpack('<H',data[8:10])[0]);return
            if start==8 and size==4:self._npy_extent(key,12,struct.unpack('<I',data)[0]);return
            require(self.npy_pending.get(key)==(start,size),'NPY header range sequence')
            h=ast.literal_eval(data.decode('latin1'));length=self.layout['tokens']+1 if key=='indptr' else self.layout['rows']
            require(h==dict(descr='<i8' if key=='indptr' else '<u8',fortran_order=False,shape=(length,)) and
                    start+size+8*length==self.pack['files'][key]['stat']['bytes'],'NPY exact extent/schema')
            offset=start+size;self.offsets[key]=offset
            if key in ('primary','invalid'):
                for r in self.rows:self.permits.add((key,offset+8*r['global_index'],8,'selected_mask_uint64'))
            else:
                tokens={0,self.layout['tokens']}
                for r in self.rows:
                    p=self.parts[r['embedding_file'][:-3]];tokens|={p['token_start'],p['token_end']}
                    self.permits.add((key,offset+8*64*r['global_index'],520,'selected_image_csr_pointers'))
                for token in tokens:self.permits.add((key,offset+8*token,8,'csr_global_part_boundary'))
        elif kind=='zip_footer_raw_window':
            pos=data.rfind(b'PK\x05\x06');require(pos>=0 and len(data)-pos>=22,'ZIP footer')
            _,disk,cd_disk,nd,n,cd_size,cd_start,comment=struct.unpack('<4s4H2LH',data[pos:pos+22])
            require(disk==cd_disk==0 and nd==n and 0<n<=64 and len(data)-pos==22+comment and cd_size<=1<<20 and
                    cd_start+cd_size<=start+pos,'ZIP directory permit')
            self.zip_counts[key]=n;self.permits.add((key,cd_start,cd_size,'zip_central_directory'))
        elif kind=='zip_central_directory':
            at=0
            for _ in range(self.zip_counts[key]):
                require(at+46<=len(data),'ZIP central extent')
                f=struct.unpack('<4s6H3L5H2L',data[at:at+46]);nl,el,cl,local=f[10],f[11],f[12],f[16]
                require(f[0]==b'PK\x01\x02' and 0<nl and at+46+nl+el+cl<=len(data) and local+30<=start,'ZIP local permit')
                self.permits.add((key,local,30,'zip_local_header'));at+=46+nl+el+cl
            require(at==len(data),'ZIP central trailing bytes')
        elif kind=='zip_local_header':
            f=struct.unpack('<4s5H3L2H',data);require(f[0]==b'PK\x03\x04','ZIP local signature')
            self.permits.add((key,start+30,f[-2]+f[-1],'zip_local_name_extra'))
    def _npy_extent(self,key,start,size):
        require(size<=65536,'NPY header permit ceiling');self.npy_pending[key]=(start,size)
        self.permits.add((key,start,size,'npy_header'))


def validate_pack(pack,out,pack_parent,*,actual):
    expected=STATIC_KEYS|({'core_review'} if actual else set())
    require(set(pack['files'])==expected,'exact static source keys required; dynamic paths forbidden')
    if actual:
        require(pack.get('scope')=='actual_c1_metadata' and pack.get('fixture_id') is None and
                pack['counts']==V.COUNTS and tuple(pack['roots'])==ROOTS,'actual static scope differs')
    else:
        P.validate_pack(dict(pack,version='c1_generated_metadata_pack_v1'),out,pack_parent)
        require(pack.get('scope')=='generated_fixture_only','generated scope required')
        require(all(Path(r).is_relative_to(pack_parent) for r in pack['roots']),'fixture roots escape marker directory')
    require(type(pack['roots']) is list and 0<len(pack['roots'])<=2 and len(set(pack['roots']))==len(pack['roots']),'finite roots')
    require(set(pack['root_bindings'])==set(pack['roots']),'exact patch root binding keys')
    for root in pack['roots']:
        path_text(root)
        require(set(pack['root_bindings'][root])=={'identity','mount'},'root binding schema')
    paths=[]
    for key,rec in pack['files'].items():
        require(set(rec['stat'])==STAT_FIELDS and rec['stat']['path']==rec['stat']['resolved'],'static stat schema/alias')
        path_text(rec['stat']['path']);require(V.integer(rec['stat']['bytes'],1),'static file size')
        if actual and key in ('primary','invalid','parameters') and rec['sha256'] is None:
            require(rec.get('hash_scope')=='not_acquired_stat_and_header_only','explicit unknown header-only digest required')
        else:
            require(type(rec['sha256']) is str and len(rec['sha256'])==64 and all(x in '0123456789abcdef' for x in rec['sha256']),'source digest')
        paths.append(rec['stat']['path'])
        require(not Path(rec['stat']['path']).is_relative_to(out),'source/output overlap')
    require(len(set(paths))==len(paths),'source aliases')
    require(pack['files']['core']['stat']['bytes']<=V.LIMITS['table_bytes'] and pack['files']['c0']['stat']['bytes']<=V.LIMITS['source_bytes'],'static size ceiling')


def check_roots(pack):
    for root,b in pack['root_bindings'].items():
        require(N.directory(root)==b['identity'] and M.mount_binding(root,True)==b['mount'],'patch root changed')


def dynamic_sources(files,discovery,owner):
    """Only internally queried names can reach stat; no caller candidate API."""
    pack=files.pack;check_roots(pack)
    d=discovery_paths(discovery['candidates'],discovery['layout'],discovery['complete'],discovery['index'],
                      pack['files']['layout']['sha256'],roots=tuple(pack['roots']))
    records={}
    for name,path in d['paths'].items():
        files.budget.guard();s=N.ident(path)
        records[name]=dict(stat=s,parent_mount=M.mount_binding(Path(path).parent,True),regular_single_link=True)
        files.budget.dense_stats+=1
    n=nominate_bound(discovery['candidates'],d,records)
    for name,rec in records.items():
        pack['files']['dense:'+name[:-3]]=dict(rec,sha256=None)
        files.stat('dense:'+name[:-3])
    files.phase='missing_binding';files.permits=set();files.allowed={}
    files.selected={'missing:'+name[:-3] for name in n['selection']['files']}
    for name,path in n['selected_missing_ledger_paths'].items():
        key='missing:'+name[:-3];s=N.ident(path);require(s['bytes']<=1<<20,'selected missing JSON ceiling')
        rec=dict(stat=s,parent_mount=M.mount_binding(Path(path).parent,True),sha256=None)
        pack['files'][key]=rec
        raw=files.take(key,0,s['bytes'],'json_metadata');rec['sha256']=hashlib.sha256(raw).hexdigest()
        json.loads(raw)  # Full semantic validation remains in the unchanged selected consumer.
    files.check();check_roots(pack)
    payload=dict(version=VERSION,candidate_query_sha256=d['candidate_query_sha256'],
                 candidate_metadata_sha256=d['candidate_metadata_sha256'],candidate_stat_records=records,
                 selection=n['selection'],selected_global_indices=[r['global_index'] for r in n['rows']],
                 selected_missing={k:pack['files'][k] for k in sorted(files.selected)},
                 candidate_origin='P.CANDIDATES after full reconciliation in this held snapshot',**WORKER_CLOSED)
    b=owner.write('dynamic_sources.json',payload,1<<20)
    require(owner.read('dynamic_sources.json',1<<20)==(payload,b),'dynamic durable readback differs')
    files.dynamic_bound=True;files.begin_selected(discovery,n['rows'],n['selection'])
    return n,b


def _read_json_bound(path,sha,limit=4<<20):
    b=V.small(path,limit);require(b['sha256']==sha,'exact receipt digest required')
    raw=Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==sha and N.ident(path)==b['stat'],'receipt changed during parsing')
    return json.loads(raw),b


def validate_admission(value,*,actual):
    require(value.get('version')==VERSION and value.get('approved') is True and
            value.get('approved_by')=='root' and value.get('one_attempt') is True and
            value.get('limits')==cost_design(1,1)['full_operation_limits'] and
            value.get('code')==code_bindings() and value.get('runtime')==runtime() and
            value.get('required_environment')==V.REQUIRED_ENV,'exact source/runtime/root admission differs')
    require(value.get('scope')==('actual_c1_metadata' if actual else 'generated_fixture_only'), 'admission scope differs')
    require(all(value.get(k)==v and type(value.get(k)) is type(v) for k,v in P.CLOSED.items()),'scientific permissions must remain closed')
    require(type(value.get('population_contract')) is str and 0<len(value['population_contract'].encode())<=4096 and
            value.get('capture_mass_policy')=='explicit_equal_unit_mass_per_selected_capture','explicit population/mass contract')
    require(type(value.get('output_name')) is str and Path(value['output_name']).name==value['output_name'] and
            value['output_name'] not in ('','.','..'),'fresh output name')
    path_text(value['output_parent']);require(set(value['pack_binding'])=={'stat','sha256'},'exact pack binding')
    if actual:
        require(value.get('actual_metadata_header_access_approved') is True and value.get('generated_fixture_id') is None,
                'separate actual metadata admission required')
    else:
        require(value.get('actual_metadata_header_access_approved') is False and
                type(value.get('generated_fixture_id')) is str and value['generated_fixture_id'].startswith('generated:'),
                'generated admission marker required')


def _worker(admission,ab,pack,pb,out,launch_binding):
    actual=admission['scope']=='actual_c1_metadata'
    validate_admission(admission,actual=actual)
    require(_read_json_bound(ab['stat']['path'],ab['sha256'])[0]==admission,'worker admission correspondence changed')
    require(V.small(pb['stat']['path'],4<<20)==pb,'worker pack identity changed')
    if actual:
        launch,observed=_read_json_bound(launch_binding['stat']['path'],launch_binding['sha256'],64<<10)
        require(observed==launch_binding and launch['admission']==ab and launch['output_identity']==N.directory(out.parent),
                'actual worker requires durable admitted launch')
    budget=P.Budget(out.parent);budget.guard()
    available=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    require(available>=28<<30,'entry headroom below 28 GiB')
    check_roots(pack)
    source=pack['files']['c0']
    plan=V.make_plan(source['stat']['path'],out.parent,'actual_c0_metadata' if actual else 'generated_fixture',
                     pack['counts'],source['sha256'],pack.get('fixture_id'))
    require(plan['source']['stat']==source['stat'],'sealed C0 plan identity differs')
    require(code_bindings()==admission['code'] and runtime()==admission['runtime'],'worker source/runtime changed')
    forecast=P.operation_forecast(pack)
    require(forecast['forecast_with_1_30_seconds']<=600 and forecast['io_allowance_bytes']<=6<<30,'finite forecast refused')
    owner=Output(out,plan);budget.owner=owner;files=Files(pack,budget);snapshot=None
    try:
        gb=owner.write('generation.json',dict(version=VERSION,admission=ab,pack=pb,launch=launch_binding,
             plan=plan,code=admission['code'],forecast=forecast,limits=admission['limits'],**WORKER_CLOSED),8<<20)
        claim=owner.write('attempt_1.json',dict(version=VERSION,generation_sha256=gb['sha256'],attempt=1,
             full_source_verification_pending=True,scope=admission['scope'],**WORKER_CLOSED),64<<10)
        budget.phase='sealed_snapshot_and_hash';t=time.monotonic()
        snapshot=V.Snapshot(plan,budget);budget.source=snapshot
        snapshot.db.execute('PRAGMA mmap_size=0')
        require(snapshot.db.execute('PRAGMA mmap_size').fetchone()[0]==0,'SQLite mmap read accounting')
        snapshot.verify();V.verify_schema(snapshot,plan)
        budget.stages['snapshot_hash_schema_seconds']=time.monotonic()-t
        budget.phase='discovery_reconciliation';t=time.monotonic()
        discovery=P.discover_metadata(files,snapshot,budget,core_loader=load_core_actual if actual else load_core_generated)
        budget.stages['single_reconciliation_discovery_seconds']=time.monotonic()-t
        budget.phase='dynamic_source_binding';t=time.monotonic()
        nomination,dynamic=dynamic_sources(files,discovery,owner)
        budget.stages['dynamic_binding_seconds']=time.monotonic()-t
        budget.phase='selected_metadata';t=time.monotonic()
        proposal=P.selected_metadata(files,snapshot,budget,admission['population_contract'],admission['capture_mass_policy'],
             discovery,nomination['rows'],nomination['selection'],
             scope='actual_metadata_proposal_only' if actual else 'generated_metadata_proposal_only')
        proposal['adapter_version']=VERSION;proposal['dynamic_sources']=dynamic
        proposal['actual_metadata_acquired']=actual
        budget.stages['selected_metadata_seconds']=time.monotonic()-t
        budget.phase='closure';files.phase='closed';files.check();snapshot.check();check_roots(pack);budget.guard()
        require(V.small(pb['stat']['path'],4<<20)==pb and V.small(ab['stat']['path'],4<<20)==ab and
                code_bindings()==admission['code'],'immutable admission/pack/code drift')
        result=owner.write('proposal.json',proposal,16<<20)
        files.check();snapshot.check();check_roots(pack)
        owner.close_required(('generation.json','attempt_1.json','dynamic_sources.json','proposal.json'))
        end=dict(status='complete',scope=admission['scope'],actual_metadata_acquired=actual,
                 proposal=result,claim=claim,dynamic_sources=dynamic,costs=budget.costs(),**WORKER_CLOSED)
        owner.write('attempt_1_end.json',end,4<<20)
        files.check();snapshot.check();check_roots(pack)
        owner.close_required(Output.ROLES)
        return end
    except BaseException as error:
        try:owner.failure(dict(status='failed_closed',error_type=type(error).__name__,error=str(error)[:2048],
                               complete=False,costs=budget.costs(),**WORKER_CLOSED))
        except BaseException:pass
        raise
    finally:
        files.close();budget.source=None
        if snapshot:snapshot.close()
        owner.close()


class LaunchOutput(Output):
    """Own one fresh operation directory; worker and outer receipts share 32 MiB."""
    ROLES={'launch.json':64<<10,'external_end.json':128<<10}
    def check(self):
        require(M.mount_binding(self.parent,True)==self.plan['output_parent_mount'] and
                N.directory(self.parent)==self.parent_identity and N.directory(self.path)==self.identity,'launch output mount drift')
        st=os.fstat(self.fd);require((st.st_dev,st.st_ino)==(self.identity['device'],self.identity['inode']),'launch output anchor drift')
        total=0;pending=0
        for p in self.path.iterdir():
            if p.name=='worker':
                d=N.directory(p);require(d['device']==self.identity['device'],'worker output mount changed')
                if hasattr(self,'worker_identity'):require(d==self.worker_identity,'worker output directory replaced')
                else:self.worker_identity=d
                children={x.name:x for x in p.iterdir()};charged=set()
                for name,child in children.items():
                    # A pending name can disappear after directory enumeration.
                    # This observer samples size/roles; the worker and final parent
                    # readback still require immutable single-link receipts.
                    try:s=child.lstat()
                    except FileNotFoundError:continue
                    role=name.removesuffix('.pending')
                    require(role in Output.ROLES and stat.S_ISREG(s.st_mode) and s.st_size<=Output.ROLES[role],'worker output role cap')
                    if s.st_nlink==2:
                        other=p/(role if name.endswith('.pending') else name+'.pending')
                        try:q=other.lstat()
                        except FileNotFoundError:
                            try:q=child.lstat()
                            except FileNotFoundError:continue
                            require(q.st_nlink==1,'unowned worker hardlink')
                        require(stat.S_ISREG(q.st_mode) and (q.st_dev,q.st_ino)==(s.st_dev,s.st_ino) and
                                q.st_nlink in (1,2) and q.st_size<=Output.ROLES[role],'worker publication alias differs')
                        # nlink 1 is the same inode after unlink completed; nlink 2
                        # is only accepted with its exact role/pending counterpart.
                        s=q
                    else:require(s.st_nlink==1,'worker unowned hardlinks')
                    identity=(s.st_dev,s.st_ino)
                    if identity not in charged:total+=s.st_size;charged.add(identity)
                    pending+=name.endswith('.pending')
            else:
                role=p.name.removesuffix('.pending');s=N.ident(p)
                require(role in self.ROLES and s['bytes']<=self.ROLES[role],'launch output role cap')
                pending+=p.name.endswith('.pending');total+=s['bytes']
        require(total<=32<<20 and pending<=1,'aggregate output/pending cap')
        for name,b in self.pinned.items():require(N.ident(self.path/name)==b['stat'],'pinned launch receipt changed')
        for name,b in getattr(self,'worker_pins',{}).items():
            require(N.ident(self.path/'worker'/name)==b['stat'],'pinned final worker receipt changed')
        return total


def process_usage(pid):
    base=Path('/proc')/str(pid);raw=(base/'stat').read_text();fields=raw[raw.rfind(')')+2:].split()
    ticks=os.sysconf('SC_CLK_TCK')
    cpu=(int(fields[11])+int(fields[12]))/ticks
    status=dict(line.split(':',1) for line in (base/'status').read_text().splitlines())
    rss=int(status.get('VmHWM','0 kB').split()[0])*1024
    io={k:int(v) for k,v in (line.split(':') for line in (base/'io').read_text().splitlines())}
    return dict(cpu_seconds=cpu,peak_rss_bytes=rss,io=io)


def _launch_inner(path,sha,*,actual):
    """Supervisor counts the full child lifetime, imports and cleanup included.

    RSS/read counters are sampled at 50 ms; CPU also has RLIMIT_CPU. These are
    stopping guards, not an instantaneous allocation guarantee. No RLIMIT_AS.
    """
    start=time.monotonic();parent_cpu=time.process_time();parent_io=P.A.Audit.io_counters()
    require(all(os.environ.get(k)==v for k,v in V.REQUIRED_ENV.items()),'one-thread/no-GPU environment required')
    a,ab=_read_json_bound(path,sha);validate_admission(a,actual=actual)
    pack,pb=_read_json_bound(a['pack_binding']['stat']['path'],a['pack_binding']['sha256'])
    require(pb==a['pack_binding'],'pack immutable binding differs')
    parent=Path(a['output_parent']);out=parent/a['output_name']
    require(M.mount_binding(parent,True)==a['output_parent_mount'],'admitted output parent changed')
    validate_pack(pack,out,Path(pb['stat']['path']).parent,actual=actual)
    require(pack.get('fixture_id')==a['generated_fixture_id'],'fixture marker correspondence')
    if not actual:require(out.is_relative_to(Path(pb['stat']['path']).parent),'generated output must remain under fixture root')
    require(not out.exists(),'one attempt only; prior output must be preserved')
    budget=P.Budget(parent);budget.guard()
    require(next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))>=28<<30,'entry headroom below floor')
    owner=LaunchOutput(out,{'output_parent_mount':a['output_parent_mount']});child=None;usage=None;last={};error=None
    account_read,account_write=os.pipe();os.set_blocking(account_read,False);final_account=None
    try:
        launch=owner.write('launch.json',dict(version=VERSION,admission=ab,pack=pb,scope=a['scope'],
             attempt=1,full_source_hash_pending=True,output_identity=owner.identity,
             output_parent_mount=a['output_parent_mount'],code=a['code'],limits=a['limits'],**WORKER_CLOSED),64<<10)
        command=[sys.executable,'-m',__name__,'_worker',str(path),sha,str(out),launch['sha256'],str(account_write)]
        parent_pid=os.getpid()
        def before_exec():
            # Kernel parent-death signal closes the otherwise orphaned-child gap.
            libc=ctypes.CDLL(None,use_errno=True)
            if libc.prctl(1,signal.SIGKILL,0,0,0)!=0 or os.getppid()!=parent_pid:os._exit(87)
            resource.setrlimit(resource.RLIMIT_CPU,(450,450))
        child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
             start_new_session=True,pass_fds=(account_write,),preexec_fn=before_exec)
        os.close(account_write);account_write=None
        peak_output=owner.check();reason=None
        while True:
            pid,status,ru=os.wait4(child.pid,os.WNOHANG)
            if pid:
                child.returncode=os.waitstatus_to_exitcode(status);usage=ru;break
            try:
                try:last=process_usage(child.pid)
                except OSError:
                    # Exit may race /proc reads; reap a finished child rather than
                    # misclassifying a successful exit as a resource violation.
                    done,status,ru=os.wait4(child.pid,os.WNOHANG)
                    if done:
                        child.returncode=os.waitstatus_to_exitcode(status);usage=ru;break
                    raise
                require(time.monotonic()-start<599,'external deadline (one second reserved for closure)')
                require(last['cpu_seconds']+time.process_time()-parent_cpu<450,'aggregate CPU deadline')
                require(last['peak_rss_bytes']+resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=4<<30,'sampled aggregate RSS ceiling')
                parent_now=P.A.Audit.io_counters()
                require(last['io'].get('rchar',0)+parent_now['rchar']-parent_io['rchar']<=(6<<30)-(1<<20),'whole operation read-character ceiling')
                budget.guard();peak_output=max(peak_output,owner.check())
            except BaseException as exc:
                reason=str(exc)[:1024]
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                _,status,usage=os.wait4(child.pid,0);child.returncode=os.waitstatus_to_exitcode(status);break
            time.sleep(.05)
        raw_account=os.read(account_read,16385)
        require(len(raw_account)<=16384,'bounded child cost channel')
        if raw_account:final_account=json.loads(raw_account)
        if child.returncode==0:require(final_account is not None,'successful child complete cleanup account missing')
        peak_output=max(peak_output,owner.check())
        report=dict(version=VERSION,status='complete' if child.returncode==0 and reason is None else 'failed_closed',
                    exit_code=child.returncode,termination_reason=reason,scope=a['scope'],
                    wall_seconds_before_external_receipt=time.monotonic()-start,
                    child_cpu_seconds=usage.ru_utime+usage.ru_stime,parent_cpu_seconds=time.process_time()-parent_cpu,
                    child_peak_rss_bytes=usage.ru_maxrss*1024,
                    parent_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    aggregate_peak_rss_upper_bytes=(usage.ru_maxrss+resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
                    last_sample=last,
                    child_cleanup_account=final_account,
                    child_io_endpoint='after worker close and before bounded cost pipe write/interpreter shutdown; terminal physical IO is wait4 blocks',
                    child_terminal_physical_io_bytes=dict(read=512*usage.ru_inblock,write=512*usage.ru_oublock),
                    post_account_read_reserve_bytes=1<<20,
                    sampled_output_peak_bytes=peak_output,launch=launch,
                    limits=a['limits'],automatic_retry_or_resume=False,**WORKER_CLOSED)
        # A successful child must have final output and receipt readbacks, checked again externally.
        if child.returncode==0 and reason is None:
            wb={}
            for name,cap in Output.ROLES.items():wb[name]=V.small(out/'worker'/name,cap)
            owner.worker_pins=wb;owner.check()
            end=json.loads((out/'worker'/'attempt_1_end.json').read_text())
            require(V.small(out/'worker'/'attempt_1_end.json',4<<20)==wb['attempt_1_end.json'],'worker end readback changed')
            require(end['status']=='complete' and end['proposal']==wb['proposal.json'] and end['claim']==wb['attempt_1.json'] and
                    end['dynamic_sources']==wb['dynamic_sources.json'],'external final worker artifact closure differs')
            report['worker_artifacts']=wb
        require(time.monotonic()-start<=600 and usage.ru_utime+usage.ru_stime+time.process_time()-parent_cpu<=450,
                'whole operation final time cap')
        if final_account:
            require(final_account['io']['rchar']+P.A.Audit.io_counters()['rchar']-parent_io['rchar']<=(6<<30)-(1<<20),'final read budget and shutdown reserve')
        owner.write('external_end.json',report,128<<10);owner.close_required(LaunchOutput.ROLES)
        require(time.monotonic()-start<=600 and usage.ru_utime+usage.ru_stime+time.process_time()-parent_cpu<=450,
                'external receipt/closure time deadline')
        return report
    except BaseException as exc:
        error=exc
        # Termination is independent of output reporting: no exception from a mount or
        # failed write can leave calculation running.
        if child is not None and child.returncode is None:
            try:os.killpg(child.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            _,status,usage=os.wait4(child.pid,0);child.returncode=os.waitstatus_to_exitcode(status)
        try:
            if 'external_end.json' not in owner.pinned:
                owner.write('external_end.json',dict(status='failed_closed',error_type=type(exc).__name__,error=str(exc)[:1024],
                    child_exit_code=child.returncode if child else None,wall_seconds=time.monotonic()-start,**WORKER_CLOSED),128<<10)
        except BaseException:pass
        raise
    finally:
        if account_write is not None:os.close(account_write)
        os.close(account_read)
        owner.close()


def _launch(path,sha,*,actual):
    """POSIX main-thread deadline includes admission, process, publication and close.

    SIGALRM interrupts ordinary blocking calls; kernel-uninterruptible I/O is not
    claimed to obey an instantaneous deadline. Parent death also kills the child.
    """
    require(signal.getitimer(signal.ITIMER_REAL)==(0.0,0.0),'caller timer already in use')
    previous=signal.getsignal(signal.SIGALRM)
    def expired(signum,frame):raise TimeoutError('complete operation 600-second deadline')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,600)
    try:return _launch_inner(path,sha,actual=actual)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)


def run_actual(admission_path,expected_sha=None,**kwargs):
    require(expected_sha is not None and not kwargs,'Actual C1 entry disabled without exact separately approved root admission')
    return _launch(admission_path,expected_sha,actual=True)


def run_generated(admission_path,expected_sha):
    return _launch(admission_path,expected_sha,actual=False)


def _child_main(argv):
    require(len(argv)==6 and argv[0]=='_worker','internal worker arguments')
    _,path,sha,out,launch_sha,account_fd=argv;out=Path(out);account_fd=int(account_fd)
    a,ab=_read_json_bound(path,sha);actual=a['scope']=='actual_c1_metadata';validate_admission(a,actual=actual)
    require(out==Path(a['output_parent'])/a['output_name'],'worker output differs')
    launch,lb=_read_json_bound(out/'launch.json',launch_sha,64<<10)
    require(launch['admission']==ab and launch['output_identity']==N.directory(out) and
            launch['attempt']==1 and launch['code']==a['code'],'durable launch claim differs')
    pack,pb=_read_json_bound(a['pack_binding']['stat']['path'],a['pack_binding']['sha256'])
    require(pb==a['pack_binding'] and launch['pack']==pb,'worker pack binding differs')
    validate_pack(pack,out,Path(pb['stat']['path']).parent,actual=actual)
    require(all(os.environ.get(k)==v for k,v in V.REQUIRED_ENV.items()),'worker environment')
    resource.setrlimit(resource.RLIMIT_CPU,(450,450))
    try:
        _worker(a,ab,pack,pb,out/'worker',lb)
    finally:
        # All worker files/snapshot are closed before this complete worker endpoint.
        account=dict(io=P.A.Audit.io_counters(),cpu_seconds=time.process_time(),
                     peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                     endpoint='after worker cleanup, before cost pipe and interpreter shutdown')
        payload=N.encoded(account);require(len(payload)<=16384,'cost channel ceiling')
        os.write(account_fd,payload);os.close(account_fd)


if __name__=='__main__':
    _child_main(sys.argv[1:])
