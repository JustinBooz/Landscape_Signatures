"""Read-only continuous P1 queries and streamed map rows for an accepted H/Q field.

No road/access filter, radius, geographic smoothing or discrete region label is
applied. EPSG:2056 coordinates and original OSM segment identity are retained.
The output is model structure and support on a proxy navigation network, not
verified walking access, human experience or independent region evidence.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np


NODES=23_816_751
SEGMENTS=24_851_295
H=2048
Q=64
GRAPH_SHA='bed1667a047bf5f6af2a08593a3e4a331604684f39bd9d10aab10559365c97db'
FROZEN_B_SHA='22171bbafe160f9adbb43f8838e6a991a6273286b253eeba4cc08e4bc5a04f61'


def _sha(path: Path) -> str:
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8<<20),b''):
            digest.update(block)
    return digest.hexdigest()


def _small(path: Path, limit=100_000) -> dict:
    if Path(path).stat().st_size>limit:
        raise ValueError(f'oversized receipt: {path}')
    return json.loads(Path(path).read_text())


def _rows(rows, limit: int, label: str) -> np.ndarray:
    a=np.asarray(rows)
    if (a.ndim!=1 or a.dtype.kind not in 'iu' or
            np.any(a<0) or np.any(a>=limit)):
        raise ValueError(f'{label} outside bound graph')
    return a.astype(np.int64,copy=False)


def _axes(axes: Iterable[int]) -> tuple[int,...]:
    result=tuple(int(x) for x in axes)
    if len(result)!=len(set(result)) or any(x<0 or x>=H for x in result):
        raise ValueError('H axes must be unique original 0..2047 indices')
    return result


def _q_axes(axes: Iterable[int]) -> tuple[int,...]:
    result=tuple(int(x) for x in axes)
    if len(result)!=len(set(result)) or any(x<0 or x>=Q for x in result):
        raise ValueError('Q axes must be unique original 0..63 indices')
    return result


def _bank_metadata(root: Path, n: int, H_width: int, q_width: int):
    root=Path(root)
    receipt=_small(root/'production_receipt.json')
    if (receipt.get('status')!='complete_original_physical_qualified' or
            receipt.get('q_structured',{}).get('shape')!=[n,q_width] or
            receipt.get('q_structured',{}).get('dtype')!='float64'):
        raise ValueError('accepted original-physical production receipt required')
    manifest=_small(root/'h_candidate_manifest.json')
    if (manifest.get('status')!='accepted' or
            Path(receipt.get('h_candidate_manifest','')).resolve()!=(root/'h_candidate_manifest.json').resolve() or
            len(manifest.get('blocks',{}))!=H_width//8 or
            manifest.get('registration_sha256')!=receipt.get('registration_sha256') or
            manifest.get('q_sha256')!=receipt['q_structured'].get('sha256')):
        raise ValueError('accepted complete H block manifest required')
    for lo in range(0,H_width,8):
        name=f'h_{lo:04d}_{lo+8:04d}.npy'
        item=manifest['blocks'].get(name)
        if not item or item.get('shape')!=[n,8] or len(item.get('sha256',''))!=64:
            raise ValueError(f'missing accepted H block: {name}')
        if not (root/'h_blocks'/name).is_file():raise FileNotFoundError(name)
    q_path=root/'q_structured.dat'
    if (q_path.stat().st_size!=n*q_width*8 or
            Path(receipt['q_structured']['path']).resolve()!=q_path.resolve()):
        raise ValueError('accepted Q file or byte size differs')
    for name,key in (('component_roots.npy','roots_sha256'),('component_labels.npy','labels_sha256')):
        if not (root/name).is_file() or len(receipt['component_coordinates'].get(key,''))!=64:
            raise ValueError('bound component coordinates missing')
    return receipt,manifest


class FieldBank:
    """A bounded-query view of accepted structured H blocks and Q.

    The production receipt hashes every accepted file. Opening this reader
    checks status, shapes, paths and source receipts without rehashing ~402 GB;
    an optional one-time external integrity audit can replay the saved hashes.
    """
    def __init__(self, *, bank_root: Path, graph_root: Path, support_root: Path,
                 graph_sha256: str=GRAPH_SHA, n: int=NODES, m: int=SEGMENTS,
                 h_width: int=H, q_width: int=Q, old_segments: int=17_907_903,
                 frozen_B: np.ndarray|None=None, frozen_B_sha256: str|None=None,
                 fixture_B_sha256: str|None=None):
        self.root=Path(bank_root);self.graph_root=Path(graph_root)
        self.support_root=Path(support_root)
        if min(n,m,h_width,q_width)<1 or h_width%8 or not 0<=old_segments<=m:
            raise ValueError('invalid registered graph/model dimensions')
        if _sha(self.graph_root/'manifest.json')!=graph_sha256:
            raise ValueError('graph manifest SHA differs')
        graph=_small(self.graph_root/'manifest.json')
        if graph.get('status')!='complete' or graph.get('nodes')!=n or graph.get('segments')!=m:
            raise ValueError('full union graph count differs')
        if (graph.get('segment_accounting',{}).get('old_segments')!=old_segments or
                not 0<=graph.get('node_accounting',{}).get('old_nodes',-1)<=n):
            raise ValueError('original graph prefix accounting differs')
        receipt,manifest=_bank_metadata(self.root,n,h_width,q_width)
        support=_small(self.support_root/'complete.json')
        if (support.get('status')!='complete' or
                support.get('registration',{}).get('graph_sha256')!=graph_sha256 or
                support.get('registration',{}).get('nodes')!=n or
                support.get('registration',{}).get('segments')!=m):
            raise ValueError('bound full graph support distance required')
        self.n=n;self.m=m;self.h_width=h_width;self.q_width=q_width
        self.old_segments=old_segments;self.old_nodes=graph['node_accounting']['old_nodes']
        self.receipt=receipt;self.manifest=manifest;self.graph_manifest=graph
        self.support_receipt=support;self.graph_sha256=graph_sha256
        self.nodes=np.load(self.graph_root/'nodes.npy',mmap_mode='r',allow_pickle=False)
        self.segments=np.load(self.graph_root/'segments.npy',mmap_mode='r',allow_pickle=False)
        self.roots=np.load(self.root/'component_roots.npy',mmap_mode='r',allow_pickle=False)
        self.labels=np.load(self.root/'component_labels.npy',mmap_mode='r',allow_pickle=False)
        self.q=np.memmap(self.root/'q_structured.dat',dtype='<f8',mode='r',shape=(n,q_width))
        outputs=support['output_files']
        self.distance=np.load(outputs['node_distance_m.npy'],mmap_mode='r',allow_pickle=False)
        self.ptr=np.load(outputs['support_ptr.npy'],mmap_mode='r',allow_pickle=False)
        self.intervals=np.load(outputs['support_intervals.npy'],mmap_mode='r',allow_pickle=False)
        if (len(self.nodes)!=n or len(self.segments)!=m or len(self.labels)!=n or
                self.roots.ndim!=1 or self.distance.shape!=(n,) or
                self.ptr.shape!=(m+1,) or self.ptr[0]!=0 or self.ptr[-1]!=len(self.intervals) or
                self.distance.dtype!=np.float64 or self.labels.dtype.kind not in 'iu' or
                self.roots.dtype.kind not in 'iu'):
            raise ValueError('graph, component or support file shape/precision differs')
        if frozen_B is None:
            self.B=None
        else:
            b=np.asarray(frozen_B)
            national=(n,m,h_width,q_width)==(NODES,SEGMENTS,H,Q)
            if national and fixture_B_sha256 is not None:
                raise ValueError('national frozen B cannot use a fixture binding')
            required_sha=FROZEN_B_SHA if national else fixture_B_sha256
            if (b.shape!=(64,h_width,q_width) or b.dtype!=np.float64 or
                    required_sha is None or frozen_B_sha256!=required_sha or
                    frozen_B_sha256!=hashlib.sha256(np.ascontiguousarray(b).tobytes()).hexdigest()):
                raise ValueError('frozen original B binding differs')
            self.B=b
        self._admission=None
        self._admitted_files=()
        self._blocks={}

    @staticmethod
    def _identity(path: Path):
        stat=Path(path).stat()
        return (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)

    def admit_export_integrity(self):
        """Hash every accepted source once; reuse immutable identities per export.

        This is an explicit, potentially large read before national map export,
        never part of a tile query. The accepted producer's hashes are the
        comparison source; the resulting source binding accompanies the map.
        """
        if self._admission is not None:
            self._check_admission_identity()
            return self._admission
        checks=[(self.graph_root/'manifest.json',self.graph_sha256),
                (self.root/'production_receipt.json',_sha(self.root/'production_receipt.json')),
                (self.root/'h_candidate_manifest.json',_sha(self.root/'h_candidate_manifest.json')),
                (self.support_root/'complete.json',_sha(self.support_root/'complete.json'))]
        for name in ('nodes.npy','segments.npy'):
            checks.append((self.graph_root/name,self.graph_manifest['outputs'][name]['sha256']))
        for name,key in (('component_roots.npy','roots_sha256'),
                         ('component_labels.npy','labels_sha256')):
            checks.append((self.root/name,self.receipt['component_coordinates'][key]))
        checks.append((self.root/'q_structured.dat',self.receipt['q_structured']['sha256']))
        for name,item in sorted(self.manifest['blocks'].items()):
            checks.append((self.root/'h_blocks'/name,item['sha256']))
        for name,source in self.support_receipt['output_files'].items():
            checks.append((Path(source),self.support_receipt['output_sha256'][name]))
        identities=[]
        for path,expected in checks:
            before=self._identity(path)
            if _sha(path)!=expected or self._identity(path)!=before:
                raise ValueError(f'accepted map source bytes or identity differ: {path}')
            identities.append((path,before))
        self._admitted_files=tuple(identities)
        self._admission=dict(production_receipt_sha256=_sha(self.root/'production_receipt.json'),
            h_manifest_sha256=_sha(self.root/'h_candidate_manifest.json'),
            graph_manifest_sha256=self.graph_sha256,
            support_receipt_sha256=_sha(self.support_root/'complete.json'),
            frozen_B_sha256=FROZEN_B_SHA if self.B is not None and self.n==NODES else None,
            checked_files=len(checks))
        return self._admission

    def _check_admission_identity(self):
        if self._admission is None:
            raise ValueError('explicit accepted-source integrity admission required before map export')
        for path,identity in self._admitted_files:
            if self._identity(path)!=identity:
                raise ValueError(f'admitted map source changed: {path}')

    def _root_rows(self, rows):
        labels=np.asarray(self.labels[rows],np.int64)
        if np.any(labels<0) or np.any(labels>=len(self.roots)):
            raise ValueError('component label outside roots')
        root=np.asarray(self.roots[labels],np.int64)
        if np.any(root<0) or np.any(root>=self.n):
            raise ValueError('component root outside graph')
        return root

    def node(self, rows, *, axes=(), cell: int|None=None, include_q=True):
        ids=_rows(rows,self.n,'node row');axes=_axes(axes)
        if cell is not None and (self.B is None or not 0<=cell<64):
            raise ValueError('bound frozen B and cell 0..63 required')
        root=self._root_rows(ids)
        q=np.asarray(self.q[ids],np.float64).copy() if include_q or cell is not None else None
        if q is not None:
            nonroot=ids!=root
            if np.any(nonroot):q[nonroot]+=self.q[root[nonroot]]
        h=np.empty((len(ids),len(axes)),np.float64)
        for col,axis in enumerate(axes):
            lo=(axis//8)*8;name=f'h_{lo:04d}_{lo+8:04d}.npy'
            block=self._blocks.get(name)
            if block is None:
                block=np.load(self.root/'h_blocks'/name,mmap_mode='r',allow_pickle=False)
                if block.shape!=(self.n,8) or block.dtype!=np.float64:
                    raise ValueError('H block shape/precision differs')
                self._blocks[name]=block
            j=axis-lo
            h[:,col]=block[root,j]
            nonroot=ids!=root
            if np.any(nonroot):h[nonroot,col]+=block[ids[nonroot],j]
        projected=None
        if cell is not None:
            projected=h+q@self.B[cell,list(axes),:].T if axes else h.copy()
        d=np.asarray(self.distance[ids],np.float64).copy()
        return dict(node_row=ids,original_node_id=np.asarray(self.nodes['node_id'][ids]).copy(),
                    x=np.asarray(self.nodes['x'][ids]).copy(),y=np.asarray(self.nodes['y'][ids]).copy(),
                    H_axes=np.array(axes,dtype=np.int32),H=h,Q=q,
                    H_plus_BQ=projected,fit_support_distance_m=d,
                    no_positive_fit_component=np.isinf(d),
                    graph_domain_extension=np.asarray(ids>=self.old_nodes),
                    graph_boundary_status='unresolved_until_final_domain_certificate',
                    attachment_uncertainty='not_assessed_at_node_query')

    def _edge_support(self, rows, t, seg):
        L=np.asarray(seg['length_m'],np.float64);u=seg['u'];v=seg['v']
        result=np.minimum(np.asarray(self.distance[u])+t*L,
                          np.asarray(self.distance[v])+(1-t)*L)
        for j,row in enumerate(rows):
            for entry in self.intervals[int(self.ptr[row]):int(self.ptr[row+1])]:
                a=float(entry['t0']);b=float(entry['t1'])
                direct=L[j]*max(a-t[j],0.,t[j]-b)
                if direct<result[j]: result[j]=direct
        return result

    def edge(self, rows, t, *, axes=(),cell: int|None=None,include_q=True):
        ids=_rows(rows,self.m,'segment row');t=np.asarray(t,dtype=np.float64)
        if (t.shape!=(len(ids),) or not np.isfinite(t).all() or
                np.any(t<0) or np.any(t>1)):
            raise ValueError('edge P1 arclength fraction outside [0,1]')
        seg=self.segments[ids];L=np.asarray(seg['length_m'])
        if not np.isfinite(L).all() or np.any(L<=0):
            raise ValueError('nonpositive original segment length')
        u=self.node(seg['u'],axes=axes,cell=cell,include_q=include_q)
        v=self.node(seg['v'],axes=axes,cell=cell,include_q=include_q)
        mix=lambda a,b:(1-t[:,None])*a+t[:,None]*b
        Hfield=mix(u['H'],v['H'])
        Qfield=mix(u['Q'],v['Q']) if u['Q'] is not None else None
        projected=mix(u['H_plus_BQ'],v['H_plus_BQ']) if cell is not None else None
        q_change=(v['Q']-u['Q'])/L[:,None] if Qfield is not None else None
        projected_change=((v['H_plus_BQ']-u['H_plus_BQ'])/L[:,None]
                          if cell is not None else None)
        support=self._edge_support(ids,t,seg)
        return dict(segment_row=ids,way_id=np.asarray(seg['way_id']).copy(),
            ordinal=np.asarray(seg['ordinal']).copy(),u_id=np.asarray(seg['u_id']).copy(),
            v_id=np.asarray(seg['v_id']).copy(),u=np.asarray(seg['u']).copy(),
            v=np.asarray(seg['v']).copy(),t=t.copy(),length_m=L.copy(),
            x0=np.asarray(seg['x0']).copy(),y0=np.asarray(seg['y0']).copy(),
            x1=np.asarray(seg['x1']).copy(),y1=np.asarray(seg['y1']).copy(),
            x=(1-t)*seg['x0']+t*seg['x1'],y=(1-t)*seg['y0']+t*seg['y1'],
            H_axes=u['H_axes'],H=Hfield,Q=Qfield,H_plus_BQ=projected,
            H_along_edge_change_per_m=(v['H']-u['H'])/L[:,None],
            Q_along_edge_change_per_m=q_change,
            H_plus_BQ_along_edge_change_per_m=projected_change,
            fit_support_distance_m=support,
            no_positive_fit_component=np.isinf(support),
            graph_domain_extension=ids>=self.old_segments,
            graph_boundary_status='unresolved_until_final_domain_certificate',
            attachment_uncertainty='not_assessed_at_segment_query',
            access=np.asarray(seg['access']).copy(),direction=np.asarray(seg['direction']).copy(),
            bridge=np.asarray(seg['bridge']).copy(),tunnel=np.asarray(seg['tunnel']).copy(),
            layer=np.asarray(seg['layer']).copy())

    def iter_edge_map(self, *, axes=(),cell=None,chunk_rows=8192):
        """Yield georeferenced edge midpoints and signed changes in bounded tiles."""
        if not 1<=chunk_rows<=65536:raise ValueError('bounded map tile required')
        for lo in range(0,self.m,chunk_rows):
            hi=min(lo+chunk_rows,self.m)
            yield self.edge(np.arange(lo,hi,dtype=np.int64),
                            np.full(hi-lo,.5,np.float64),axes=axes,cell=cell)

    def iter_node_map(self, *, axes=(),cell=None,chunk_rows=8192):
        """Yield original node rows in bounded EPSG:2056 tiles."""
        if not 1<=chunk_rows<=65536:raise ValueError('bounded map tile required')
        for lo in range(0,self.n,chunk_rows):
            hi=min(lo+chunk_rows,self.n)
            yield self.node(np.arange(lo,hi,dtype=np.int64),axes=axes,cell=cell)

    def _export_paths(self,path:Path):
        self._check_admission_identity()
        path=Path(path);sidecar=path.with_name(path.name+'.json')
        temporary=path.with_name(path.name+'.partial')
        sidecar_temp=sidecar.with_name(sidecar.name+'.partial')
        if any(p.exists() for p in (path,sidecar,temporary,sidecar_temp)):
            raise FileExistsError('map output or unbound partial already exists')
        path.parent.mkdir(parents=True,exist_ok=True)
        return path,sidecar,temporary,sidecar_temp

    def _finish_export(self,path,sidecar,temporary,sidecar_temp,metadata):
        self._check_admission_identity()
        with temporary.open('rb') as stream:os.fsync(stream.fileno())
        digest=_sha(temporary)
        receipt=dict(metadata,sha256=digest,source_binding=self._admission,
                     status='complete_source_bound')
        with sidecar_temp.open('x') as target:
            json.dump(receipt,target,sort_keys=True,indent=2,allow_nan=False)
            target.write('\n');target.flush();os.fsync(target.fileno())
        os.replace(temporary,path)
        os.replace(sidecar_temp,sidecar)
        return dict(receipt,receipt_path=str(sidecar))

    def export_node_parquet(self,path:Path,*,axes=(),q_axes=(),cell=None,chunk_rows=8192):
        """One versioned EPSG:2056 node table with continuous field values."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        axes=_axes(axes);q_axes=_q_axes(q_axes)
        path,sidecar,temporary,sidecar_temp=self._export_paths(path)
        writer=None
        try:
            for tile in self.iter_node_map(axes=axes,cell=cell,chunk_rows=chunk_rows):
                columns={k:tile[k] for k in ('node_row','original_node_id','x','y',
                    'fit_support_distance_m','no_positive_fit_component','graph_domain_extension')}
                columns['graph_boundary_status']=[tile['graph_boundary_status']] * len(tile['node_row'])
                columns['attachment_uncertainty']=[tile['attachment_uncertainty']] * len(tile['node_row'])
                for j,axis in enumerate(axes):
                    columns[f'H_{axis:04d}']=tile['H'][:,j]
                    if cell is not None:columns[f'H_plus_BQ_cell_{cell:02d}_{axis:04d}']=tile['H_plus_BQ'][:,j]
                for axis in q_axes:columns[f'Q_{axis:02d}']=tile['Q'][:,axis]
                table=pa.table(columns)
                if writer is None:
                    schema=table.schema.with_metadata({b'crs':b'EPSG:2056',
                        b'field':b'continuous_P1_at_original_OSM_nodes',
                        b'map_uncertainty':b'attachment_and_graph_boundary_not_certified'})
                    writer=pq.ParquetWriter(temporary,schema)
                writer.write_table(table)
            if writer is not None:writer.close();writer=None
            return self._finish_export(path,sidecar,temporary,sidecar_temp,
                dict(path=str(path),nodes=self.n,crs='EPSG:2056',
                     axes=list(axes),q_axes=list(q_axes),cell=cell))
        except Exception:
            if writer is not None:writer.close()
            temporary.unlink(missing_ok=True);sidecar_temp.unlink(missing_ok=True)
            raise

    def export_edge_parquet(self,path:Path,*,axes=(),q_axes=(),cell=None,chunk_rows=8192):
        """One versioned EPSG:2056 edge table; caller chooses original H axes."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        axes=_axes(axes);q_axes=_q_axes(q_axes)
        path,sidecar,temporary,sidecar_temp=self._export_paths(path)
        writer=None
        try:
            for tile in self.iter_edge_map(axes=axes,cell=cell,chunk_rows=chunk_rows):
                columns={k:tile[k] for k in ('segment_row','way_id','ordinal','u_id','v_id',
                    'length_m','x0','y0','x1','y1','x','y','fit_support_distance_m','no_positive_fit_component',
                    'graph_domain_extension','access','direction','bridge','tunnel','layer')}
                columns['graph_boundary_status']=[tile['graph_boundary_status']] * len(tile['segment_row'])
                columns['attachment_uncertainty']=[tile['attachment_uncertainty']] * len(tile['segment_row'])
                for j,axis in enumerate(axes):
                    columns[f'H_{axis:04d}']=tile['H'][:,j]
                    columns[f'H_change_per_m_{axis:04d}']=tile['H_along_edge_change_per_m'][:,j]
                    if cell is not None:columns[f'H_plus_BQ_cell_{cell:02d}_{axis:04d}']=tile['H_plus_BQ'][:,j]
                for axis in q_axes:columns[f'Q_{axis:02d}']=tile['Q'][:,axis]
                for axis in q_axes:
                    columns[f'Q_change_per_m_{axis:02d}']=tile['Q_along_edge_change_per_m'][:,axis]
                if cell is not None:
                    for j,axis in enumerate(axes):
                        columns[f'H_plus_BQ_cell_{cell:02d}_change_per_m_{axis:04d}']=(
                            tile['H_plus_BQ_along_edge_change_per_m'][:,j])
                table=pa.table(columns)
                if writer is None:
                    meta={b'crs':b'EPSG:2056',b'field':b'continuous_P1_on_original_OSM_segments',
                          b'map_uncertainty':b'attachment_and_graph_boundary_not_certified'}
                    schema=table.schema.with_metadata(meta)
                    writer=pq.ParquetWriter(temporary,schema)
                writer.write_table(table)
            if writer is not None:writer.close();writer=None
            return self._finish_export(path,sidecar,temporary,sidecar_temp,
                dict(path=str(path),segments=self.m,crs='EPSG:2056',
                     axes=list(axes),q_axes=list(q_axes),cell=cell))
        except Exception:
            if writer is not None:writer.close()
            temporary.unlink(missing_ok=True);sidecar_temp.unlink(missing_ok=True)
            raise
