"""Pre-outcome geometry preflight for G1 regional metric-graph assembly.

The retained graph may contain parallel OSM ways. This script stops before FEM
assembly when the current primitive cannot represent them without changing
edge identity or topology. It never reads visual outcomes or fits a basis.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np


N = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230')
G = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/pedestrian_graph_model_20270101/g1')


def assemble_metric_block(edge_ids, segments, nodes, observation_edges, observation_measures,
                          max_element_m=50.0):
    """Subdivide caller-supplied physical edges without changing their topology.

    This API applies no access, road-class, direction, or barrier policy. Each
    supplied original edge keeps its ID and attributes. Parallel endpoint pairs
    receive edge-specific interior nodes, even when their XY coincides. The
    caller owns domain selection and passes every observation it needs mapped.
    ``max_element_m`` controls numerical FEM approximation only.
    """
    edge_ids = np.asarray(edge_ids, np.int32)
    observation_edges = np.asarray(observation_edges, np.int32)
    observation_measures = np.asarray(observation_measures, np.float64)
    if edge_ids.ndim != 1 or len(np.unique(edge_ids)) != len(edge_ids):
        raise ValueError('edge_ids must be unique original edge indices')
    if observation_edges.shape != observation_measures.shape:
        raise ValueError('observation edge/measure shape differs')
    if not np.isfinite(max_element_m) or max_element_m <= 0:
        raise ValueError('max_element_m must be positive')
    seg = segments[edge_ids]
    if np.any(~np.isfinite(seg['length_m'])) or np.any(seg['length_m'] <= 0):
        raise ValueError('nonpositive physical edge length')
    ordered = np.argsort(edge_ids)
    sorted_edges = edge_ids[ordered]
    pos = np.searchsorted(sorted_edges, observation_edges)
    valid = (pos < len(sorted_edges)) & (sorted_edges[np.minimum(pos, len(sorted_edges)-1)] == observation_edges)
    if not np.all(valid):
        raise ValueError(f'{int(np.sum(~valid))} observations have no supplied physical edge')
    original_edge_pos = ordered[pos]
    if np.any(observation_measures < -1e-7) or np.any(observation_measures > seg['length_m'][original_edge_pos]+1e-7):
        raise ValueError('observation measure outside original physical edge')
    physical_nodes = np.unique(np.r_[seg['u'], seg['v']]).astype(np.int32)
    original_u = np.searchsorted(physical_nodes, seg['u']).astype(np.int32)
    original_v = np.searchsorted(physical_nodes, seg['v']).astype(np.int32)
    pair = np.sort(np.column_stack((original_u,original_v)),axis=1)
    _, inv, multiplicity = np.unique(pair,axis=0,return_inverse=True,return_counts=True)
    parallel = multiplicity[inv] > 1
    pieces = np.maximum(np.ceil(seg['length_m']/max_element_m).astype(np.int32),
                        np.where(parallel,2,1))
    edge_start = np.r_[0,np.cumsum(pieces,dtype=np.int64)]
    inner_start = np.r_[0,np.cumsum(pieces-1,dtype=np.int64)]
    n_orig = len(physical_nodes)
    n_nodes = n_orig + int(inner_start[-1])
    n_edges = int(edge_start[-1])
    node_xy = np.empty((n_nodes,2),np.float64)
    node_xy[:n_orig,0] = nodes['x'][physical_nodes]
    node_xy[:n_orig,1] = nodes['y'][physical_nodes]
    node_osm_id = np.full(n_nodes,-1,np.int64)
    node_osm_id[:n_orig] = nodes['node_id'][physical_nodes]
    node_original_index = np.full(n_nodes,-1,np.int32)
    node_original_index[:n_orig] = physical_nodes
    node_parent_edge = np.full(n_nodes,-1,np.int32)
    node_parent_fraction = np.full(n_nodes,np.nan,np.float64)
    endpoints = np.empty((n_edges,2),np.int32)
    lengths = np.empty(n_edges,np.float64)
    parent_edge = np.empty(n_edges,np.int32)
    parent_fraction_start = np.empty(n_edges,np.float64)
    for j in range(len(edge_ids)):
        k = int(pieces[j]); e0 = int(edge_start[j]); v0 = n_orig+int(inner_start[j])
        if k > 1:
            frac = np.arange(1,k,dtype=np.float64)/k
            sl = slice(v0,v0+k-1)
            node_xy[sl,0] = seg['x0'][j] + frac*(seg['x1'][j]-seg['x0'][j])
            node_xy[sl,1] = seg['y0'][j] + frac*(seg['y1'][j]-seg['y0'][j])
            node_parent_edge[sl] = edge_ids[j]
            node_parent_fraction[sl] = frac
        vertices = np.r_[original_u[j],np.arange(v0,v0+k-1,dtype=np.int32),original_v[j]]
        endpoints[e0:e0+k,0] = vertices[:-1]
        endpoints[e0:e0+k,1] = vertices[1:]
        lengths[e0:e0+k] = seg['length_m'][j]/k
        parent_edge[e0:e0+k] = edge_ids[j]
        parent_fraction_start[e0:e0+k] = np.arange(k,dtype=np.float64)/k
    canonical = np.sort(endpoints,axis=1)
    if np.any(canonical[:,0] == canonical[:,1]) or len(np.unique(canonical,axis=0)) != len(canonical):
        raise AssertionError('Subdivision failed to resolve loops/parallel mesh elements')
    measure = np.clip(observation_measures,0,seg['length_m'][original_edge_pos])
    scaled = measure/seg['length_m'][original_edge_pos]*pieces[original_edge_pos]
    piece = np.minimum(np.floor(scaled).astype(np.int32),pieces[original_edge_pos]-1)
    obs_edge = (edge_start[original_edge_pos]+piece).astype(np.int32)
    obs_fraction = np.clip(scaled-piece,0,1)
    original_fraction = measure/seg['length_m'][original_edge_pos]
    projected_xy = np.column_stack((seg['x0'][original_edge_pos] + original_fraction*(seg['x1'][original_edge_pos]-seg['x0'][original_edge_pos]),
                                    seg['y0'][original_edge_pos] + original_fraction*(seg['y1'][original_edge_pos]-seg['y0'][original_edge_pos])))
    check_xy = node_xy[endpoints[obs_edge,0]]*(1-obs_fraction[:,None]) + node_xy[endpoints[obs_edge,1]]*obs_fraction[:,None]
    if len(check_xy) and np.max(np.linalg.norm(check_xy-projected_xy,axis=1)) > 1e-6:
        raise AssertionError('Attachment interpolation changed physical position')
    return dict(node_xy=node_xy,node_osm_id=node_osm_id,node_original_index=node_original_index,
                node_parent_edge=node_parent_edge,node_parent_fraction=node_parent_fraction,
                endpoints=endpoints,length_m=lengths,parent_edge=parent_edge,
                parent_fraction_start=parent_fraction_start,
                original_edge_id=edge_ids,original_edge_access=seg['access'],
                original_edge_direction=seg['direction'],original_edge_bridge=seg['bridge'],
                original_edge_tunnel=seg['tunnel'],original_edge_layer=seg['layer'],
                original_edge_length_m=seg['length_m'],edge_start=edge_start,
                observation_original_edge=observation_edges,observation_original_measure_m=measure,
                observation_mesh_edge=obs_edge,observation_mesh_fraction=obs_fraction,
                observation_projected_xy=projected_xy,
                parallel_original_edges=int(np.sum(parallel)),max_element_m=float(max_element_m))


def assert_small_cases(segment_dtype, node_dtype):
    seg=np.zeros(2,dtype=segment_dtype)
    seg['u']=[0,0];seg['v']=[1,1]
    seg['x0']=[0,0];seg['y0']=[0,0];seg['x1']=[10,10];seg['y1']=[0,0]
    seg['length_m']=[10,12]
    nodes=np.zeros(2,dtype=node_dtype)
    nodes['node_id']=[101,102];nodes['x']=[0,10]
    m=assemble_metric_block(np.array([0,1]),seg,nodes,np.array([0,1,1]),
                            np.array([5.,6.,12.]),max_element_m=50)
    assert len(m['endpoints'])==4 and len(m['node_xy'])==4
    assert m['endpoints'][0,1] != m['endpoints'][2,1]  # distinct coincident interiors
    assert np.array_equal(m['observation_mesh_edge'],[1,3,3])
    assert np.allclose(m['observation_mesh_fraction'],[0,0,1])
    assert np.allclose(m['observation_projected_xy'],[[5,0],[5,0],[10,0]])
    assert np.allclose(m['length_m'],[5,5,6,6])  # different physical path lengths retained


def assemble_fixtures(n=N,g=G):
    """Exercise the generic loader on historical public-filtered fixtures only."""
    start=time.monotonic()
    region_paths=[g/'regions'/f'anchor_{i:02d}.npz' for i in range(16)]
    binding_path=g/'cache_binding.json'
    catalog_path=n/'catalog/catalog.parquet'
    paths=[n/'graph/segments.npy',n/'graph/nodes.npy',binding_path,catalog_path,*region_paths]
    binding=json.loads(binding_path.read_text())
    selected={x['stream']:x for x in binding['caches'] if x.get('selected_for_fit') or x.get('selected_for_validation')}
    for x in selected.values(): paths.append(Path(x['files']['coords']['path']))
    sizes={str(p):p.stat().st_size for p in paths}
    graph=np.load(n/'graph/segments.npy',mmap_mode='r')
    nodes=np.load(n/'graph/nodes.npy',mmap_mode='r')
    assert_small_cases(graph.dtype,nodes.dtype)
    cache_xy={name:np.load(spec['files']['coords']['path'],mmap_mode='r') for name,spec in selected.items()}
    import pyarrow.parquet as pq
    table=pq.read_table(catalog_path,columns=['capture_e','capture_n'])
    e=table['capture_e'].to_numpy(); north=table['capture_n'].to_numpy()
    out=g/'geometry';out.mkdir(parents=True,exist_ok=True)
    reports=[]; edge_rows=0; node_rows=0; output_bytes=0
    for i,path in enumerate(region_paths):
        with np.load(path) as z:
            edge_ids=z['graph_edge_index'];obs_edges=z['edge_index'];measure=z['measure_m']
            cat_rows=z['catalog_row'];stream=z['cache_stream'];cache_rows=z['cache_row'];offset=z['offset_m']
            capture_ids=z['capture_id'];track=z['track']
        mesh=assemble_metric_block(edge_ids,graph,nodes,obs_edges,measure,max_element_m=50)
        capture_xy=np.column_stack((e[cat_rows],north[cat_rows]))
        for name,code in [('fit',0),('selection',1)]:
            mask=stream==code
            if np.any(mask):
                exact=cache_xy[name][cache_rows[mask]]
                if np.max(np.linalg.norm(capture_xy[mask]-exact,axis=1))>1e-6:
                    raise RuntimeError(f'cached capture XY differs from catalog in anchor {i}')
                capture_xy[mask]=exact
        projected_offset=np.linalg.norm(capture_xy-mesh['observation_projected_xy'],axis=1)
        max_offset_error=float(np.max(np.abs(projected_offset-offset))) if len(offset) else 0.0
        if max_offset_error>1e-5:
            raise RuntimeError(f'attachment interpolation offset differs in anchor {i}: {max_offset_error}')
        edge_rows+=len(edge_ids)
        node_rows+=int(np.sum(mesh['node_original_index']>=0))
        mesh_arrays={k:v for k,v in mesh.items() if isinstance(v,np.ndarray)}
        mesh_arrays.update(observation_capture_id=capture_ids,observation_track=track,
                           observation_capture_xy=capture_xy,observation_offset_m=offset)
        saved=out/f'anchor_{i:02d}_j_mesh.npz'
        np.savez_compressed(saved,**mesh_arrays)
        output_bytes+=saved.stat().st_size
        reports.append(dict(anchor=i,fixture_policy='historical_public_filtered_not_national_body_proxy',
                            original_edges=int(len(edge_ids)),original_nodes=int(np.sum(mesh['node_original_index']>=0)),
                            numerical_edges=int(len(mesh['endpoints'])),numerical_nodes=int(len(mesh['node_xy'])),
                            parallel_original_edges=int(mesh['parallel_original_edges']),
                            observations=int(len(obs_edges)),max_offset_reconstruction_error_m=max_offset_error,
                            output=str(saved),bytes=saved.stat().st_size))
    logical=(edge_rows*graph.dtype.itemsize+node_rows*nodes.dtype.itemsize+
             sizes[str(catalog_path)]+sum(sizes[str(p)] for p in region_paths)+
             sum(sizes[str(Path(x['files']['coords']['path']))] for x in selected.values()))
    if logical>1_000_000_000:
        raise RuntimeError(f'fixture metadata read estimate {logical:,} exceeds 1GB')
    report=dict(schema='g1_generic_metric_block_fixture/1',status='geometry_assembled_no_basis_or_fit',
                policy='Generic caller-supplied edges: no foot, road class, vehicle direction, or barrier admission filter.',
                historical_fixture_caveat='These 16 supplied regional edge/observation sets were previously public-filtered. They are implementation/resource fixtures only, not the new all-road national domain.',
                mesh_rule='Unique interior nodes on each parallel original edge; all original edges longer than 50m subdivided into <=50m numerical elements. 50m is an initial FEM mesh choice, not empirical resolution; 25m refinement is later.',
                retained_preflight=str(g/'geometry_qualification.json'),
                territories=reports,
                totals=dict(original_edges=sum(x['original_edges'] for x in reports),
                            numerical_edges=sum(x['numerical_edges'] for x in reports),
                            original_nodes=sum(x['original_nodes'] for x in reports),
                            numerical_nodes=sum(x['numerical_nodes'] for x in reports),
                            observations=sum(x['observations'] for x in reports),
                            output_bytes=output_bytes),
                bytes=dict(input_stat_sizes=sizes,indexed_graph_edge_rows=edge_rows,
                           indexed_node_rows=node_rows,conservative_logical_metadata_bytes=logical,
                           physical_io_metered=False),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                wall_seconds=time.monotonic()-start,outcome_payloads_read=False,
                outstanding=['All-road national domain and attachment still require a separate census.',
                             'No eigenbasis, training, or visual outcome read has occurred.'])
    (g/'geometry_assembly.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(status=report['status'],totals=report['totals'],logical_bytes=logical,
                          peak_rss_kib=report['peak_rss_kib'],wall_seconds=report['wall_seconds'])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--national', type=Path, default=N)
    parser.add_argument('--g1', type=Path, default=G)
    args = parser.parse_args()
    start = time.monotonic()
    graph_path = args.national / 'graph'
    binding_path = args.g1 / 'regions_binding.json'
    region_paths = [args.g1 / 'regions' / f'anchor_{i:02d}.npz' for i in range(16)]
    paths = [graph_path/'segments.npy', graph_path/'nodes.npy', binding_path, *region_paths]
    sizes = {str(p): p.stat().st_size for p in paths}
    binding = json.loads(binding_path.read_text())
    if binding['status'] != 'complete' or len(binding['territories']) != 16:
        raise RuntimeError('Regional metadata binding incomplete')
    segments = np.load(graph_path/'segments.npy', mmap_mode='r')
    nodes = np.load(graph_path/'nodes.npy', mmap_mode='r')
    reports = []
    charged_edge_rows = 0
    charged_node_rows = 0
    for i, path in enumerate(region_paths):
        with np.load(path) as z:
            edge_ids = z['graph_edge_index']
            node_ids = z['graph_node_index']
            attached = z['edge_index']
            roles = z['track']
        seg = segments[edge_ids]
        local_nodes = nodes[node_ids]
        charged_edge_rows += len(seg)
        charged_node_rows += len(local_nodes)
        pairs = np.sort(np.column_stack((seg['u'], seg['v'])), axis=1)
        _, inverse, multiplicity = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
        parallel = np.flatnonzero(multiplicity > 1)
        different_lengths = 0
        different_ways = 0
        different_access_tags = 0
        attached_parallel = 0
        examples = []
        for pair_number in parallel:
            ix = np.flatnonzero(inverse == pair_number)
            if np.ptp(seg['length_m'][ix]) > 1e-6:
                different_lengths += 1
            if len(np.unique(seg['way_id'][ix])) > 1:
                different_ways += 1
            tags = np.column_stack((seg['bridge'][ix], seg['tunnel'][ix], seg['layer'][ix]))
            if len(np.unique(tags,axis=0)) > 1:
                different_access_tags += 1
            captures = np.flatnonzero(np.isin(attached, edge_ids[ix]))
            attached_parallel += len(captures)
            if len(examples) < 3:
                examples.append(dict(edge_index=edge_ids[ix].astype(int).tolist(),
                                     way_id=seg['way_id'][ix].astype(int).tolist(),
                                     length_m=seg['length_m'][ix].astype(float).tolist(),
                                     attached_capture_count=int(len(captures)),
                                     attached_tracks={str(int(k)): int(np.sum(roles[captures] == k))
                                                      for k in range(4)}))
        # Coincident coordinates may encode distinct vertically separated nodes.
        # They are reported, never connected merely by Euclidean coincidence.
        xy = np.column_stack((local_nodes['x'],local_nodes['y']))
        coincident_xy_extra = int(len(xy) - len(np.unique(xy,axis=0)))
        reports.append(dict(anchor=i,role='development' if i % 2 == 0 else 'sealed_final',
                            graph_edges=int(len(edge_ids)),graph_nodes=int(len(node_ids)),
                            parallel_endpoint_pairs=int(len(parallel)),
                            parallel_excess_edges=int(np.sum(multiplicity[parallel]-1)),
                            parallel_pairs_different_length_gt_1e6_m=int(different_lengths),
                            parallel_pairs_distinct_way_ids=int(different_ways),
                            parallel_pairs_distinct_bridge_tunnel_layer=int(different_access_tags),
                            attached_capture_count_on_parallel_edges=int(attached_parallel),
                            coincident_xy_extra_nodes=int(coincident_xy_extra),
                            examples=examples))
    # This is a selected-row charge. The full 3.1 GB segment array was not
    # scanned; the same array length was checked through its NPY header.
    logical = (charged_edge_rows*segments.dtype.itemsize +
               charged_node_rows*nodes.dtype.itemsize +
               sum(sizes[str(p)] for p in region_paths) + sizes[str(binding_path)])
    blocked = any(x['parallel_endpoint_pairs'] for x in reports)
    result = dict(schema='g1_geometry_preflight/1',
                  status='blocked_primitive_parallel_edges' if blocked else 'ready_for_assembly',
                  division=dict(development_even=list(range(0,16,2)),sealed_final_odd=list(range(1,16,2))),
                  primitive='MetricGraphSPDE rejects duplicate undirected edge endpoints before FEM assembly',
                  decision='Preserve true parallel edges and their original IDs; no topology-changing collapse or synthetic junction.',
                  territories=reports,
                  totals=dict(parallel_pairs=sum(x['parallel_endpoint_pairs'] for x in reports),
                              parallel_excess_edges=sum(x['parallel_excess_edges'] for x in reports),
                              anchors_with_parallel=sum(bool(x['parallel_endpoint_pairs']) for x in reports),
                              attached_captures_on_parallel_edges=sum(x['attached_capture_count_on_parallel_edges'] for x in reports)),
                  bytes=dict(input_file_sizes=sizes,indexed_segment_rows_charged=charged_edge_rows,
                             indexed_node_rows_charged=charged_node_rows,
                             conservative_logical_read_bytes=logical,full_segment_array_scanned=False,
                             physical_io_metered=False),
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  wall_seconds=time.monotonic()-start,
                  outcome_payloads_read=False,
                  outstanding=['Metric graph primitive needs reviewed multiedge handling before J FEM mesh.',
                               'J0 sparse proximity control and common observation interpolation remain unassembled.',
                               'No eigenbasis, field model, or visual fit was run.'])
    path = args.g1/'geometry_qualification.json'
    path.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(status=result['status'],totals=result['totals'],
                          logical_bytes=logical,receipt=str(path))))


if __name__ == '__main__':
    import sys
    if '--assemble-fixtures' in sys.argv:
        sys.argv.remove('--assemble-fixtures')
        assemble_fixtures()
    else:
        main()
