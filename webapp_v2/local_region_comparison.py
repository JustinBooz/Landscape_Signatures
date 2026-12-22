"""Bounded Zürich5km hierarchy refit for the15km/5km Discoveries comparison.

The source field and its2,112 coordinates are unchanged. Only the set of
locations participating in the spatial Ward hierarchy changes. No smoothing,
new source weighting or vision-model fitting occurs in this instrument.
"""
from pathlib import Path
import gzip
import hashlib
import json
import shutil
import sys
import time

import numpy as np
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from prepare_region_explorer import SOURCE, CACHE as REGION_CACHE, MODEL, DISPLAY_VERSION, DISPLAY_RECIPE, city_colour_frame, display_palette, original_display_palette, compressed, write_json, sha

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'scripts/one_off'))
from multilevel_region_engine_20261009 import ward_hierarchy, cut_children, grid_adjacency

CACHE=Path('/media/jubooz/DISK_4/discoveries_local_regions_20261009')
REFERENCE=SOURCE/'regions/city-zurich/adaptive_00030'
MAP_ID='city-zurich-5km/adaptive_00030'
VERSION='bounded-full2112-ward-extent-v1'


def _binding():
    delivery=json.loads((REFERENCE/'DELIVERY_VERIFIED.json').read_text())
    package=json.loads((REFERENCE/'public/PACKAGE.json').read_text())
    assert delivery['complete'] and delivery['model']==MODEL==package['model']
    assert sha(REFERENCE/'public/PACKAGE.json')==delivery['inputs']['PACKAGE.json']
    assert sha(REFERENCE/'PRIMARY.json')==delivery['inputs']['PRIMARY.json']
    for name in ('field.npy','primary.npz','geometry.json'):
        path=REFERENCE/name
        assert sha(path)==package['sources'][str(path)]['sha256'],path
    return {'version':VERSION,'model':MODEL,'source_package_sha256':delivery['inputs']['PACKAGE.json'],
            'recipe_sha256':sha(__file__),'colour_basis_sha256':sha(SOURCE/'colour_frame/display_basis.npz'),
            'colour_display_version':DISPLAY_VERSION,
            'source_field_sha256':package['sources'][str(REFERENCE/'field.npy')]['sha256'],
            'source_primary_sha256':package['sources'][str(REFERENCE/'primary.npz')]['sha256'],
            'source_geometry_sha256':package['sources'][str(REFERENCE/'geometry.json')]['sha256'],
            'width_m':5000,'support_captures':30,'K_min':2,'K_max':500,
            'engine_sha256':sha(REPO/'scripts/one_off/multilevel_region_engine_20261009.py')}


def _centroids(values,children,labels):
    """Exact full-coordinate region means for every requested cut.

    Sum the finest500 groups once, then follow the final499 original tree
    merges. This avoids repeatedly summing all location profiles for each K.
    Labels use the engine's sorted active-node ordering at every cut.
    """
    count=len(values);maximum=len(np.unique(labels[-1]))
    finest=labels[-1]
    _,representatives=np.unique(finest,return_index=True)
    parent=np.arange(2*count-1,dtype=np.int64)
    for i,(left,right) in enumerate(children[:count-maximum]):
        parent[left]=parent[right]=count+i
    roots=[]
    for leaf in representatives:
        node=int(leaf)
        while parent[node]!=node:node=int(parent[node])
        roots.append(node)
    assert len(set(roots))==maximum
    sums=np.zeros((2*maximum-1,values.shape[1]),np.float64)
    masses=np.zeros(2*maximum-1,np.int64)
    np.add.at(sums,finest,values)
    masses[:maximum]=np.bincount(finest,minlength=maximum)
    aliases={node:i for i,node in enumerate(roots)}
    active=set(roots)
    yield maximum,sums[:maximum]/masses[:maximum,None]
    for i in range(count-maximum,len(children)-1):
        left,right=map(int,children[i]);a,b=aliases[left],aliases[right]
        new=count+i;slot=maximum+i-(count-maximum)
        sums[slot]=sums[a]+sums[b];masses[slot]=masses[a]+masses[b]
        aliases[new]=slot;active.remove(left);active.remove(right);active.add(new)
        ordered=np.array([aliases[node] for node in sorted(active)])
        yield len(active),sums[ordered]/masses[ordered,None]


def prepare_local_region_comparison():
    binding=_binding()
    public=CACHE/'public';meta_path=public/'map.json';receipt_path=CACHE/'COMPARISON_VERIFIED.json'
    if receipt_path.exists() and meta_path.exists():
        old=json.loads(receipt_path.read_text())
        if old['binding']==binding and sha(public/'map.bin.gz')==old['outputs']['map.bin.gz']:
            return json.loads(meta_path.read_text())
    started=time.time();CACHE.mkdir(parents=True,exist_ok=True);public.mkdir(parents=True,exist_ok=True)
    geometry=json.loads((REFERENCE/'geometry.json').read_text())
    source=np.load(REFERENCE/'primary.npz')
    all_cells=source['cells'];spacing=geometry['cell_m'];W=geometry['W'];H=geometry['H']
    e=geometry['x0']+(all_cells%W+.5)*spacing
    n=geometry['y0']+(all_cells//W+.5)*spacing
    ce,cn=geometry['center_e'],geometry['center_n']
    bounds=[ce-2500,cn-2500,ce+2500,cn+2500]
    selected=(e>=bounds[0])&(e<bounds[2])&(n>=bounds[1])&(n<bounds[3])
    cells=all_cells[selected]
    values=np.ascontiguousarray(np.load(REFERENCE/'field.npy',mmap_mode='r')[selected])
    assert values.shape==(10000,2112) and np.isfinite(values).all()
    graph=grid_adjacency(cells,H,W)
    assert connected_components(graph,directed=False)[0]==1
    with threadpool_limits(limits=2):
        tree=ward_hierarchy(values,cells,H,W,cell_m=spacing,bridge_mode='error')
        cuts=np.arange(2,501)
        result=cut_children(tree.children,len(cells),cuts)
        labels=np.stack([result[int(k)] for k in cuts]).astype('<u2')
        frame=city_colour_frame('city-zurich',REGION_CACHE)
        assert frame is not None
        basis=np.load(SOURCE/'colour_frame/display_basis.npz')
        old_palette=json.loads((REFERENCE/'public/palettes.json').read_text())['colour']
        national_frame={'centre':old_palette['projection_centre'],'scale':old_palette['scale']}
        palettes={};originals={};national_palettes={};clipped={};direct_error=0.0;centroid20=None
        for k,centroids in _centroids(values,tree.children,labels):
            projected=(centroids-basis['mean'])@basis['components'].T
            palettes[k],clipped[k]=display_palette(projected,frame)
            originals[k],_=original_display_palette(projected,national_frame)
            national_palettes[k],_=display_palette(projected,national_frame)
            if k==20:
                centroid20=centroids
                direct=np.stack([values[result[20]==r].mean(axis=0,dtype=np.float64) for r in range(20)])
                direct_error=float(np.max(np.abs(direct-centroids)))
                assert direct_error<1e-10
    assert set(palettes)==set(cuts)
    assert len(np.unique(result[20]))==20
    components20=[]
    for label in range(20):
        rows=np.flatnonzero(result[20]==label)
        components20.append(int(connected_components(graph[rows][:,rows],directed=False)[0]))
    assert components20==[1]*20
    finest=labels[-1];_,representatives=np.unique(finest,return_index=True)
    mapping=labels[:,representatives]
    for row,merge in zip(labels,mapping):assert np.array_equal(row,merge[finest])
    header=np.array([0x31584552,len(cells),len(cuts),cuts[-1]],dtype='<u4')
    payload=b''.join([header.tobytes(),cells.astype('<u4').tobytes(),finest.tobytes(),mapping.astype('<u2').tobytes(),
                      np.concatenate([palettes[int(k)].ravel() for k in cuts]).tobytes()])
    compressed(public/'map.bin.gz',payload)
    compressed(public/'original_palette.bin.gz',np.concatenate([originals[int(k)].ravel() for k in cuts]).tobytes())
    compressed(public/'national_palette.bin.gz',np.concatenate([national_palettes[int(k)].ravel() for k in cuts]).tobytes())
    back=gzip.decompress((public/'map.bin.gz').read_bytes())
    assert back==payload
    read_header=np.frombuffer(back,dtype='<u4',count=4)
    count=int(read_header[1]);offset=16+4*count
    back_finest=np.frombuffer(back,dtype='<u2',count=count,offset=offset);offset+=2*count
    back_mapping=np.frombuffer(back,dtype='<u2',count=len(cuts)*500,offset=offset).reshape(len(cuts),500)
    for expected,merge in zip(labels,back_mapping):assert np.array_equal(expected,merge[back_finest])
    np.save(CACHE/'field.npy',values)
    np.save(CACHE/'profiles_K0020.npy',centroid20)
    np.savez_compressed(CACHE/'primary.npz',cells=cells,children=tree.children,distances=tree.distances,K=cuts,labels=labels,
                        source_indices=np.flatnonzero(selected),radius=source['radius'][selected],support=source['support'][selected],observed=source['observed'][selected])
    package={'schema':'bounded-window-region-comparison-v1','binding':binding,'cells':len(cells),'core_bounds':bounds,
             'source_scope':'city-zurich','scope':'city-zurich-5km','K':[2,500],
             'meaning':'Independent 5 km contiguous hierarchy over the exact subset of the verified 15 km field. Profile estimation and physical support are unchanged.',
             'outputs':{'map.bin.gz':sha(public/'map.bin.gz'),'original_palette.bin.gz':sha(public/'original_palette.bin.gz'),
                        'national_palette.bin.gz':sha(public/'national_palette.bin.gz'),
                        'primary.npz':sha(CACHE/'primary.npz'),'field.npy':sha(CACHE/'field.npy')},
             'diagnostics':'pending (not performed for bounded extent comparison)'}
    write_json(public/'PACKAGE.json',package)
    verification={'schema':'bounded-window-comparison-verification-v1','complete':True,'binding':binding,
                  'checks':{'all_2112_coordinates_preserved':True,'source_subset_identity':True,'tree_complete':tree.children.shape==(9999,2),
                            'source_component_count':1,'bridges':tree.bridges,'K20_nonempty_regions':20,'K20_components':components20,
                            'K20_full_coordinate_direct_mean_max_abs_error':direct_error,'all_saved_cuts_exact_binary_roundtrip':499,
                            'same_frozen15km_city_colour_frame':True},
                  'outputs':package['outputs'],'seconds':time.time()-started,
                  'meaning':'Implementation and serialization checks for this bounded refit; no bootstrap, source-removal or human-perception validation.'}
    write_json(receipt_path,verification);shutil.copy2(receipt_path,public/'COMPARISON_VERIFIED.json')
    sides=(2*source['radius'][selected]+1)*spacing
    meta={'id':MAP_ID,'scope':'city-zurich-5km','name':'Zürich','family':'adaptive','level':30,'model':MODEL,
          'local_extent_refit':True,'parent_scope':'city-zurich','fit_extent_m':5000,
          'bounds':geometry['bounds'],'core_bounds':bounds,'width':W,'height':H,'analysis_spacing_m':spacing,
          'scale_m':float(np.median(sides)),'scale_label':'At least 30 captures · independently refitted 5 km window',
          'cuts':[2,500],'cells':len(cells),'file':MAP_ID+'/map.bin.gz','sha256':sha(public/'map.bin.gz'),
          'bytes':(public/'map.bin.gz').stat().st_size,'original_palette_file':MAP_ID+'/original_palette.bin.gz',
          'original_palette_sha256':sha(public/'original_palette.bin.gz'),'colour':old_palette,
          'national_palette_file':MAP_ID+'/national_palette.bin.gz','national_palette_sha256':sha(public/'national_palette.bin.gz'),
          'national_colour_display':{**national_frame,'display_recipe':DISPLAY_RECIPE},
          'colour_display':{**frame,'display_recipe':DISPLAY_RECIPE,'gamut_compressed_regions_by_cut':[clipped[int(k)] for k in cuts]},
          'display_revision':DISPLAY_VERSION+':'+frame['revision'],'package_sha256':sha(public/'PACKAGE.json'),
          'verification_sha256':sha(public/'COMPARISON_VERIFIED.json'),
          'verification_file':MAP_ID+'/COMPARISON_VERIFIED.json','source_package':str(REFERENCE/'public/PACKAGE.json'),
          'source_package_sha256':binding['source_package_sha256'],
          'verification_scope':verification['meaning'],'delivery_verified':False,'bounded_comparison_checked':True,
          'diagnostics':package['diagnostics'],'checks':verification['checks'],
          'display':'Saved 5 km refit regional membership at actual photographed positions. The input field and shared 15 km city colour frame are unchanged.'}
    write_json(meta_path,meta)
    return meta


def package_local_region_comparison(stage):
    meta=prepare_local_region_comparison()
    directory=Path(stage)/'atlas/region_explorer'
    index_path=directory/'index.json'
    index=json.loads(index_path.read_text())
    assert index['model']==MODEL
    destination=directory/MAP_ID
    destination.mkdir(parents=True,exist_ok=True)
    for name in ('map.bin.gz','map.json','original_palette.bin.gz','national_palette.bin.gz','PACKAGE.json','COMPARISON_VERIFIED.json'):
        shutil.copy2(CACHE/'public'/name,destination/name)
    index['maps']=[m for m in index['maps'] if m['id']!=MAP_ID]+[meta]
    index['derived_comparison_count']=sum(bool(m.get('local_extent_refit')) for m in index['maps'])
    index['revision']=hashlib.sha256(json.dumps([(m['id'],m['sha256']) for m in index['maps']],separators=(',',':')).encode()).hexdigest()[:16]
    write_json(index_path,index)
    return {'id':MAP_ID,'cuts':[2,500],'extent_m':5000,'cells':meta['cells'],'local_extent_refit':True}


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--stage',type=Path);args=parser.parse_args()
    result=package_local_region_comparison(args.stage) if args.stage else prepare_local_region_comparison()
    print(json.dumps({k:result[k] for k in ('id','cells','local_extent_refit')}))
