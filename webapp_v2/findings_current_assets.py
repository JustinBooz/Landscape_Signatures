"""Small explanatory figures made only from verified current-model outputs.

Membership is never refitted here. Region figures colour actual capture points;
axis-ranking figures reuse the same full-coordinate variance as the Atlas.
"""
from pathlib import Path
import gzip, hashlib, json, shutil
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import rankdata

MODEL='9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
REGIONS=Path('/media/jubooz/DISK_4/multilevel_region_explorer_20261009')
MAPS=Path('/media/jubooz/DISK_4/multilevel_maps_500m_20261009')
CACHE=Path('/media/jubooz/DISK_4/current_findings_figures_distribution_20261012')
DISTRIBUTION=Path('/media/jubooz/DISK_4/distribution_recurrence_20261012')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':')))

def read_region(meta,cut=20,root=REGIONS):
    assert meta['cuts'][0] <= cut <= meta['cuts'][1]
    raw=gzip.decompress((root/meta['file']).read_bytes())
    magic,count,ncuts,finest=np.frombuffer(raw,dtype='<u4',count=4)
    checked=meta.get('delivery_verified') or (meta.get('local_extent_refit') and meta.get('bounded_comparison_checked'))
    assert magic==0x31584552 and checked and meta['model']==MODEL
    off=16;cells=np.frombuffer(raw,dtype='<u4',count=count,offset=off);off+=count*4
    fine=np.frombuffer(raw,dtype='<u2',count=count,offset=off);off+=count*2
    mapping=np.frombuffer(raw,dtype='<u2',count=ncuts*finest,offset=off).reshape(ncuts,finest);off+=ncuts*finest*2
    palette=np.frombuffer(raw,dtype='u1',offset=off).reshape(-1,3)
    colours=palette[sum(range(2,cut)):sum(range(2,cut))+cut]
    labels=mapping[cut-2,fine]
    lookup=np.full(meta['width']*meta['height'],-1,np.int32);lookup[cells]=labels
    return lookup,colours

def read_points(index,root=REGIONS):
    blocks=[]
    for part in index['parts']:
        raw=gzip.decompress((root/part['file']).read_bytes())
        xy=np.frombuffer(raw,dtype='<f4').reshape(-1,2)
        assert len(xy)==part['points']
        blocks.append(xy)
    result=np.concatenate(blocks)
    assert len(result)==index['captures']
    return result

def draw_points(xy,colours,bbox,path,width=1500):
    """One screen footprint per actual point; shared pixels average display RGB."""
    west,south,east,north=bbox;height=round(width*(north-south)/(east-west))
    take=(xy[:,0]>=west)&(xy[:,0]<east)&(xy[:,1]>=south)&(xy[:,1]<north)
    points=xy[take];colour=colours[take]
    px=((points[:,0]-west)/(east-west)*width).astype(int)
    py=((north-points[:,1])/(north-south)*height).astype(int)
    valid=(px>=0)&(px<width)&(py>=0)&(py<height)&np.all(colour>=0,axis=1)
    flat=py[valid]*width+px[valid];counts=np.bincount(flat,minlength=width*height)
    rgb=np.zeros((width*height,3),np.uint8)
    for ch in range(3):
        sums=np.bincount(flat,weights=colour[valid,ch],minlength=width*height)
        rgb[:,ch]=np.rint(sums/np.maximum(counts,1))
    Image.fromarray(rgb.reshape(height,width,3)).save(path,'WEBP',lossless=True,method=5)
    return int(valid.sum())

def region_point_colours(xy,meta,cut=20,root=REGIONS):
    lookup,palette=read_region(meta,cut,root)
    west,south,east,north=meta['bounds'];spacing=meta['analysis_spacing_m']
    cols=np.floor((xy[:,0]-west)/spacing).astype(int);rows=np.floor((xy[:,1]-south)/spacing).astype(int)
    valid=(cols>=0)&(cols<meta['width'])&(rows>=0)&(rows<meta['height'])
    labels=np.full(len(xy),-1,int);labels[valid]=lookup[rows[valid]*meta['width']+cols[valid]]
    colours=np.full((len(xy),3),-1,np.int16);covered=labels>=0;colours[covered]=palette[labels[covered]]
    return colours

def rankings(cities):
    frame=pd.read_parquet(MAPS/'cells.parquet',columns=['e','n'])
    values=np.load(MAPS/'observed.npy',mmap_mode='r');assert values.shape==(len(frame),2112)
    windows=[('national','Across Switzerland',None,None)]
    for key,name,scope,width in [('zurich15','Zürich · 15 km','city-zurich',15000),('zurich5','Zürich · 5 km','city-zurich',5000),('bern5','Bern · 5 km','city-bern',5000)]:
        bounds=cities[scope]['core_bounds'];centre=[(bounds[0]+bounds[2])/2,(bounds[1]+bounds[3])/2]
        windows.append((key,name,centre,width))
    result=[]
    for key,name,centre,width in windows:
        selected=np.arange(len(frame)) if centre is None else np.flatnonzero((np.abs(frame.e-centre[0])<width/2)&(np.abs(frame.n-centre[1])<width/2))
        sums=np.zeros(2112);squares=np.zeros(2112)
        for start in range(0,len(selected),4096):
            x=np.asarray(values[selected[start:start+4096]],np.float64);sums+=x.sum(0);squares+=(x*x).sum(0)
        variance=np.maximum(0,squares/len(selected)-(sums/len(selected))**2)
        order=np.argsort(-variance,kind='stable')
        result.append({'id':key,'name':name,'areas':len(selected),'centre':centre,'width_m':width,
                       'axes':[{'axis':int(i+1),'share':float(variance[i]/variance.sum())} for i in order[:6]],
                       'total_variance':float(variance.sum())})
    return result

def package_findings_figures(stage):
    CACHE.mkdir(parents=True,exist_ok=True)
    region_root=Path(stage)/'atlas/region_explorer'
    index=json.loads((region_root/'index.json').read_text());assert index['model']==MODEL
    selected={m['scope']:m for m in index['maps'] if m['id'] in ['national/gaussian_00001','city-zurich/adaptive_00030','city-zurich-5km/adaptive_00030','city-bern/adaptive_00030']}
    assert set(selected)=={'national','city-zurich','city-zurich-5km','city-bern'}
    point_index=json.loads((region_root/'points/POINTS.json').read_text());assert point_index['model']==MODEL
    binding={'recipe':sha(__file__),'regions':{key:value['sha256'] for key,value in selected.items()},
             'points':sha(region_root/'points/POINTS.json'),'source_identity':sha(MAPS/'identity.json'),
             'distribution_resemblance':sha(DISTRIBUTION/'DISTRIBUTION_RECURRENCE.json')}
    old=json.loads((CACHE/'FIGURES.json').read_text()) if (CACHE/'FIGURES.json').exists() else {}
    if old.get('binding')==binding and all((CACHE/item['file']).exists() and sha(CACHE/item['file'])==item['sha256'] for item in old.get('figures',{}).values()):
        receipt=old
    else:
        points=read_points(point_index,region_root);figures={}
        for scope,meta in selected.items():
            widths=[None] if scope=='national' else ([15000] if scope=='city-zurich' else [5000])
            cut=meta['cuts'][1] if scope=='national' else 20
            colours=region_point_colours(points,meta,cut,region_root)
            for width in widths:
                bbox=meta['bounds'] if width is None else meta['core_bounds']
                if width is not None:
                    x,y=(bbox[0]+bbox[2])/2,(bbox[1]+bbox[3])/2
                    bbox=[x-width/2,y-width/2,x+width/2,y+width/2]
                name=scope+('' if width is None or scope=='city-zurich-5km' else '-'+str(width//1000)+'km')
                path=CACHE/(name+'.webp');count=draw_points(points,colours,bbox,path,width=1500 if scope=='national' else 1100)
                figures[name]={'file':path.name,'sha256':sha(path),'point_observations':count,'bounds':bbox,
                               'source_map':meta['id'],'cut':cut,'analysis_spacing_m':meta['analysis_spacing_m'],
                               'verification_sha256':meta['verification_sha256'],'source_package_sha256':meta['package_sha256']}
        cells=pd.read_parquet(MAPS/'cells.parquet',columns=['e','n'])
        with np.load(DISTRIBUTION/'recurrence_distribution.npz') as recurrence:
            ri=int(np.flatnonzero(recurrence['radii']==50000)[0]);ki=int(np.flatnonzero(recurrence['neighbor_ranks']==20)[0])
            distance=recurrence['distance'][:,ri,ki];valid_distance=np.isfinite(distance);assert valid_distance.sum()>1
        scores=1-(rankdata(distance[valid_distance],method='average')-1)/(valid_distance.sum()-1)
        stops=np.array([[85,64,95],[125,108,148],[167,180,198],[214,217,170],[234,207,104]],float)
        cell_colours=np.full((len(cells),3),-1.,dtype=float)
        cell_colours[valid_distance]=np.column_stack([np.interp(scores,np.linspace(0,1,5),stops[:,i]) for i in range(3)])
        field_root=Path(stage)/'atlas/homogeneity_field'
        field=json.loads((field_root/'HOMOGENEITY_FIELD.json').read_text())
        native=np.frombuffer(gzip.decompress((field_root/field['native50m_to_500m']['file']).read_bytes()),dtype='<u4')
        axis_root=Path(stage)/'atlas/axis_field';axis=json.loads((axis_root/'AXIS_FIELD.json').read_text())
        sidecars={p['source_xy_file']:p for p in axis['point_indices']['parts']}
        area_rows=[]
        for part in point_index['parts']:
            side=sidecars[part['file']]
            membership=np.frombuffer(gzip.decompress((axis_root/'point_indices'/side['file']).read_bytes()),dtype='<u4')
            area_rows.append(native[membership])
        rows=np.concatenate(area_rows);assert len(rows)==len(points)
        colours=cell_colours[rows]
        path=CACHE/'homogeneity.webp';count=draw_points(points,colours,selected['national']['bounds'],path)
        figures['homogeneity']={'file':path.name,'sha256':sha(path),'point_observations':count,
                                'area_estimator_m':500,'distant_match_minimum_m':50000,'match_rank':20,
                                'receipt_sha256':sha(DISTRIBUTION/'DISTRIBUTION_RECURRENCE.json')}
        receipt={'model':MODEL,'binding':binding,'figures':figures,'rankings':rankings(selected),
                 'region_figure_choice':'The national 1 km surroundings figure uses its maximum available saved region count. Zürich compares20regions fitted across15km with20regions independently refitted within5km, keeping the full2112-coordinate support30field and colour frame fixed. These are display settings, not selected numbers of landscape types.',
                 'region_display':'Exact saved memberships sampled at actual capture positions; points sharing a screen pixel average RGB for display only. No geographic interpolation or new boundaries.',
                 'rankings_method':'Equal weight per occupied 500 m area; variance of all 2112 frozen observed score coordinates in each square view; leading six shown for comparison, not a dimensional cutoff.',
                 'homogeneity_method':'Gaussian-kernel distribution distance to the20th destination beyond50km, destinations kept10km apart, nationally ranked. Paired random-feature approximation; original capture membership preserved. Not individual-image scores or temporal change.'}
        write(CACHE/'FIGURES.json',receipt)
    destination=Path(stage)/'discoveries/assets';destination.mkdir(parents=True,exist_ok=True)
    for item in receipt['figures'].values():shutil.copy2(CACHE/item['file'],destination/item['file'])
    shutil.copy2(CACHE/'FIGURES.json',destination/'FIGURES.json')
    # Preserve every other existing figure, while ensuring future builds never
    # reinstate the earlier distant-match image over the new public metric.
    if (Path(stage)/'atlas/plonk_field/PLONK_FIELD.json').exists():
        if __package__:
            from .findings_localizability import update_homogeneity_figure
        else:
            from findings_localizability import update_homogeneity_figure
        return update_homogeneity_figure(stage)
    return receipt
