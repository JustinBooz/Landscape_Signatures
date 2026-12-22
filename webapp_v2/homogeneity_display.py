"""A labelled display of the distribution-aware distant-match score."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import rankdata


def package_homogeneity(source, target):
    source, target = Path(source), Path(target)
    cells = pd.read_parquet(source/'cells.parquet', columns=['e','n'])
    columns = ((cells.e.to_numpy()-2483500)/500).astype(int)
    rows = ((1299000-cells.n.to_numpy())/500).astype(int)
    # The same five colour stops are labelled in current-atlas-controls.css.
    stops = np.asarray([[85,64,95],[125,108,148],[167,180,198],[214,217,170],[234,207,104]],float)
    record = {'unit':'empirical distribution of equal-weight capture profiles in each occupied 500 m area',
              'score':'100 × (1 − (average rank of distant-match distance − 1)/(N − 1))',
              'reference':'112,698 occupied national areas; fixed across map zoom',
              'meaning':'Relative present-day visual recurrence, not temporal homogenization or a percentage of identical places',
              'colour_stops_rgb':stops.astype(int).tolist(),'files':{}}
    target.mkdir(parents=True,exist_ok=True)
    proof=json.loads((source/'DISTRIBUTION_RECURRENCE.json').read_text());assert proof['complete']
    record['metric_id']='distribution-kernel-separated-destinations-v1'
    record['destination_separation_m']=10000
    with np.load(source/'recurrence_distribution.npz') as values:
        distances=values['distance']
        assert distances.shape==(len(cells),4,3)
        for r,radius in enumerate(values['radii']):
            for k,rank in enumerate(values['neighbor_ranks']):
                distance=distances[:,r,k]
                valid=np.isfinite(distance)
                assert valid.sum()>1
                h=1-(rankdata(distance[valid],method='average')-1)/(valid.sum()-1)
                colour=np.column_stack([np.interp(h,np.linspace(0,1,5),stops[:,c]) for c in range(3)])
                rgba=np.zeros((454,700,4),dtype=np.uint8)
                rgba[rows[valid],columns[valid],:3]=np.rint(colour).astype(np.uint8)
                rgba[rows[valid],columns[valid],3]=255
                filename=f'homogeneity_{int(radius)}m_match{int(rank)}.webp'
                path=target/filename
                Image.fromarray(rgba).save(path,'WEBP',lossless=True,exact=True,method=4)
                record['files'][filename]=hashlib.sha256(path.read_bytes()).hexdigest()
    (target/'DISPLAY.json').write_text(json.dumps(record,indent=2))
    return record
