"""Public evidence and exact-point finding figure for visual recurrence."""
from pathlib import Path
import gzip
import html
import json
import shutil
import numpy as np
from PIL import Image
from plonk_homogeneity import sha, _json
from visual_recurrence import BASE, METRIC, SOURCE

HERE=Path(__file__).resolve().parent
PHOTO_SOURCE=Path('/media/jubooz/DISK_4/visual_recurrence_photo_evidence_20261013')


def package_photos(stage):
    target=Path(stage)/'atlas/visual_recurrence/examples';target.mkdir(parents=True,exist_ok=True)
    receipt=json.loads((PHOTO_SOURCE/'RECEIPT.json').read_text())
    if not (receipt['complete'] and receipt['axes']==2112 and receipt['full_profile_recovery'] and receipt['gallery_profiles_exactly_reproduced']):
        raise ValueError('Photographic comparison is incomplete')
    for record in receipt['files']:
        path=(PHOTO_SOURCE/record['file']).resolve()
        if not path.is_relative_to(PHOTO_SOURCE.resolve()) or sha(path)!=record['sha256']:
            raise ValueError('Photographic evidence checksum differs')
    for name in ('PHOTOS.json','MATCHES.json','PLONK_GALLERY_COMPARISON.json','PHOTOGRAPHIC_REVIEW.json'):
        shutil.copy2(PHOTO_SOURCE/name,target/name)
    # These scores use the statistical reference, not the illustrated photo catalog.
    plan=json.loads((SOURCE/'PLAN.json').read_text())
    with np.load(SOURCE/'gallery_scores.npz') as gallery:
        if len(np.unique(gallery['capture_id']))!=len(gallery['capture_id']):
            raise ValueError('Duplicate gallery capture identity')
        records=[]
        for i,capture_id in enumerate(gallery['capture_id']):
            row={'capture_id':int(capture_id),'inside_domain':bool(gallery['inside_domain'][i])}
            for key in ('affinity','ess','se','reference_count'):
                values=gallery[key][i]
                row[key]=np.where(np.isfinite(values),values,None).tolist()
            records.append(row)
    _json(target/'NATIONAL_GALLERY.json',{'metric_id':METRIC,'reference_captures':plan['reference_count'],
        'curves':{'tau_half_similarity':plan['tau'],'geographic_radii_km':[v/1000 for v in plan['radii_m']]},
        'source_sha256':sha(SOURCE/'gallery_scores.npz'),'records':records})
    shutil.copytree(PHOTO_SOURCE/'matches',target/'matches',dirs_exist_ok=True)
    for suffix in ('js','css'):
        shutil.copy2(HERE/f'visual-recurrence-examples.{suffix}',target/f'visual-recurrence-examples.{suffix}')
    shutil.copy2(HERE/'visual-recurrence-examples.html',target/'index.html')
    # The photo catalog uses already published original assets. Fail rather than invent substitutes.
    photos=json.loads((target/'PHOTOS.json').read_text())
    rows=photos.get('photos',photos.get('records',[]))
    for row in rows:
        for field in ('thumbnail','panorama'):
            value=row.get(field)
            if value and value.get('url','').startswith('/') and not (Path(stage)/value['url'].lstrip('/')).exists():
                raise ValueError('Missing original photographic asset: '+value['url'])
    return {'photos_sha256':sha(target/'PHOTOS.json'),'matches_sha256':sha(target/'MATCHES.json'),
        'national_gallery_sha256':sha(target/'NATIONAL_GALLERY.json'),'examples_url':BASE+'examples/'}


def evidence(stage):
    root=Path(stage)/'atlas/visual_recurrence';m=json.loads((root/'RECURRENCE.json').read_text())
    p=json.loads((root/'PANEL.json').read_text());out=root/'evidence';out.mkdir(exist_ok=True)
    c=p['comparisons'];double=c['8192_vs_16384']['affinity'];halves=c['disjoint_halves8192']['affinity']
    sourcekey=next(k for k in c if 'source' in k or 'family' in k)
    source=c[sourcekey]['affinity'];score=np.array(p['results']['8192']['affinity'],float);good=np.array(p['in_swiss_domain'],bool)
    # These are numerical/reference checks, not held-out human validity tests.
    curve=np.nanpercentile(score[good,:,1],[5,50,95],axis=0)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#eeeeee','axes.labelcolor':'#eeeeee',
        'axes.edgecolor':'#888888','xtick.color':'#cccccc','ytick.color':'#cccccc','axes.facecolor':'black','figure.facecolor':'black'})
    fig,ax=plt.subplots(figsize=(8,3.7));x=np.arange(7)
    ax.fill_between(x,curve[0],curve[2],color='#b9aabf',alpha=.3,label='5th–95th percentile of checked captures')
    ax.plot(x,curve[1],color='#f2d280',marker='o',label='Median checked capture')
    ax.set(xticks=x,xticklabels=['¼','0.35','½','0.71','1','1.41','2'],ylim=(0,1),xlabel='Visual tolerance × reference median distance',ylabel='Raw distant resemblance')
    ax.spines[['top','right']].set_visible(False);ax.legend(facecolor='black',edgecolor='#555',labelcolor='white',fontsize=9)
    fig.tight_layout();fig.savefig(out/'tolerance.png',dpi=180);plt.close(fig)
    def row(name,v):return f'<tr><th>{name}</th><td>{100*v["mean_absolute"]:.3f}</td><td>{100*v["p95_absolute"]:.3f}</td><td>{100*v["max_absolute"]:.3f}</td></tr>'
    table=row('8,192 → 16,384 reference captures',double)+row('Two separate 4,096-capture halves',halves)+row('Exclude the query’s source family',source)
    content=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Visual resemblance · Evidence</title><style>
@font-face{{font-family:Areal;src:url('/assets/fonts/Areal.woff2')}}*{{box-sizing:border-box}}body{{margin:0;background:#000;color:#eee;font:17px/1.6 Areal,Arial,sans-serif}}main{{max-width:1040px;margin:auto;padding:40px 24px}}h1{{font-size:clamp(32px,5vw,58px);line-height:1.1;max-width:850px}}h2{{font-size:26px;margin-top:48px}}a{{color:#f2d280}}p{{max-width:850px}}nav{{display:flex;gap:24px;flex-wrap:wrap}}.lead{{font-size:21px;color:#ccc}}table{{border-collapse:collapse;width:100%;font-size:15px}}th,td{{text-align:left;padding:12px 8px;border-bottom:1px solid #444}}img{{max-width:100%;height:auto}}.fine{{color:#aaa;font-size:14px}}.figure{{border:1px solid #333;padding:16px}}code{{font-size:14px}}@media(max-width:650px){{table{{font-size:12px}}th,td{{padding:8px 3px}}}}
</style></head><body><main><nav><a href="/#/atlas?layers=current-recurrence">Open the map</a><a href="../examples/">Inspect photographic matches</a><a href="/atlas/plonk_field/evidence/">Compare localizability</a></nav>
<h1>A similarity experiment that did not measure homogeneity.</h1><p class="lead">Its interpretation as broad landscape uniqueness and homogeneity is withdrawn. The reproducible scores remain available for inspection, not as an accepted finding.</p><p>Broader settings largely preserve the same ordering while tight settings push most scores close to zero. Visibly different scenes receive substantial weight at the default tolerance. Numerical stability therefore does not answer how many separate places share a convincing visual character.</p>
<h2>What changes when tolerance increases?</h2><p>Similarity decreases smoothly with distance between visual profiles. The tolerance sets the distance receiving half similarity. Higher settings admit larger differences; they do not remove coordinates, name landscape types or make the location predictor less accurate.</p>
<div class="figure"><img src="tolerance.png" width="1440" height="666" alt="Raw resemblance rises as the visual tolerance broadens, with the checked capture distribution shown"><p class="fine">50 km minimum separation. The band describes variation among {int(good.sum())} checked captures, not a confidence interval. The seven evaluations sample a continuous function. At sufficiently broad tolerances every pair approaches similarity 1; a high value only has meaning together with its tolerance.</p></div>
<h2>A direct comparison in the full visual space</h2><p>All 2,112 measured coordinates remain in the comparison. A profile at distance d receives similarity <code>exp(−ln(2) × d² / tolerance²)</code>. The map averages similarity to eligible reference captures beyond the chosen 20, 50 or 100 km separation. The query and its known acquisition group are excluded.</p><p>The default uses the previously measured median full-profile distance and 50 km separation. These are explicit starting settings, not discovered boundaries of sameness. Colours use the same raw 0–1 scale everywhere. A widely scattered set of poor matches cannot acquire a high score simply by being scattered.</p>
<h2>What the checks establish</h2><p>The map scores {m['supported']:,} in-country captures against a reproducible sample of 8,192 reference captures. It also accounts for {m['captures']-m['supported']:,} out-of-country captures without inventing values for them. The bounded check doubles the reference size and compares separate reference halves. Numerical stability does not establish human-perceived similarity.</p>
<table><thead><tr><th>Change to the comparison</th><th>Mean change</th><th>95th percentile</th><th>Maximum</th></tr></thead><tbody>{table}</tbody></table><p class="fine">Absolute changes in index points on a 0–100 scale, pooled over the checked captures and all 21 tolerance/distance settings. Sample-size and source changes answer different questions; they are not interchangeable errors.</p>
<p>Increasing the reference from 8,192 to 16,384 gives a minimum rank correlation of {np.nanmin(double['rank_spearman_by_scale']):.4f} across settings. Removing the query’s capture-source family also changes which profiles rank most alike: rank agreement at the default setting is {source["rank_spearman_by_scale"][4][1]:.2f}. The appearance and coverage of different collections still matter. Same-group exclusion does not by itself remove these differences. The reference is a reproducible sample of in-country captures from the original model-training cohort, not equally weighted land area.</p>
<h2>What the photographs reveal</h2><p>A checked snowy alpine photograph retrieves snow and rock mountain scenes 110–235 km away among its closest profiles, including across sources. But the default tolerance also gives substantial weight to town and forest-road images. Some other comparisons follow twilight or glare. These are useful distinctions to inspect, not evidence that broad tolerance automatically recovers a higher semantic level.</p><p><a href="../examples/">Open the photographic comparisons</a> to see nearest distant matches and how broader tolerance changes the admitted examples. These images come from an available illustration catalog, selected earlier for other analyses. They are separate from the national statistical reference and are not a representative sample of Switzerland.</p>
<h2>Keep the two questions separate</h2><p><b>Visual resemblance:</b> how close are distant photographed profiles at this tolerance? <b>Geographic localizability:</b> how precisely do the profile’s details predict a Swiss location? The latter remains available with its effective geographic area and held-out probability checks. Neither measure establishes historical homogenization or validates human judgments of sameness.</p>
<details><summary>Support, uncertainty and reproducibility</summary><p>Clicked-area summaries average individual capture scores inside the selection. The map uses capture locations; only overlapping display pixels are blended. This withdrawn score is no longer used for 3D height. Effective reference support measures concentration of comparison weights. Ordinary reference-sampling standard error is a computational diagnostic: repeated captures mean it is not a calibrated confidence interval for landscape homogeneity.</p><p>Geographic spread, when shown, is the root-mean-square distance between weighted reference locations across the full reference. It accompanies similarity rather than replacing it. Blank scores remain blank.</p><p><a href="../RECURRENCE.json">Public metric manifest</a> · <a href="../PANEL.json">Complete reference check</a> · <a href="../PLAN.json">Frozen comparison recipe</a> · <a href="../NATIONAL.json">National completion record</a></p></details></main></body></html>'''
    (out/'index.html').write_text(content)
    return {'url':BASE+'evidence/','sha256':sha(out/'index.html'),'minimum_reference_rank_correlation':float(np.nanmin(double['rank_spearman_by_scale']))}


def figure(stage):
    stage=Path(stage);root=stage/'atlas/visual_recurrence';m=json.loads((root/'RECURRENCE.json').read_text())
    dest=stage/'discoveries/assets';path=dest/'FIGURES.json';receipt=json.loads(path.read_text())
    west,south,east,north=box=receipt['figures']['national']['bounds'];width=1500;height=round(width*(north-south)/(east-west));size=width*height
    total=np.zeros(size,dtype='f8');sums=total.copy();observations=0
    for rec in m['overview']['parts']:
        p=root/rec['file']
        if sha(p)!=rec['sha256']:raise ValueError('Overview binding differs')
        raw=gzip.decompress(p.read_bytes());cols={k:np.frombuffer(raw,dtype=v['dtype'],offset=v['offset'],count=v['length']) for k,v in rec['layout'].items()}
        e,n,c=cols['e'],cols['n'],cols['count'];take=(e>=west)&(e<east)&(n>=south)&(n<north)
        x=np.floor((e[take]-west)/(east-west)*width).astype(int);y=np.minimum(height-1,np.floor((north-n[take])/(north-south)*height).astype(int));pixels=y*width+x
        total+=np.bincount(pixels,weights=c[take],minlength=size);sums+=np.bincount(pixels,weights=c[take]*cols['affinity_4_1'][take],minlength=size)
        observations+=int(c.sum())
    if observations!=m['supported']:raise ValueError('Figure population differs')
    good=total>0;v=sums[good]/total[good];stops=np.array(m['palette_stops_rgb']);rgb=np.zeros((size,3),dtype='u1')
    for channel in range(3):rgb[good,channel]=np.rint(np.interp(v,np.linspace(0,1,len(stops)),stops[:,channel]))
    Image.fromarray(rgb.reshape(height,width,3)).save(dest/'homogeneity.webp','WEBP',lossless=True,method=4)
    rec={'file':'homogeneity.webp','sha256':sha(dest/'homogeneity.webp'),'metric_id':METRIC,'bounds':box,'width':width,'height':height,
         'source_manifest':BASE+'RECURRENCE.json','source_sha256':sha(root/'RECURRENCE.json'),'tau_index':4,'radius_index':1,
         'rendering':'Raw capture-weighted similarity in subpixel 50 m display overviews, drawn on black. No percentile stretch.',
         'source_supported_captures':observations,'point_observations':int(total.sum())}
    receipt['figures']['homogeneity']=rec;receipt['homogeneity_method']=m['score'];receipt.setdefault('binding',{})['visual_recurrence']=sha(root/'RECURRENCE.json');_json(path,receipt)
    return receipt
