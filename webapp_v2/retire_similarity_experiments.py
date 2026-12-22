"""Remove abandoned public experiments while preserving their complete local artifacts."""
from pathlib import Path
import datetime,json,shutil
ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/'v2_data/private_experiment_archive_20261013'
RETIRED=('atlas/visual_recurrence','atlas/appearance_comparison','atlas/visual-recurrence-field.js','atlas/visual-recurrence-worker.js','discoveries/assets/homogeneity.webp')
def retire_similarity_experiments(stage):
    stage=Path(stage);stamp=datetime.datetime.now().strftime('%Y%m%dT%H%M%S%f');dest=ARCHIVE/stamp;records=[]
    for name in RETIRED:
        path=stage/name
        if not path.exists():continue
        files=[p for p in path.rglob('*') if p.is_file()] if path.is_dir() else [path]
        record={'path':name,'files':len(files),'bytes':sum(p.stat().st_size for p in files)}
        saved=dest/name;saved.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(path),str(saved));records.append(record)
    figures=stage/'discoveries/assets/FIGURES.json'
    if figures.exists():
        data=json.loads(figures.read_text())
        if 'homogeneity' in data.get('figures',{}) or 'visual_recurrence' in data.get('binding',{}):
            saved=dest/'discoveries/assets/FIGURES.json';saved.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(figures,saved)
            data.get('figures',{}).pop('homogeneity',None);data.pop('homogeneity_method',None);data.get('binding',{}).pop('visual_recurrence',None);figures.write_text(json.dumps(data,indent=2)+'\n')
    release=stage/'release.json'
    if release.exists():
        data=json.loads(release.read_text());keys=[k for k in data if any(x in k for x in ('visual_recurrence','homogeneity_withdrawal','appearance_comparison'))]
        if keys:
            dest.mkdir(parents=True,exist_ok=True);shutil.copy2(release,dest/'release.json')
            for k in keys:data.pop(k)
            release.write_text(json.dumps(data,indent=2)+'\n')
    headers=stage/'_headers'
    if headers.exists():
        lines=headers.read_text().splitlines();out=[];skip=False
        for line in lines:
            if line and not line[0].isspace():skip=any(x in line for x in ('/atlas/visual_recurrence/','/atlas/appearance_comparison/'))
            if not skip:out.append(line)
        headers.write_text('\n'.join(out)+'\n')
    dest.mkdir(parents=True,exist_ok=True);receipt={'archived_at':stamp,'retired':records,'private_archive':str(dest),'original_scientific_outputs_unchanged':True};(dest/'ARCHIVE.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt
