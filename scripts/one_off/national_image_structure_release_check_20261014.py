"""Close the local discovery delivery only after numerical and browser checks."""
import json,sys,time
from pathlib import Path
from datetime import datetime,timezone
from html.parser import HTMLParser
from urllib.parse import unquote,urlsplit
import national_image_structure_20261014 as c

class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[];self.images=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'href' in a:self.links.append(a['href'])
        if 'src' in a:self.links.append(a['src'])
        if tag=='img' and 'src' in a:self.images.append(a['src'])

def check(out):
    receipts=['INGEST_COMPLETE.json','INDEX_COMPLETE.json','SCREEN_COMPLETE.json','CONTROLS_COMPLETE.json','AUDIT.json','REPORT_COMPLETE.json','HUMAN_STUDY_HANDOFF.json','BROWSER_QA.json']
    for name in receipts:assert c.read(out/name)['complete'],name
    pages=[out/'index.html',*sorted((out/'report_candidates').glob('*.html'))];links=0;images=0
    for page in pages:
        p=Links();p.feed(page.read_text())
        for link in p.links:
            parsed=urlsplit(link)
            if parsed.scheme or not parsed.path:continue
            target=(page.parent/unquote(parsed.path)).resolve();assert target.is_file(),(page,link)
            assert target.is_relative_to(out.resolve()),(page,link)
            links+=1
        images+=len(p.images)
    screen=c.read(out/'SCREEN_COMPLETE.json');controls=c.read(out/'CONTROLS_COMPLETE.json');report=c.read(out/'REPORT_COMPLETE.json')
    assert len(pages)-1==screen['controls']==controls['controlled_pairs']==report['candidates']
    sources=['national_image_structure_20261014.py','national_image_structure_kernel.cpp','national_image_structure_index_fast_20261014.py','national_image_structure_controls_20261014.py','national_image_structure_controls.cpp','national_image_structure_memberships.py','national_image_structure_audit_20261014.py','national_image_structure_report_20261014.py','national_image_structure_release_check_20261014.py']
    assert controls['producer']==c.file_sha(Path(__file__).with_name('national_image_structure_controls_20261014.py'))
    assert c.read(out/'AUDIT.json')['producer']==c.file_sha(Path(__file__).with_name('national_image_structure_audit_20261014.py'))
    records=c.read(out/'ILLUSTRATIONS.json')['candidates'];selected=0;recovered=0;ambiguous=0;equivalent=0
    for r in records:
        for e in r['examples']:
            selected+=1;gid=e['global_index'];v=next((v for v in e['view_conditions'].get('views',[]) if v['global_index']==gid),None)
            assert v is not None,'Selected archived score unavailable'
            assert v['condition_passes']=={'joint':[True,True],'a_only':[True,False],'b_only':[False,True]}[e['selection_role']]
            ambiguous+=int(v['any_threshold_ambiguous'])
            recovered+=int(any(v['global_index']==gid for v in e['photo'].get('views',[])))
            equivalent+=int(any(v['global_index']==gid and v.get('identity_status')=='equivalent_not_identical' for v in e['photo'].get('views',[])))
    timing=dict(ingestion_seconds=c.read(out/'INGEST_COMPLETE.json')['seconds'],index_continuation_seconds=c.read(out/'INDEX_COMPLETE.json')['seconds_this_continuation'],index_preceding_tiles=c.read(out/'INDEX_COMPLETE.json')['reused_verified_tiles'],pair_kernel_seconds_committed_tiles=sum(c.read(p)['kernel_seconds'] for p in (out/'pair_tiles').glob('*.json')),controls_seconds=controls['total_seconds'],audit_seconds=c.read(out/'AUDIT.json')['seconds'],scope='Phase timings exclude development, gate waits, interrupted first-index work and integrity diagnosis unless explicitly included. Not an end-to-end wall-time claim.')
    result=dict(complete=True,completed_utc=datetime.now(timezone.utc).isoformat(),model=c.MODEL,population_views=screen['population'],signed_pairs=screen['distinct_axis_signed_pairs'],new_nominations=screen['new_nominations'],new_only=screen['new_only'],controlled_combinations=screen['controls'],report_pages=len(pages),local_links_verified=links,image_elements=images,selected_exact_images=selected,recovered_exact_images=recovered,selected_images_with_float16_boundary_ambiguity=ambiguous,receipts={name:c.artifact(out/name) for name in receipts},source_sha256={name:c.file_sha(Path(__file__).with_name(name)) for name in sources},timings=timing,integrity_repair=c.artifact(out/'INDEX_INTEGRITY_REPAIR.json'),local_cpu_only=True,new_visual_model_fitted=False,independent_semantic_confirmation=False,report_url='http://127.0.0.1:8768/')
    result['recovered_display_views_with_equivalent_not_identical_archive_status']=equivalent
    c.write_json(out/'COMPLETE.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('receipts','source_sha256')}))

if __name__=='__main__':check(c.OUT)
