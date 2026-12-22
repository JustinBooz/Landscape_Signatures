"""Retire superseded presentation routes while preserving their source archive."""
from pathlib import Path
import shutil
from bs4 import BeautifulSoup

LANDING='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex"><meta http-equiv="refresh" content="0;url=/discoveries/"><title>Current discoveries · Swiss Landscape Signatures</title><style>body{background:#000;color:#fff;font:18px/1.5 Arial,sans-serif;max-width:720px;margin:10vh auto;padding:24px}a{color:inherit}</style></head><body><main><h1>Explore the current discoveries</h1><p>This earlier presentation has been retired.</p><a href="/discoveries/">Continue to the current research →</a></main></body></html>'''


def retire_public_results(stage, report):
    stage,report=Path(stage),Path(report)
    # These are disposable build outputs. RESEARCH and the v1 archive remain
    # unchanged, and contain the complete earlier releases and their figures.
    clusters=stage/report/'clusters'
    if clusters.exists():shutil.rmtree(clusters)
    clusters.mkdir(parents=True)
    for path in (clusters/'index.html',stage/report/'index.html',stage/'research.html'):
        path.write_text(LANDING)
    cleaned=[]
    for path in (stage/'graph_pipeline').rglob('*.html'):
        text=path.read_text()
        if 'clusters/' not in text and 'href="#clustering"' not in text:continue
        soup=BeautifulSoup(text,'html.parser')
        for section in soup.select('#clustering'):section.decompose()
        for link in soup.select('a[href]'):
            href=link.get('href','')
            if '/archive/v1/' in href:continue
            if '/clusters/' in href or href in ('clusters/','clusters/index.html','#clustering'):link.decompose()
        path.write_text(str(soup));cleaned.append(str(path.relative_to(stage)))
    return {'retired_current_routes':[str(report/'clusters/'),str(report/'index.html'),'research.html'],
            'redirect_to':'/discoveries/','cleaned_link_pages':cleaned,
            'preserved_sources':'v2_data/cloudflare_research_pages_20260928 and complete v1 archive'}
