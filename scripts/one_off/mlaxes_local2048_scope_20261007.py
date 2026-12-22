"""Explicit local >=2048 geographic scope; numerical algorithms unchanged."""
import inspect,textwrap,hashlib
MIN_LENGTH=2048.
def admitted(lengths):return [x for x in lengths if x>=MIN_LENGTH]
def install():
    from explanatory_axes.multilevel import geographic as G
    from explanatory_axes.multilevel.store import atomic_json
    originals={}
    for name,old,new in [('_screen',"lengths=list(reversed(schedule['lengths']))", "lengths=[x for x in reversed(schedule['lengths']) if x>=2048.]"),('_search','for alternative in alternatives:', 'for alternative in alternatives:\n            if alternative < 2048.: continue')]:
        fn=getattr(G,name);src=textwrap.dedent(inspect.getsource(fn));assert src.count(old)==1
        originals[name]=hashlib.sha256(src.encode()).hexdigest();ns={};exec(compile(src.replace(old,new),__file__,'exec'),fn.__globals__,ns);setattr(G,name,ns[name])
    original=G.screen
    def screen(store,state,cfg,provider,directory,budget=None):
        from pathlib import Path
        import json
        try:return original(store,state,cfg,provider,directory,budget)
        finally:
            path=Path(directory)/'screen.json'
            if path.exists():
                r=json.loads(path.read_text());r['execution_scope']=dict(minimum_length_m=2048,excluded_finer='deferred to a later independent version; not evidence of absence')
                r['all_scoped_octaves_screened']=r.get('all_octaves_screened',False);r['all_octaves_screened']=False
                r['scope_boundary_reached']=min(r.get('config',{}).get('lengths',[float('inf')]))<=2048
                if r['scope_boundary_reached']:r['length_boundary_open']=True
                atomic_json(path,r)
    # Returned result must carry exactly the same scope as its persisted record.
    def scoped(*args,**kwargs):
        heads,result=screen(*args,**kwargs)
        import json
        from pathlib import Path
        d=args[4] if len(args)>4 else kwargs['directory']
        return heads,json.loads((Path(d)/'screen.json').read_text())
    G.screen=scoped
    return originals
