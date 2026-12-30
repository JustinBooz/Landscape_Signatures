"""Independent real-geometry distance replay using an explicitly split NetworkX graph."""
from pathlib import Path
import sys,json,math,time,hashlib,argparse
import numpy as np
import networkx as nx
sys.path.insert(0,'/home/jubooz/landscape_signatures/scripts/landscape_qualification/national')
from pedestrian_network import (PedestrianNetwork,edges_from_geojson,blocked_nodes_from_geojson,
                                Mode,Access,Projection,Attachment)

def main():
 p=argparse.ArgumentParser();p.add_argument('--graph',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 root=Path(a.graph);out=Path(a.out);out.mkdir(exist_ok=True,parents=True);start=time.monotonic()
 raw=json.loads((root/'edges.geojson').read_text())['features'];rawnodes=json.loads((root/'nodes.geojson').read_text())['features']
 blocked={str(f['properties']['node_id']) for f in rawnodes if f['properties']['barrier_status'] in ('unknown','blocked')}
 engine=PedestrianNetwork(edges_from_geojson(root/'edges.geojson'),blocked_node_ids=blocked)
 rng=np.random.default_rng(20261230);reports=[]
 for mode in (Mode.PUBLIC,Mode.STRICT):
  admitted={'explicit','inferred'} if mode==Mode.PUBLIC else {'explicit'}
  fs=[f for f in raw if f['properties']['classification'] in admitted and f['properties']['foot_direction'] in ('both','forward','backward')]
  candidates=[]
  for f in fs:
   xy=np.asarray(f['geometry']['coordinates'])[:,:2].mean(0)
   if 2582947.325446364<=xy[0]<=2587947.325446364 and 1218153.5603120516<=xy[1]<=1223153.5603120516:candidates.append(f)
  chosen=[candidates[i] for i in rng.choice(len(candidates),min(128,len(candidates)),replace=False)]
  graph=nx.DiGraph();locations={};attachments=[]
  chosen_ids={f['properties']['edge_id']:j for j,f in enumerate(chosen)}
  def put(u,v,w):
   old=graph.get_edge_data(u,v,{}).get('weight',math.inf)
   if w<old:graph.add_edge(u,v,weight=w)
  for f in fs:
   props=f['properties'];u,v=str(props['u']),str(props['v']);xy=np.asarray(f['geometry']['coordinates'],dtype=float)[:,:2]
   length=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum());direction=props['foot_direction'];chain=[(u,0.)]
   if props['edge_id'] in chosen_ids:
    j=chosen_ids[props['edge_id']];fraction=.23+.54*((j%11)/10);key='sample:'+str(j);distance=length*fraction
    chain.append((key,distance));pos=xy[0]+fraction*(xy[-1]-xy[0]);locations[key]=pos
    proj=Projection(props['edge_id'],float(pos[0]),float(pos[1]),distance,length,0.,Access(props['classification']))
    attachments.append(Attachment(key,'matched',proj))
   chain.append((v,length))
   for (left,ld),(right,rd) in zip(chain,chain[1:]):
    if direction!='backward':put(left,right,rd-ld)
    if direction!='forward':put(right,left,rd-ld)
  graph.remove_nodes_from(blocked)
  indexed=engine.index_attachments(attachments,mode=mode);byid={x.observation_id:x for x in attachments}
  sources=sorted(byid)[:16];pairs=0;reachable=0;maxerror=0.;checks=[];pointchecks=0
  for sid in sources:
   nxds=nx.single_source_dijkstra_path_length(graph,sid,cutoff=3200,weight='weight')
   actual=engine.neighborhood(byid[sid],indexed,mode=mode,max_distance_m=3200)
   expected={tid:nxds[tid] for tid in byid if tid!=sid and tid in nxds}
   assert set(actual)==set(expected),(mode,sid,'reachability differs',set(actual)^set(expected))
   for tid in byid:
    if tid==sid:continue
    pairs+=1
    if tid not in expected:continue
    reachable+=1;error=abs(actual[tid]-expected[tid]);maxerror=max(maxerror,error)
    assert error<1e-8,(mode,sid,tid,error)
    euclidean=float(np.linalg.norm(locations[sid]-locations[tid]));assert actual[tid]+1e-8>=euclidean
    if pointchecks<32:
     separate=engine.distance(byid[sid].projection,byid[tid].projection,mode=mode,max_distance_m=3200)
     assert separate is not None and abs(separate-expected[tid])<1e-8
     pointchecks+=1
   checks.append({'target':sid,'reached':len(expected)})
  reports.append({'mode':mode.value,'sample_edge_positions':len(byid),'sources':len(sources),'candidate_pairs_checked':pairs,'reachable_pairs':reachable,'distance_function_spot_checks':pointchecks,'max_absolute_error_m':maxerror,'checks':checks})
 receipt={'status':'pass','method':'Independent NetworkX directed graph, native edges split at random interior test positions; blocked nodes removed. Compare sparse reachability and path distances and projected-coordinate Euclidean lower bound.','seed':20261230,'graph':str(root),'source_sha256':{n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ['edges.geojson','nodes.geojson','manifest.json']},'modes':reports,'runtime_seconds':time.monotonic()-start,'limits':['Tests numerical paths on mapped graph; no validation of real-world access, completeness, attachment or representation effects.']}
 (out/'independent_distance_checks.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({k:v for k,v in receipt.items() if k not in ('modes','source_sha256')}));print([(r['mode'],r['candidate_pairs_checked'],r['reachable_pairs'],r['max_absolute_error_m']) for r in reports])
if __name__=='__main__':main()
