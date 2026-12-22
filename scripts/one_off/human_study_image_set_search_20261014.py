#!/usr/bin/env python3
"""All nominee substitutions, with O(N*10) distances per exchange iteration."""
import numpy as np
from human_study_image_inventory_nominees_20261014 import OUT,DATA
import human_study_full_population_sets_20261014 as search
search.OUT=OUT;search.DATA=DATA
class FastSearch(search.Search):
 def prepare_distances(self,state):
  anchors=np.r_[state,self.fixed];self.anchor_index=np.full(len(self.p),-1,int);self.anchor_index[anchors]=np.arange(10)
  self.anchor_distances=np.empty((len(self.p),10,4))
  for col,(v,div) in enumerate([(self.p,1),(self.c,1),(self.e,10),(self.g,1)]):
   norm=np.einsum('ij,ij->i',v,v);sq=np.maximum(0,norm[:,None]+norm[anchors][None,:]-2*v@v[anchors].T)
   if col==0:full=sq
   elif col==1:
    self.anchor_distances[:,:,0]=np.sqrt(np.maximum(0,full-sq));self.anchor_distances[:,:,1]=np.sqrt(sq)
   else:self.anchor_distances[:,:,col]=np.sqrt(sq/div)
  self.anchor_distances[anchors,np.arange(10)]=0
 def dist(self,a,b):
  if not hasattr(self,'anchor_distances'):return super().dist(a,b)
  a=np.asarray(a);b=np.asarray(b);ai=self.anchor_index[a];bi=self.anchor_index[b];out=np.empty((len(a),4));kb=bi>=0;ka=(~kb)&(ai>=0);other=~(kb|ka)
  out[kb]=self.anchor_distances[a[kb],bi[kb]];out[ka]=self.anchor_distances[b[ka],ai[ka]]
  if other.any():out[other]=super().dist(a[other],b[other])
  return out
search.Search=FastSearch
if __name__=='__main__':
 with search.threadpool_limits(4):search.main()
