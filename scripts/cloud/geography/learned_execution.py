"""Production-evidence policies. No changes to objective, starts or acceptance."""
import hashlib,os
from pathlib import Path
import accelerated_solve as A
import schwarz_disk as S
SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def install(LG,root,workspace_limit_bytes,*,window_products=False):
    CachedDense,MixedCSR=A.install(LG)
    class SelectedDense(CachedDense):
        # The registered planner selected dense. Reuse that execution route rather
        # than re-running the unsuccessful full CSR experiment per ridge.
        def cache_record(self):
            return dict(code=SHA,selected='dense',policy='registered-dense-route; reuse immutable layout cache',
                        dense_cached_bytes=self.lay._accelerated_bytes,csr_trial_repeated=False)
    LG.Operator=SelectedDense
    solve=LG.LSolver.solve
    def evidence_solve(self,rp,b,x0):
        head=getattr(self.op,'head',None)
        if (self.precision=='mixed' and self.mixed['off'] is None and head is not None
                and float(head.length)<=2048):
            self._mixed_off('production evidence: fine-scale float32 operator slower and correction target missed; use float64 GPU')
        return solve(self,rp,b,x0)
    LG.LSolver.solve=evidence_solve
    S.install(LG,root,workspace_limit_bytes=workspace_limit_bytes)
    if window_products:
        from explanatory_axes.multilevel import geo_local as GL
        import window_products as W
        W.install(GL,LG.H)
    return dict(code=SHA,grams=S.SHA,cached_dense=A.SHA,window_products=window_products)
