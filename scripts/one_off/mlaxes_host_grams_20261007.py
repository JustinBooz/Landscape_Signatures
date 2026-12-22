"""Keep fixed float64 Grams on host; stream complete rows for CUDA products.

Only fixed operator storage changes. Every dot product retains all columns;
no approximation, sample, precision, model rank or scientific criterion changes.
"""
def install(block_rows=1024):
    import torch
    from explanatory_axes.multilevel import model as M
    original=M.SymOp.mm
    def mm(self,X):
        if self.fn is not None or self.dense is None or self.dense.device==X.device:
            return original(self,X)
        if self.dense.device.type!='cpu' or X.device.type!='cuda' or X.ndim!=2:
            raise ValueError('Unsupported mixed-device operator')
        Y=torch.empty((self.dim,X.shape[1]),device=X.device,dtype=X.dtype)
        for a in range(0,self.dim,block_rows):
            b=min(a+block_rows,self.dim)
            Y[a:b]=self.dense[a:b].to(X.device)@X
        if self.low is not None:
            L,c=self.low
            Y=Y-L.T@(c[:,None]*(L@X))
        return Y
    M.SymOp.mm=mm
    return dict(block_rows=block_rows,precision='unchanged float64',policy='complete-row CUDA GEMMs from host-resident fixed Grams')


def move_fixed(ctx,fixed):
    """Move aliases together, including S_tot and the context's cached S_b."""
    if getattr(ctx,'_host_grams_20261007',False):
        return fixed
    shared={}
    for op in (fixed.S,fixed.Sb,fixed.meta.get('S_tot')):
        if op is None or op.dense is None:
            continue
        key=id(op.dense)
        if key not in shared:
            shared[key]=op.dense.to('cpu')
        op.dense=shared[key]
    if fixed.Sb is not None:
        ctx._Sb=fixed.Sb.dense
        ctx._Sb.mlaxes_identity=fixed.Sb.identity
    ctx._host_grams_20261007=True
    return fixed
