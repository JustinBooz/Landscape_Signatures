"""One-entry, tensor-version-checked cache of immutable model tables in evaluation."""
import weakref

def install():
    from explanatory_axes.multilevel import model as M
    original=M._tables
    entry={}
    stats=dict(hits=0,misses=0)
    def tables(state,gemm):
        tensors=(state.W,state.B,state.mu_c)
        versions=tuple(t._version for t in tensors)
        refs=entry.get('refs',())
        if (entry.get('gemm')==gemm and entry.get('versions')==versions and len(refs)==3
                and all(r() is t for r,t in zip(refs,tensors))):
            stats['hits']+=1
            return entry['tables']
        entry.clear()
        value=original(state,gemm)
        entry.update(refs=tuple(weakref.ref(t) for t in tensors),versions=versions,gemm=gemm,tables=value)
        stats['misses']+=1
        return value
    M._tables=tables
    return stats
