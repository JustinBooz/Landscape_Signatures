"""Release one D x (64Q) float64 temporary in the unchanged visual pass.

Operational adapter: the two GEMMs, subtraction and accumulation retain their
dtype, shapes and order. Only the destination of the subtraction changes, to
the freshly allocated left operand. At D=32768,Q=64 this saves exactly 1 GiB.
Keep model.py untouched so completed scientific checkpoints remain valid.
"""
import hashlib
import inspect
import textwrap
from pathlib import Path

OLD = 'PtZ = (P.T @ Z.to(gemm)).to(F64) - mu_c.T @ (mn.T @ Z)'
NEW = 'PtZ = (P.T @ Z.to(gemm)).to(F64)\n        PtZ.sub_(mu_c.T @ (mn.T @ Z))'


def install():
    from explanatory_axes.multilevel import model as M
    original = M.PassAccumulator.add
    if getattr(original, '_memory_adapter', None):
        return original._memory_adapter
    source = textwrap.dedent(inspect.getsource(original))
    if source.count(OLD) != 1:
        raise RuntimeError('visual memory adapter refuses an unrecognized accumulator implementation')
    adapted = source.replace(OLD, NEW)
    namespace = {}
    exec(compile(adapted, str(Path(__file__).resolve()), 'exec'), original.__globals__, namespace)
    replacement = namespace['add']
    receipt = dict(adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   original_add_sha256=hashlib.sha256(source.encode()).hexdigest(),
                   adapted_add_sha256=hashlib.sha256(adapted.encode()).hexdigest(),
                   change='same subtraction into newly allocated left operand; no changed GEMM/dtype/order',
                   saved_temporary_bytes_at_H2048_Q64_D32768=1073741824)
    replacement._memory_adapter = receipt
    M.PassAccumulator.add = replacement
    return receipt
