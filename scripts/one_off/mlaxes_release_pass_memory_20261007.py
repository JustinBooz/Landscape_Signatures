"""Free completed-pass sufficient statistics before allocating the next pass.

Exact operation order and values are retained; only Python tensor lifetimes
change. The original run_passes has no use for stats after its on_pass callback.
"""
import inspect
import textwrap
import hashlib


def install():
    from explanatory_axes.multilevel import model as M
    original = M.run_passes
    source = textwrap.dedent(inspect.getsource(original))
    old = '            on_pass(state, stats, tracker, log)\n'
    assert source.count(old) == 1
    new = old + '        del stats\n'
    namespace = {}
    exec(compile(source.replace(old, new), __file__, 'exec'), original.__globals__, namespace)
    M.run_passes = namespace['run_passes']
    return dict(original_sha256=hashlib.sha256(source.encode()).hexdigest(),
                adapted_sha256=hashlib.sha256(source.replace(old,new).encode()).hexdigest(),
                policy='release consumed statistics after callback; arithmetic unchanged')
