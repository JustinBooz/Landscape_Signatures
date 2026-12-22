"""GPU execution of unchanged Schwarz factors, with bounded resident/streamed storage.

An operational adapter, deliberately independent of sealed solver source identities.
Factor values, subdomains, order, precision, shifts and acceptance are unchanged.
Host memory may store factors; a CUDA problem never solves them on the CPU.
Execution provenance is included in checkpoints and fit statistics.
"""
import hashlib
import os
from pathlib import Path

import torch

SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
GIB = 1 << 30
RUNTIME = dict(code=SHA, policy='gpu-resident-then-streamed', calls=0,
               cuda_solves=0, cpu_solves=0, streamed_bytes=0, resident_bytes=0,
               peak_resident_bytes=0, evictions=0)


def cache_room(free, total, resident=0, reserve=None):
    """Reserve real device memory for operator/verification and one streamed factor."""
    reserve = max(24 * GIB, int(.20 * total)) if reserve is None else int(reserve)
    return max(0, int(free) + int(resident) - reserve)


def install(LG, *, reserve_bytes=None, cache_limit=None, chunk_bytes=GIB):
    if getattr(LG.Schwarz, '_gpu_storage_adapter', None) == SHA:
        return LG.Schwarz
    Original = LG.Schwarz
    original_fit = LG.fit_large
    original_checkpoint = LG.H.FitCheckpoint

    class GPUStorageSchwarz(Original):
        _gpu_storage_adapter = SHA

        def clear_gpu_cache(self):
            self._factor_cache = {}
            self._resident = 0
            RUNTIME['resident_bytes'] = 0

        def assemble(self, s):
            self.clear_gpu_cache()
            if self.dev.type == 'cuda':
                torch.cuda.empty_cache()
            return super().assemble(s)

        def _limit(self, device):
            if device.type != 'cuda':
                return 0 if cache_limit is None else int(cache_limit)
            free, total = torch.cuda.mem_get_info(device)
            room = cache_room(free, total, self._resident, reserve_bytes)
            return room if cache_limit is None else min(room, int(cache_limit))

        def __call__(self, Y):
            if self.dev.type != 'cuda':
                # CPU fixtures/local explicitly CPU problems retain their reference route.
                RUNTIME['cpu_solves'] += 1
                return super().__call__(Y)
            return self.apply_device(Y, self.dev)

        def apply_device(self, Y, device):
            """Separate device argument allows exact bounded-path tests on CPU too."""
            if not hasattr(self, '_factor_cache'):
                self.clear_gpu_cache()
            device = torch.device(device)
            X = torch.cat([Y.to(device) @ self.Ninv.to(device),
                           torch.zeros(1, Y.shape[1], dtype=Y.dtype, device=device)]).to(self.sdt)
            out = torch.zeros_like(X)
            # Trim retained factors if a later phase has consumed additional VRAM.
            limit = self._limit(device)
            while self._resident > limit and self._factor_cache:
                _, (ii, rr) = self._factor_cache.popitem()
                self._resident -= ii.numel()*ii.element_size()+rr.numel()*rr.element_size()
                del ii, rr
                RUNTIME['evictions'] += 1
            if device.type == 'cuda' and RUNTIME['evictions']:
                torch.cuda.empty_cache()
            for S, (idx, R) in self.buckets.items():
                step = max(1, int(chunk_bytes) // (S*S*R.element_size()))
                for a in range(0, idx.shape[0], step):
                    key = (S, a, step)
                    if R.device == device:
                        ii, rr = idx[a:a+step], R[a:a+step]
                    elif key in self._factor_cache:
                        ii, rr = self._factor_cache[key]
                    else:
                        # A host backing store never implies a host solve.
                        ii = idx[a:a+step].to(device)
                        rr = R[a:a+step].to(device)
                        size = ii.numel()*ii.element_size()+rr.numel()*rr.element_size()
                        RUNTIME['streamed_bytes'] += rr.numel()*rr.element_size()
                        if self._resident+size <= limit:
                            self._factor_cache[key] = (ii, rr)
                            self._resident += size
                    rhs = X[ii]
                    z = torch.linalg.solve_triangular(rr.mT,
                        torch.linalg.solve_triangular(rr, rhs, upper=False), upper=True)
                    out.index_add_(0, ii.reshape(-1), z.reshape(-1, X.shape[1]))
                    if device.type == 'cuda':
                        RUNTIME['cuda_solves'] += 2
                    del rhs, z, ii, rr
            RUNTIME['calls'] += 1
            RUNTIME['resident_bytes'] = self._resident
            RUNTIME['peak_resident_bytes'] = max(RUNTIME['peak_resident_bytes'], self._resident)
            if RUNTIME['calls'] == 1 or RUNTIME['calls'] % 100 == 0:
                self.log(f'GPU Schwarz execution: {self._resident/GIB:.2f} GiB resident; '
                         f'{RUNTIME["cuda_solves"]} CUDA triangular solves; '
                         f'{RUNTIME["cpu_solves"]} CPU calls; helper {SHA[:12]}')
            return out[:-1].to(Y.device, torch.float64)

    class ProvenanceCheckpoint(original_checkpoint):
        def stage(self, phase, **fields):
            fields['gpu_schwarz_execution'] = dict(RUNTIME)
            return super().stage(phase, **fields)

        def load(self):
            saved = super().load()
            if saved is not None:
                LG._log(f'GPU Schwarz adapter resumes unchanged checkpoint: cycle {saved["cycle"]}, '
                        f'phase {saved["phase"]}, key {self.key[:16]}')
            return saved

    def fit_large(*args, **kwargs):
        result = original_fit(*args, **kwargs)
        result['statistics']['gpu_schwarz_execution'] = dict(RUNTIME)
        return result

    LG.Schwarz = GPUStorageSchwarz
    LG.H.FitCheckpoint = ProvenanceCheckpoint
    LG.fit_large = fit_large
    return GPUStorageSchwarz
