"""Consumer of the `a6_pilot_v1` teacher namespace (the a7 input adapter's trust root). Diagnostic only.

The pilot's 20 crops are development_render_diagnostic permanently (exposure entry pilot_a2_1b0c24cd30222a20). Their teacher features, once a reviewed
extraction exists, are read only through PilotBundle:
  * the store is opened against an EXPECTED identity from the authenticated extraction record (manifest digest from its receipt, namespace, role, index
    digest, input binding digest), compared BEFORE any digest inside the manifest is trusted;
  * a store whose status is not `complete` (a partial extraction, or a failed pilot batch consistency) refuses;
  * every row read names its purpose. Only `development_render_diagnostic` is served. Fit, selection, evaluation, calibration, qualification, validation,
    campaign and cohort support refuse (DiagnosticOnly), and so does a read with no purpose (a generic merged reader such as
    encounter_data.later_features.MergedFeatures calls rows() without one);
  * guard_population refuses any consumer population with another purpose that contains a pilot observation, by observation id or by capture.
The row contract equals encounter_field.features.BundleFeatures.rows / LaterBundle.rows: {row: dict(Q int8 (1089, 1024), S bool (1089,), al_sha256,
shard, shard_sha256)}; row = the position in this namespace's teacher_index.json (its own index space, never the r4 or later bundle's)."""
import json
from pathlib import Path
import numpy as np
from . import common as CO
from encounter_data.common import sha_array   # the LaterBundle / BundleFeatures cell digest

NAMESPACE = 'a6_pilot_v1'; ROLE = 'development_render_diagnostic'; N = 33 * 33
FORBIDDEN = ('fit', 'selection', 'evaluation', 'calibration', 'qualification', 'validation', 'campaign_support', 'cohort_support', 'training')


class DiagnosticOnly(PermissionError): pass


def require_diagnostic(purpose):
    if purpose != ROLE: raise DiagnosticOnly(f'the {NAMESPACE} rows are {ROLE} only; purpose {purpose!r} refused (fit / selection / evaluation / calibration / qualification / validation / campaign / cohort use is never served)')


def expected_identity(stage_record_path, stage_record_sha256):
    """The store identity a reader must find, from the AUTHENTICATED extraction stage record (pinned digest; its receipt's manifest output digest)."""
    p = Path(stage_record_path)
    if CO.sha(p) != stage_record_sha256: raise ValueError('the pilot extraction record differs from its pin: refused')
    rec = CO.load_json(p); out = rec['receipt']['outputs']; man = CO.load_json(p.parent / out['manifest']['path'])
    if CO.sha(p.parent / out['manifest']['path']) != out['manifest']['sha256']: raise ValueError('the pilot store manifest differs from the extraction receipt: refused')
    return dict(manifest_sha256=out['manifest']['sha256'], teacher_index_sha256=out['teacher_index']['sha256'], namespace=NAMESPACE, role=ROLE, input_binding_sha256=man['input_binding_sha256'])


class PilotBundle:
    """The pilot teacher store (<root> = the extraction's teacher/ folder), authenticated on open and per checkpoint on first use."""
    def __init__(self, root, expected):
        if not expected or not expected.get('manifest_sha256'): raise ValueError('PilotBundle requires the expected (authenticated) store identity')
        self.root = Path(root); h = CO.sha(self.root / 'manifest.json')
        if h != expected['manifest_sha256']: raise ValueError(f'pilot store manifest {h[:12]} differs from the expected identity {expected["manifest_sha256"][:12]}: refused')
        self.man = CO.load_json(self.root / 'manifest.json')
        if self.man.get('dataset') != NAMESPACE or self.man.get('role') != ROLE or expected.get('namespace') != NAMESPACE or expected.get('role') != ROLE: raise ValueError('the store is not the a6_pilot_v1 diagnostic namespace: refused')
        if self.man.get('status') != 'complete': raise ValueError(f'the pilot store is not complete (status {self.man.get("status")!r}): refused')
        if expected.get('teacher_index_sha256') != self.man['teacher_index_sha256'] or CO.sha(self.root / 'teacher_index.json') != self.man['teacher_index_sha256']: raise ValueError('the pilot teacher index differs from the expected / manifest digest: refused')
        if expected.get('input_binding_sha256') != self.man.get('input_binding_sha256'): raise ValueError('the pilot store was extracted from another input binding: refused')
        self.index = CO.load_json(self.root / 'teacher_index.json'); self.by_obs = {e['observation_id']: i for i, e in enumerate(self.index)}; self.observation_ids = frozenset(self.by_obs)
        self.trusted = {k: v['sha256'] for k, v in self.man['files'].items() if k.endswith('.npz')}; self._ok = {}

    def authenticate(self, rel):
        if rel in self._ok: return self._ok[rel]
        if rel not in self.trusted: raise ValueError(f'checkpoint {rel} is not in the pilot store manifest: refused')
        h = CO.sha(self.root / rel)
        if h != self.trusted[rel]: raise ValueError(f'checkpoint {rel} differs from its trusted digest: refused')
        self._ok[rel] = h; return h

    def row_of(self, observation_id): return self.by_obs[observation_id]

    def rows(self, bundle_rows, observation_ids=None, purpose=None):
        require_diagnostic(purpose); out = {}
        for i, r in enumerate(np.asarray(bundle_rows, np.int64)):
            e = self.index[int(r)]
            if observation_ids is not None and e['observation_id'] != observation_ids[i]: raise ValueError(f'pilot row {r}: observation identity differs')
            if e['status'] != 'measured': raise ValueError(f'pilot row {r}: no teacher cells (status {e["status"]})')
            self.authenticate(e['file']); pre = f'{int(e["array_row"])}/'
            with np.load(self.root / e['file'], allow_pickle=False) as z: q = np.asarray(z[pre + 'al_q'], np.int8); s = np.asarray(z[pre + 'support33'], np.float32).reshape(-1) >= 0.5
            if q.shape != (N, 1024) or s.shape != (N,): raise ValueError(f'pilot row {r}: unexpected shapes {q.shape} {s.shape}')
            out[int(r)] = dict(Q=q, S=s, al_sha256=sha_array(q), shard=e['file'], shard_sha256=self.trusted[e['file']], purpose=purpose)
        return out


def guard_population(observation_ids, purpose, pilot_ids, captures=None, pilot_captures=()):
    """Refuse a consumer population of any purpose other than the diagnostic role that holds a pilot observation (or a pilot capture)."""
    hit = set(map(str, observation_ids)) & set(pilot_ids); chit = set(map(str, captures or ())) & set(pilot_captures)
    if (hit or chit) and purpose != ROLE: raise DiagnosticOnly(f'{len(hit)} pilot observations / {len(chit)} pilot captures in a {purpose!r} population: refused ({NAMESPACE} is {ROLE} only)')
    return dict(pilot_observations=len(hit), pilot_captures=len(chit), purpose=purpose)
