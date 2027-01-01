"""Four tiny original-H fixtures; no national inputs or GPU."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).parent))
from bodily_completion_solver import FixtureOperator, make_p1_fixture
from bodily_mixed_scaling import ScaledMixedFixture, high_precision_reference
from bodily_mixed_direct import DirectStructuredMixed


RECEIPT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
               'bodily_network_field_20270101/solver_revision/model_completion_20270101/'
               'direct_mixed_fixture_receipt.json')


def cases():
    line = make_p1_fixture(np.array([.4, 1.2, .6]))
    a = make_p1_fixture(np.array([.4, 1.1]))
    b = make_p1_fixture(np.array([.7, .2, .5]))
    disconnected = FixtureOperator(sp.block_diag([a.M,b.M], format='csc'),
        sp.block_diag([a.S,b.S], format='csc'),
        sp.block_diag([a.R,b.R], format='csc'), .001, 110.0333503301481)
    short = make_p1_fixture(np.array([.00754,.3,2.]),branch=True)
    extreme = make_p1_fixture(np.array([.0001,.3,2.]),branch=True)
    return [
        ('line', line, np.array([-1.1242568571937712,1.5791919149363047,
                                  .5762858541188769,-.5334755724073856])),
        ('disconnected', disconnected, np.array([.7445127398618753,-.15877442626301683,
            -1.2773292626664383,-.4100996288502755,-.9575777107347215,
            -.2858642157037501,-.9436435162934854])),
        ('edge_0p00754_m', short, np.array([.12360237921857284,-1.1433242535150603,
            -.5652173420828509,-.7612710787394626,1.2789502560689592])),
        ('edge_0p0001_m', extreme, np.array([.12360237921857284,-1.1433242535150603,
            -.5652173420828509,-.7612710787394626,1.2789502560689592]))]


def test_direct_mixed_four_structured_fixtures():
    records = []
    for name, fixture, rhs in cases():
        scaled = ScaledMixedFixture(fixture)
        oracle = high_precision_reference(fixture, rhs, dps=80)
        solver = DirectStructuredMixed(fixture.M, fixture.S, fixture.R,
            fixture.stiffness, kappa=fixture.kappa, lam=fixture.lam)
        u,t,report = solver.solve(rhs, scaled.original_action, max_refinement=6,
                                  rtol=1e-8)
        structured_ref = scaled.coords.encode_high_precision(oracle['x_high_precision_decimal'])
        record = dict(name=name, n=fixture.M.shape[0], report=report,
                      high_precision_reference_residual=oracle['reference_residual'],
                      rounded_reference_structured_residual=oracle['high_precision_structured_residual'](
                          structured_ref, scaled.coords),
                      direct_structured_high_precision_residual=oracle['high_precision_structured_residual'](
                          u, scaled.coords),
                      direct_forward_relative_error=float(np.linalg.norm(u-structured_ref)/
                          np.linalg.norm(structured_ref)))
        records.append(record)
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(dict(schema='bodily_mixed_direct_fixture/1',
        status='completed_fixture_evaluation', national_inputs_read=False,
        original_criterion=1e-8, cases=records), indent=2)+'\n')
    assert all(rec['rounded_reference_structured_residual'] <= 1e-8 for rec in records)
    assert all(rec['report']['accepted'] for rec in records), records
