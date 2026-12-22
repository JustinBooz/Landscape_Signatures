"""Enforce a single declared temporal score recipe during location screening.

Missing primary observations must remain missing. Alternative cube recipes are
useful sensitivities and cannot silently replace the primary recipe for a subset.
This policy adds no exterior-cell threshold or qualitative eligibility decision.
"""
import numpy as np


def primary_pair_scores(before, after, dimensions=2112):
    """Return two finite primary vectors or an explicit reason for rejection.

    Inputs are per-endpoint recipe mappings. A ``crop`` value of None means the
    endpoint had no supported observations or its primary score file was absent.
    Other recipe keys are deliberately ignored for primary admission.
    """
    vectors, reasons = [], []
    for label, recipes in (('before', before), ('after', after)):
        value = recipes.get('crop')
        if value is None:
            reasons.append(label + ':missing_primary_crop_score')
            continue
        vector = np.asarray(value)
        if vector.shape != (dimensions,):
            reasons.append(label + ':wrong_primary_score_shape')
        elif not np.isfinite(vector).all():
            reasons.append(label + ':nonfinite_primary_score')
        else:
            vectors.append(vector)
    return (tuple(vectors) if not reasons else None), reasons
