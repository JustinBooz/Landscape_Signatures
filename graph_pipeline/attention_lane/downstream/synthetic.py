"""Planted synthetic scene-graph tables in the real schema (registration section 7). Engineering evidence only.

positive : outcome = f(composition) + g(arrangement) + noise, where g depends on WHERE the landscape-role mass sits
           (mass-weighted row) and on the row-depth correlation - quantities a composition-only model cannot see
null     : outcome = f(composition) + noise
Both generators share the composition process; the arrangement process is independent of composition by construction.
"""
import json
import numpy as np
import pandas as pd
from contract import LAYERS, ROLES

CELL = 518 / 8


def _node_row(gi, L, j, area, row, col, dist, tier, zone, hz, ori, masses, cls, rng):
    return dict(global_index=gi, layer=L, depth=3, heap_id=7 + j, group_d2=j // 2, group_d1=j // 4, exists=True, reason_missing='',
                patches=int(max(1, round(area * 1089))), area_share=area, row_min=int(max(0, row * 32 - 4)), row_max=int(min(32, row * 32 + 4)),
                col_min=int(max(0, col * 32 - 4)), col_max=int(min(32, col * 32 + 4)), centroid_row=row * 32, centroid_col=col * 32,
                pieces=1, largest_piece_share=1.0, pieces_8c=1, largest_piece_share_8c=1.0, boundary_share=0.05,
                nonE_attention_share=0.01, dist_m=dist, dist_tier=tier, logdepth_mad=0.2 if np.isfinite(dist) else np.nan,
                logdepth_iqr=0.3 if np.isfinite(dist) else np.nan, valid_depth_share=1.0 if np.isfinite(dist) else 0.0,
                normal_valid_share=1.0 if np.isfinite(dist) else 0.0, distance_zone=zone, above_below_horizon=hz, surface_orientation=ori,
                orientation_frame='MoGe-3 estimated up', ground_geometry_m=np.nan, ground_moge_m=np.nan,
                cls_attention_heads=np.full(16, cls), head_dispersion_mean=0.05,
                cls_removed_heads=[np.array([0.5, 0.2])] * 16, patch_removed_heads=[np.array([0.01, 0.2])] * 16,
                all_atom_count=0, **{f'mass_{r}': float(v) for r, v in zip(ROLES, masses)})


def synthetic_tables(n_images=300, seed=0, planted='positive', n_atoms_active=400, layers=(12,), noise=0.5, block_km=10):
    rng = np.random.default_rng(seed)
    role_of_atom = rng.choice(5, size=32768, p=[0.75, 0.05, 0.03, 0.15, 0.02])
    scenes = []; nodes = []; edges = []; atoms = []; rels = []; truth = []
    # a low-rank composition process: 6 latent scene factors -> atom activations
    B = np.abs(rng.standard_normal((6, 32768))) * (rng.random((6, 32768)) < 0.05)
    sources = np.array(['google', 'apple', 'mapillary_pano_ch', 'flickr'])
    for i in range(n_images):
        gi = 10_000_000 + i
        z = np.abs(rng.standard_normal(6)); act = z @ B; active = np.flatnonzero(act > np.quantile(act[act > 0], 1 - n_atoms_active / max((act > 0).sum(), 1))) if (act > 0).any() else np.array([], int)
        act = act / (act.max() + 1e-9) * 0.4
        # arrangement process, independent of z: where the landscape mass sits and how depth relates to row
        parts = 8; area = rng.dirichlet(np.ones(parts) * 3); rows = rng.random(parts); cols = rng.random(parts)
        depth_slope = rng.uniform(-1, 1)                     # row-depth relation of this scene
        logd = 2.5 + depth_slope * (rows - 0.5) * 2 + rng.normal(0, 0.3, parts); valid = rng.random(parts) > 0.2
        dist = np.where(valid, np.exp(logd), np.nan)
        # which parts hold the landscape mass: arrangement variable a1 = mass-weighted row of landscape mass
        share = rng.dirichlet(np.ones(parts))               # split of each atom's activation across parts
        x = 500 + 3000 * (rng.random() - 0.5) * np.array([1, 0])[0]; y = 0
        e_m = 2483_000 + rng.random() * 350_000; n_m = 1072_000 + rng.random() * 228_000
        src = sources[i % 4]
        scenes.append(dict(global_index=gi, image_uid=f'synthetic{i:06d}', embedding_file='synthetic.pt', row_index_in_file=i, sample_key=f'syn_{i}', image_type='img',
                           source=src, place=i, E=64, U=0, C=0, status='ok', reason='', lv95_easting=e_m, lv95_northing=n_m, stl_type=1, capture_date='2021-06',
                           camera_make=None, camera_model=None, fov_variant='fov90', fov_known=True, support_patches=1089, provenance_json=json.dumps(dict(atom_inputs={'synthetic': 'planted'}))))
        masses = np.zeros((parts, 5))
        for L in layers:
            for a in active:
                for j in range(parts):
                    v = float(act[a] * share[j])
                    if v <= 0: continue
                    atoms.append(dict(global_index=gi, layer=L, heap_id=7 + j, atom=int(a), activation=v, overlap_area_px=float(area[j] * CELL * CELL * 64), corrected_role=ROLES[role_of_atom[a]]))
                    masses[j, role_of_atom[a]] += v
            cls = rng.dirichlet(np.ones(parts))
            for j in range(parts):
                tier = 'no_depth' if not valid[j] else ('metric' if dist[j] <= 45 else ('rough' if dist[j] <= 100 else 'order_only'))
                zone = None if not valid[j] else ('near' if dist[j] < 24 else ('far' if dist[j] > 37.5 else '30m_transition'))
                hz = 'above' if rows[j] < 0.4 else ('below' if rows[j] > 0.6 else 'straddles')
                ori = 'up' if valid[j] and rows[j] > 0.5 else ('towards' if valid[j] else None)
                nodes.append(_node_row(gi, L, j, float(area[j]), float(rows[j]), float(cols[j]), float(dist[j]), tier, zone, hz, ori, masses[j], float(cls[j]), rng))
            A = rng.dirichlet(np.ones(parts), size=parts) * 0.5
            for a in range(parts):
                for b in range(a + 1, parts):
                    touch = bool(abs(rows[a] - rows[b]) + abs(cols[a] - cols[b]) < 0.6)
                    both = valid[a] and valid[b]
                    rd = None if not both else ('a_nearer' if dist[a] * 1.25 < dist[b] else ('b_nearer' if dist[b] * 1.25 < dist[a] else 'indeterminate'))
                    br = ('occlusion_boundary' if (touch and rd in ('a_nearer', 'b_nearer') and rng.random() < 0.5) else 'touching') if touch and both else None
                    occ = None if not (both and br) else ('a_occludes_b' if rd == 'a_nearer' and br == 'occlusion_boundary' else ('b_occludes_a' if rd == 'b_nearer' and br == 'occlusion_boundary' else ('none' if br == 'touching' else 'undetermined')))
                    edges.append(dict(global_index=gi, layer=L, node_a=7 + a, node_b=7 + b, both_exist=True, reason='', attention_a_to_b=float(A[a, b]), attention_b_to_a=float(A[b, a]),
                                      attention_a_to_b_head_sd=0.05, attention_b_to_a_head_sd=0.05, touches=touch, shared_boundary_4c=int(10 * touch), contact_8c_only=False,
                                      semantic_cos=float(np.corrcoef(masses[a] + 1e-6, masses[b] + 1e-6)[0, 1]) if masses[a].sum() > 0 and masses[b].sum() > 0 else 0.0, shared_top_atoms=1, shared_atoms=np.array([1, 2]), shared_terms_json='{}',
                                      a_left_of_b=bool(cols[a] < cols[b]), a_above_b_in_image=bool(rows[a] < rows[b]), above_below_horizon=[0, 0], horizon_reason='',
                                      dist_a_m=float(dist[a]), dist_b_m=float(dist[b]), tier_a='metric', tier_b='metric', relative_depth=rd, depth_reason='' if both else 'no depth or order-only tier',
                                      occludes=occ, occlusion_reason='', front_behind=None if rd is None else ('a_in_front_of_b' if rd == 'a_nearer' else ('b_in_front_of_a' if rd == 'b_nearer' else 'undetermined')),
                                      boundary_pairs=int(10 * touch), boundary_valid_pairs=int(10 * touch * both), boundary_jump_pairs=int(6 * (br == 'occlusion_boundary')), boundary_jump_share=None,
                                      boundary_relation=br, boundary_reason='', boundary_sensitivity_json='{}'))
            for mth in range(parts):
                for a in range(parts):
                    for b in range(a + 1, parts):
                        if mth in (a, b): continue
                        ok3 = valid[a] and valid[b] and valid[mth]
                        db = None if not ok3 else bool(min(dist[a], dist[b]) * 1.25 < dist[mth] < max(dist[a], dist[b]) / 1.25)
                        p = np.array([cols[mth], rows[mth]]); u = np.array([cols[a], rows[a]]); v = np.array([cols[b], rows[b]]); den = float((v - u) @ (v - u)); t = float((p - u) @ (v - u) / den) if den else None
                        rels.append(dict(global_index=gi, layer=L, node_middle=7 + mth, node_a=7 + a, node_b=7 + b, depth_between=db, depth_reason='' if ok3 else 'missing depth',
                                         image_segment_t=t, image_line_residual=float(np.linalg.norm(p - (u + t * (v - u)))) if t is not None else None, interpretation='synthetic'))
        land = masses[:, 0]; a1 = float((land * rows).sum() / max(land.sum(), 1e-9)); a2 = depth_slope
        f_comp = float(z @ np.array([1.0, -0.5, 0.8, 0.0, 0.3, -0.2]))
        truth.append(dict(global_index=gi, f_comp=f_comp, a1=a1, a2=a2, group=int(i // 4)))
    truth = pd.DataFrame(truth); rng2 = np.random.default_rng(seed + 1)
    if planted == 'positive': y = truth.f_comp + 2.0 * (truth.a1 - 0.5) + 1.0 * truth.a2 + rng2.normal(0, noise, len(truth))
    elif planted == 'null': y = truth.f_comp + rng2.normal(0, noise, len(truth))
    else: raise ValueError(planted)
    truth['y'] = y.to_numpy()
    tables = dict(scenes=pd.DataFrame(scenes), nodes=pd.DataFrame(nodes), edges=pd.DataFrame(edges), atoms=pd.DataFrame(atoms), relations=pd.DataFrame(rels))
    tables['candidates'] = tables['scenes'][['global_index', 'place', 'source']].assign(eligible=True, direction=1, target_percentile=5, label='L01', eligibility_reason='eligible', in_domain=True, U=0)
    return tables, truth
