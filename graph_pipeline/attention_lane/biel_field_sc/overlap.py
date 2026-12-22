"""Support-aware overlap inventory of a fit set (handoff 2026-10-20, item 1), built from FIT campaigns and recorded captures only, with bounded
memory (KD-tree ball queries in chunks; no dense all-pairs matrix; campaign pairs accumulated sparsely).

At each radius R: per fit capture, the distinct campaigns and providers of fit captures within R (its own included); per campaign, the share
of its captures that have another campaign within R (overlap share) and its overlap degree; the campaign overlap graph (campaigns k, k'
joined when a capture of k has a capture of k' within R; 'robust' when that holds for >= robust_min captures in BOTH directions) and its
connected components; provider x provider overlap shares; places (captures and supported lattice nodes) with a single campaign; undated
captures (each its own campaign key). Overlap means repeated LOCAL DISTRIBUTIONS (both campaigns photographed the neighbourhood); it never
assumes that nearby individual views show the same object or heading.

Support for the decomposition (recipe s.3). Overlap is NECESSARY support, not a proof of identification: a campaign residual is modelled as
location-independent, so its level relative to other campaigns can only be tied through places both photographed (the analogue of worker /
firm effects within connected sets); even within one connected overlap component the shared / campaign split is identified only under
the model's assumptions (a location-independent tilt over shared local distributions, comparable local view distributions where campaigns
meet), and numerical centring alone identifies nothing. Between components, and for a campaign without any overlap, the relative level is
set by the residual prior and the centring convention alone. Hence (review r1, R1-2) every neighbourhood is decomposed only WITHIN one
overlap component (at the flag radius, 50 m by default):
  comparability  main                     every capture belongs to the MAIN component (the largest by fit captures)
                 main_other_excluded      main-component captures are decomposed; captures of other components stay observed only
                 other_component          all captures in one non-main component: a component-specific decomposition, NOT comparable
                                          with the main component (excluded from cross-place rankings)
                 mixed_other_components   captures of >= 2 non-main components and none of the main one: decomposition WITHHELD
  bridge         robust | weak            the decomposed campaigns lie in one robust component (>= robust_min captures overlapping in both
                                          directions) or are connected only through non-robust overlap (weak: labelled; prior-sensitive)
  flag (on the decomposed captures)
                 unsupported              no fit capture within R
                 thin                     one decomposed capture (no distribution)
                 single_campaign_isolated one campaign whose overlap component holds no other campaign: separation WITHHELD
                 single_campaign          one campaign that overlaps others elsewhere: the shared law rests on the location-independence of its residual
                 multi_campaign           >= 2 campaigns of one provider
                 multi_provider           >= 2 providers
                 mixed_components         (mixed_other_components) separation WITHHELD
The observed description (every capture) is always kept."""
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from biel_field_ms_r3.spatial import CaptureIndex, lattice_nodes

FLAGS = ('unsupported', 'thin', 'single_campaign_isolated', 'single_campaign', 'multi_campaign', 'multi_provider', 'mixed_components')
WITHHELD = ('unsupported', 'thin', 'single_campaign_isolated', 'mixed_components')
COMPARABILITY = ('none', 'main', 'main_other_excluded', 'other_component', 'mixed_other_components')
COMPARABLE = ('main', 'main_other_excluded')   # cross-place comparisons and rankings use only these (and never a withheld flag)
BRIDGE = ('n/a', 'robust', 'weak')


def _q(a):
    a = np.asarray(a, np.float64); a = a[np.isfinite(a)]
    return dict(mean=float(a.mean()), p10=float(np.quantile(a, .1)), median=float(np.median(a)), p90=float(np.quantile(a, .9)), max=float(a.max())) if len(a) else None


def capture_campaigns(I, campaign_of_row):
    """Campaign key code of every capture of a CaptureIndex (its first row's)."""
    return np.asarray(campaign_of_row[I.rows_by_capture[I.start]], np.int64)


def inventory(T, fit, radii=(25.0, 50.0, 100.0, 200.0, 400.0), robust_min=3, chunk=2048, provider_names=None, view=None, log=print):
    """The overlap inventory at every radius (dict) and per-capture / per-campaign arrays (dict of numpy arrays) for the fit rows."""
    fit = np.asarray(fit, np.int64); I = CaptureIndex(T.coords, T.capture, fit, T.campaign, T.provider); C = I.n_captures
    ccamp = capture_campaigns(I, T.campaign); cprov = np.asarray(I.provider, np.int64); keys, ck = np.unique(ccamp, return_inverse=True); K = len(keys)
    kprov = np.zeros(K, np.int64); kprov[ck] = cprov; undated = ~np.asarray(T.campaign_date_known[I.rows_by_capture[I.start]], bool)
    P = int(cprov.max()) + 1 if provider_names is None else len(provider_names); names = provider_names or [str(p) for p in range(P)]
    rep = dict(population='fit rows of the protocol (stop and scored rows never enter)', captures=int(C), campaigns=int(K), providers=int(len(np.unique(cprov))), undated_captures=int(undated.sum()),
               campaigns_by_provider={names[p]: int((kprov == p).sum()) for p in range(P)}, captures_by_provider={names[p]: int((cprov == p).sum()) for p in range(P)}, radii={})
    arrays = dict(capture_xy=I.xy, capture_campaign=ck.astype(np.int64), capture_provider=cprov, campaign_keys=keys, campaign_provider=kprov)
    for R in radii:
        ncamp = np.zeros(C, np.int32); nprov = np.zeros(C, np.int8); ncap = np.zeros(C, np.int32); rows_e, cols_e = [], []; has_p = np.zeros((C, P), bool)
        for s in range(0, C, chunk):
            balls = I.tree.query_ball_point(I.xy[s:s + chunk], R)
            for j, b in enumerate(balls):
                b = np.asarray(b, np.int64); c = s + j; kk = np.unique(ck[b]); pp = np.unique(cprov[b]); ncamp[c] = len(kk); nprov[c] = len(pp); ncap[c] = len(b); has_p[c, pp] = True
                other = kk[kk != ck[c]]
                if len(other): rows_e.append(np.full(len(other), ck[c], np.int64)); cols_e.append(other)
        if rows_e:
            r_ = np.concatenate(rows_e); c_ = np.concatenate(cols_e)
            A = coo_matrix((np.ones(len(r_)), (r_, c_)), shape=(K, K)).tocsr()   # A[k, k'] = number of k's captures with a capture of k' within R
        else: A = coo_matrix((K, K)).tocsr()
        any_edge = ((A > 0).astype(np.int8) + (A.T > 0).astype(np.int8)) > 0
        robust = (A.minimum(A.T) >= robust_min)
        n_any, comp_any = connected_components(any_edge, directed=False); n_rob, comp_rob = connected_components(robust, directed=False)
        size_any = np.bincount(comp_any, minlength=n_any); size_rob = np.bincount(comp_rob, minlength=n_rob)
        cap_comp = comp_any[ck]; big = int(np.argmax(np.bincount(cap_comp, minlength=n_any)))
        degree = np.asarray((A > 0).sum(1)).ravel(); share = np.bincount(ck, weights=(ncamp > 1).astype(np.float64), minlength=K) / np.maximum(np.bincount(ck, minlength=K), 1)
        # share of provider-p captures with a provider-p2 capture within R (from the same ball queries)
        prov_overlap = {names[p]: {names[p2]: float(has_p[cprov == p, p2].mean()) for p2 in range(P) if p2 != p} for p in range(P) if (cprov == p).any()}
        isolated = size_any[comp_any] == 1
        rr = dict(radius_m=float(R), captures_per_neighbourhood=_q(ncap), campaigns_per_neighbourhood=_q(ncamp),
                  share_captures_single_campaign=float(np.mean(ncamp == 1)), share_captures_single_provider=float(np.mean(nprov == 1)),
                  single_campaign_share_by_provider={names[p]: float(np.mean(ncamp[cprov == p] == 1)) for p in range(P) if (cprov == p).any()},
                  components_any=int(n_any), components_robust=int(n_rob), largest_component_any=dict(campaigns=int(size_any.max()), captures_share=float(np.mean(cap_comp == big))),
                  largest_component_robust_campaigns=int(size_rob.max()), isolated_campaigns=int(isolated.sum()),
                  isolated_campaigns_by_provider={names[p]: int((isolated & (kprov == p)).sum()) for p in range(P)},
                  isolated_captures_share=float(np.mean(isolated[ck])), undated_captures_isolated_share=float(np.mean(isolated[ck][undated])) if undated.any() else None,
                  campaign_overlap_share=_q(share), campaign_overlap_degree=_q(degree), provider_overlap_share=prov_overlap)
        rep['radii'][str(R)] = rr; key = f'{R:g}'
        arrays.update({f'r{key}_capture_campaigns': ncamp, f'r{key}_capture_providers': nprov, f'r{key}_campaign_component': comp_any.astype(np.int64), f'r{key}_campaign_component_robust': comp_rob.astype(np.int64),
                       f'r{key}_campaign_degree': degree.astype(np.int64), f'r{key}_campaign_overlap_share': share.astype(np.float64), f'r{key}_component_size': size_any[comp_any].astype(np.int64)})
        log(f"overlap R={R:g} m: single-campaign captures {rr['share_captures_single_campaign']:.3f}, components {n_any} (largest {size_any.max()} campaigns, {rr['largest_component_any']['captures_share']:.3f} of captures), isolated campaigns {int(isolated.sum())}")
    if view is not None:   # orientation / view metadata DISCLOSURE (never used by a model)
        v = view.set_index('row').reindex(T.rows[fit]); rep['orientation_availability'] = {names[p]: v.orientation_source[T.provider[fit] == p].value_counts(normalize=True).round(4).to_dict() for p in range(P) if (T.provider[fit] == p).any()}
        pv = pd.crosstab(T.campaign_key[fit], v.provider_view.values, normalize='index'); top = pd.Series(T.campaign[fit]).value_counts().index[:40]
        names_by_code = pd.Series(T.campaign_key[fit], index=T.campaign[fit]).groupby(level=0).first()
        rep['view_mix_largest_campaigns'] = {str(names_by_code[c]): {k: round(float(x), 4) for k, x in pv.loc[names_by_code[c]].items() if x > 0} for c in top}
        rep['view_note'] = ('view types differ by provider and campaign (Apple faces / Google relative faces / single views for Mapillary and user photographs); '
                            'an absolute heading exists only for Apple (panorama orientation + face) and part of Mapillary: orientation is disclosed, not modelled')
    return rep, arrays


def component_context(inv_arrays, flag_radius=50.0):
    """Per overlap campaign (index into campaign_keys): its any-overlap and robust components at the flag radius and the size (campaigns)
    of its component; the MAIN component = the any-overlap component holding most fit captures."""
    ck = inv_arrays['capture_campaign']; comp = np.asarray(inv_arrays[f'r{flag_radius:g}_campaign_component'], np.int64); comp_r = np.asarray(inv_arrays[f'r{flag_radius:g}_campaign_component_robust'], np.int64)
    return dict(comp=comp, comp_robust=comp_r, size=np.bincount(comp)[comp], main=int(np.argmax(np.bincount(comp[ck]))), flag_radius=float(flag_radius))


def support_of(cap_campaign, cap_provider, cap_comp, cap_comp_robust, cap_comp_size, main):
    """The decomposition support of ONE neighbourhood from its captures' campaign ids, providers, any-overlap and robust components and the
    size (campaigns) of each capture's component; main = the main component id. Shared by the export's node files and every query route, so
    their flags agree by construction. Returns dict(flag, comparability, bridge, decompose (bool mask over the captures), component,
    n_other_captures, other_components)."""
    n = len(cap_campaign); cap_comp = np.asarray(cap_comp, np.int64)
    if n == 0: return dict(flag='unsupported', comparability='none', bridge='n/a', decompose=np.zeros(0, bool), component=-1, n_other_captures=0, other_components=0)
    in_main = cap_comp == main
    if in_main.any(): sel = in_main; comparability = 'main' if in_main.all() else 'main_other_excluded'; component = int(main)
    else:
        cs = np.unique(cap_comp)
        if len(cs) > 1: return dict(flag='mixed_components', comparability='mixed_other_components', bridge='n/a', decompose=np.zeros(n, bool), component=-1, n_other_captures=int(n), other_components=int(len(cs)))
        sel = np.ones(n, bool); comparability = 'other_component'; component = int(cs[0])
    kk, first = np.unique(np.asarray(cap_campaign)[sel], return_index=True)
    if sel.sum() == 1: flag = 'thin'
    elif len(kk) == 1: flag = 'single_campaign_isolated' if int(np.asarray(cap_comp_size)[sel][first[0]]) == 1 else 'single_campaign'
    elif len(np.unique(np.asarray(cap_provider)[sel])) == 1: flag = 'multi_campaign'
    else: flag = 'multi_provider'
    bridge = 'n/a' if len(kk) < 2 else ('robust' if len(np.unique(np.asarray(cap_comp_robust)[sel])) == 1 else 'weak')
    other = ~sel
    return dict(flag=flag, comparability=comparability, bridge=bridge, decompose=sel, component=component, n_other_captures=int(other.sum()), other_components=int(len(np.unique(cap_comp[other]))) if other.any() else 0)


def node_flags(T, fit, inv_arrays, r, footprint, flag_radius=50.0, min_captures=1):
    """Supported lattice nodes at scale r over the fit captures with their support counts, flag, comparability, bridge and the captures that
    enter the decomposition (support_of with the overlap components at `flag_radius`). Returns (centres, members (capture positions),
    table dict incl. 'decompose' (per node, the decomposed member positions))."""
    I = CaptureIndex(T.coords, T.capture, fit, T.campaign, T.provider); centres, members, rep = lattice_nodes(I, r, footprint, min_captures=min_captures)
    e0, n0, wd = footprint['e_min'], footprint['n_min'], footprint['width_m']   # the frame: lattice points past its edge are not exported (the query refuses them too)
    inside = (centres[:, 0] >= e0) & (centres[:, 0] <= e0 + wd) & (centres[:, 1] >= n0) & (centres[:, 1] <= n0 + wd); rep = dict(rep, centres_outside_frame_dropped=int((~inside).sum()))
    centres = centres[inside]; members = [members[i] for i in np.flatnonzero(inside)]
    ck = inv_arrays['capture_campaign']; cprov = inv_arrays['capture_provider']; ctx = component_context(inv_arrays, flag_radius)
    cc, ccr, csz = ctx['comp'][ck], ctx['comp_robust'][ck], ctx['size'][ck]
    n = len(centres); ncap = np.zeros(n, np.int32); ncamp = np.zeros(n, np.int32); nprov = np.zeros(n, np.int8); flag = np.zeros(n, np.int8); undated = np.zeros(n, np.int32)
    comparability = np.zeros(n, np.int8); bridge = np.zeros(n, np.int8); component = np.full(n, -1, np.int64); n_other = np.zeros(n, np.int32); other_comps = np.zeros(n, np.int32); decompose = []
    und = ~np.asarray(T.campaign_date_known[I.rows_by_capture[I.start]], bool)
    for i, m in enumerate(members):
        ncap[i] = len(m); ncamp[i] = len(np.unique(ck[m])); nprov[i] = len(np.unique(cprov[m])); undated[i] = int(und[m].sum())
        s_ = support_of(ck[m], cprov[m], cc[m], ccr[m], csz[m], ctx['main'])
        flag[i] = FLAGS.index(s_['flag']); comparability[i] = COMPARABILITY.index(s_['comparability']); bridge[i] = BRIDGE.index(s_['bridge']); component[i] = s_['component']
        n_other[i] = s_['n_other_captures']; other_comps[i] = s_['other_components']; decompose.append(np.asarray(m)[s_['decompose']])
    return centres, members, dict(captures=ncap, campaigns=ncamp, providers=nprov, undated_captures=undated, flag=flag, flag_names=np.asarray(FLAGS), comparability=comparability,
                                  comparability_names=np.asarray(COMPARABILITY), bridge=bridge, bridge_names=np.asarray(BRIDGE), component=component, main_component=np.int64(ctx['main']),
                                  other_component_captures=n_other, other_components=other_comps, decomposed_captures=np.array([len(x) for x in decompose], np.int32), decompose=decompose, lattice=rep)


def scored_support(T, fit, rows, inv_arrays, radius=50.0, chunk=4096):
    """Support of evaluated rows relative to the FIT set (columns, never filters): fit campaigns and providers within radius, whether a fit
    capture of the row's own provider lies within radius, and whether a campaign of the largest overlap component (at that radius) does."""
    I = CaptureIndex(T.coords, T.capture, fit, T.campaign, T.provider); ck = inv_arrays['capture_campaign']; cprov = inv_arrays['capture_provider']
    comp = inv_arrays[f'r{radius:g}_campaign_component']; big = int(np.argmax(np.bincount(comp[ck])))
    rows = np.asarray(rows, np.int64); n = len(rows); nc = np.zeros(n, np.int32); npv = np.zeros(n, np.int8); same_p = np.zeros(n, np.int8); main = np.zeros(n, np.int8)
    for s in range(0, n, chunk):
        for j, b in enumerate(I.tree.query_ball_point(T.coords[rows[s:s + chunk]], radius)):
            b = np.asarray(b, np.int64); i = s + j
            if not len(b): continue
            kk = np.unique(ck[b]); nc[i] = len(kk); npv[i] = len(np.unique(cprov[b])); same_p[i] = int(np.any(cprov[b] == T.provider[rows[i]])); main[i] = int(np.any(comp[kk] == big))
    return dict(fit_campaigns=nc, fit_providers=npv, same_provider_fit=same_p, main_component=main)
