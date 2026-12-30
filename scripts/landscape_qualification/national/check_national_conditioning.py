"""Independent bounded checks using NetworkX routing and direct NumPy reductions.

No dense national matrix, new population or held-out score access. The selected
query IDs come from the metadata-frozen implementation panel.
"""
from pathlib import Path
import json
import time
import resource
import numpy as np
import networkx as nx
from shapely.geometry import LineString, Point
try:
    from .national_network_conditioning import ROOT, NationalConditioner, save_json
except ImportError:
    from national_network_conditioning import ROOT, NationalConditioner, save_json


def networkx_oracle(graph, source_edge, measure, radius, dest_edges, dest_measures):
    source = graph.edges[source_edge]
    fraction = measure/source['length_m']
    x = source['x0']+fraction*(source['x1']-source['x0'])
    y = source['y0']+fraction*(source['y1']-source['y0'])
    ids = graph._candidates(x, y, radius+1.)
    # Candidate enumeration only finds edges; independent directed graph below.
    network = nx.DiGraph()
    def arc(u, v, weight):
        if not network.has_edge(u, v) or network[u][v]['weight'] > weight:
            network.add_edge(u, v, weight=float(weight))
    for idx in ids:
        e = graph.edges[idx]
        if e['access'] not in (1, 2) or e['direction'] == 3: continue
        u, v, length = int(e['u']), int(e['v']), float(e['length_m'])
        # node barrier2/3 stops outgoing travel, not arrival
        if e['direction'] in (0, 1) and graph.nodes['barrier'][u] not in (2, 3):arc(u, v, length)
        if e['direction'] in (0, 2) and graph.nodes['barrier'][v] not in (2, 3):arc(v, u, length)
    virtual = -1
    if source['direction'] in (0, 2) or measure == 0:arc(virtual, int(source['u']), measure)
    if source['direction'] in (0, 1) or measure == source['length_m']:
        arc(virtual, int(source['v']), source['length_m']-measure)
    cost = nx.single_source_dijkstra_path_length(network, virtual, cutoff=radius, weight='weight')
    result = []
    for idx, m in zip(dest_edges, dest_measures):
        e = graph.edges[idx];u, v = int(e['u']), int(e['v'])
        alternatives = []
        if e['access'] in (1, 2):
            if e['direction'] in (0, 1) and graph.nodes['barrier'][u] not in (2, 3):
                alternatives.append(cost.get(u, np.inf)+m)
            if e['direction'] in (0, 2) and graph.nodes['barrier'][v] not in (2, 3):
                alternatives.append(cost.get(v, np.inf)+e['length_m']-m)
            if idx == source_edge:
                delta = m-measure
                if (delta >= 0 and e['direction'] in (0, 1)) or (delta <= 0 and e['direction'] in (0, 2)):
                    alternatives.append(abs(delta))
        d = min(alternatives, default=np.inf)
        result.append(d if d <= radius else np.inf)
    return np.array(result), len(ids), network.number_of_nodes()


def run(root=ROOT):
    root = Path(root);start = time.monotonic();c = NationalConditioner(root)
    selection = json.loads((root/'panel/selection.json').read_text())
    panel_ids = selection['selected_capture_ids']
    picked = np.unique(np.linspace(0, len(panel_ids)-1, 12).astype(int))
    route_records = []
    projection_records = []
    for index in picked:
        cid = panel_ids[index];row = c.capture_row(cid);a = c.attachments['public'][row]
        edge, measure = int(a['edge_index']), float(a['measure_m']);radius = 250.
        px, py = float(c.catalog['capture_e'][row]), float(c.catalog['capture_n'][row])
        point = Point(px, py)
        near = c.graph._candidates(px, py, 10.)
        near = near[c.graph.admitted(near, 'public')]
        expected_min = min(LineString([(c.graph.edges[e]['x0'], c.graph.edges[e]['y0']),
                                      (c.graph.edges[e]['x1'], c.graph.edges[e]['y1'])]).distance(point) for e in near)
        selected_edge = c.graph.edges[edge]
        line = LineString([(selected_edge['x0'], selected_edge['y0']), (selected_edge['x1'], selected_edge['y1'])])
        errors = [abs(float(line.project(point))-measure), abs(expected_min-float(a['offset_m']))]
        if max(errors) > 1e-8:raise AssertionError('Independent Shapely projection differs')
        projection_records.append(dict(capture_id=cid, max_abs_error_m=max(errors)))
        source = c.graph.edges[edge]
        x = source['x0']+(measure/source['length_m'])*(source['x1']-source['x0'])
        y = source['y0']+(measure/source['length_m'])*(source['y1']-source['y0'])
        candidates = c.graph._candidates(x, y, radius)
        candidates = candidates[c.graph.admitted(candidates, 'public')]
        chosen = np.unique(np.r_[edge, candidates[np.linspace(0, len(candidates)-1, min(48, len(candidates))).astype(int)]])
        dm = c.graph.edges['length_m'][chosen]*.37
        expected, edge_count, node_count = networkx_oracle(c.graph, edge, measure, radius, chosen, dm)
        actual = c.graph.distance_to_positions(edge, measure, chosen, dm, radius)
        if not np.array_equal(np.isfinite(expected), np.isfinite(actual)):
            raise AssertionError(f'Route reachability differs for capture{cid}')
        finite = np.isfinite(expected)
        error = float(np.max(abs(expected[finite]-actual[finite]))) if finite.any() else 0.
        if error > 1e-8:raise AssertionError(f'Route distance differs {error}')
        route_records.append(dict(capture_id=cid, destinations=len(chosen), reachable=int(finite.sum()),
                                  max_abs_error_m=error, oracle_edges=edge_count, oracle_nodes=node_count))
    aggregate_records = []
    for cid in selection['dense_capture_ids'][:2]:
        # Direct full-array reduction on two bounded actual neighborhoods.
        result = c.query(capture_id=cid, radii=[50., 100., 250.])
        donor_ids, d = result['donor_capture_ids'], result['donor_distance_m']
        x = c.donor_store.scores(donor_ids).astype(np.float64)
        maximum = 0.
        for i, radius in enumerate([50., 100., 250.]):
            part = x[d <= radius]
            if not len(part):
                assert np.isnan(result['context_mean'][i]).all();continue
            expected = part.mean(axis=0);variance = np.mean((part-expected)**2, axis=0)
            error = max(float(np.max(abs(expected-result['context_mean'][i]))),
                        float(np.max(abs(variance-result['context_variance'][i]))))
            maximum = max(maximum, error)
            np.testing.assert_allclose(result['context_mean'][i], expected, rtol=1e-12, atol=1e-10)
            np.testing.assert_allclose(result['context_variance'][i], variance, rtol=1e-12, atol=1e-10)
        aggregate_records.append(dict(capture_id=cid, donor_count=len(donor_ids), axes=2112, max_abs_error=maximum))
    receipt = dict(status='passed', independent_route_oracle='NetworkX directed bounded graph from compact raw segments',
                   route_checks=route_records, projection_checks=projection_records, aggregate_checks=aggregate_records,
                   elapsed_seconds=time.monotonic()-start, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   limitation='Shared source geometry/access coding; fixtures separately check OSM policies. No validation of geographic truth or scientific utility.')
    save_json(root/'checks/independent_numerics.json', receipt);print(json.dumps(receipt, indent=2))


if __name__ == '__main__':run()
