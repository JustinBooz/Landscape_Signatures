"""Rank already-scored pair alternatives without loading models or torch.

Scores must already reflect feasibility against the other fixed panel locations.
Different locations are separated from the current place and one another; pairs
at the current place remain available separately as image variants.
"""
import math


def ranked_pair_alternatives(scores, pairs, current_index, min_sep_m, limit):
    if len(scores) != len(pairs):
        raise ValueError("One score is required per temporal pair")
    if not 0 <= current_index < len(pairs):
        raise ValueError("Current pair index is out of range")
    if not math.isfinite(min_sep_m) or min_sep_m < 0:
        raise ValueError("Minimum separation must be finite and nonnegative")
    if not isinstance(limit, int) or limit < 0:
        raise ValueError("Alternative limit must be a nonnegative integer")
    current = pairs[current_index]
    current_xy = tuple(map(float, current["xy"]))
    if len(current_xy) != 2 or not all(map(math.isfinite, current_xy)):
        raise ValueError("Current pair needs finite 2D coordinates")
    locations, variants, used_places = [], [], set()
    ranked = sorted((i for i, score in enumerate(scores) if math.isfinite(float(score))),
                    key=lambda i: (-float(scores[i]), i))
    for index in ranked:
        if index == current_index:
            continue
        pair = pairs[index]
        xy = tuple(map(float, pair["xy"]))
        if len(xy) != 2 or not all(map(math.isfinite, xy)):
            continue
        if pair["place"] == current["place"]:
            if len(variants) < limit:
                variants.append(index)
            continue
        if len(locations) >= limit or pair["place"] in used_places:
            continue
        if math.dist(xy, current_xy) < min_sep_m:
            continue
        if all(math.dist(xy, pairs[other]["xy"]) >= min_sep_m for other in locations):
            locations.append(index)
            used_places.add(pair["place"])
    return locations, variants
