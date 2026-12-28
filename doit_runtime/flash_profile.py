"""Static Flash calibration contains only aggregate counts, never user conversations."""

import json
import math


def load_profile(path, revision, layers):
    if not path.is_file():
        return None
    data = json.loads(path.read_bytes())
    if data.get("revision") != revision:
        return None
    counts = {layer: data["counts"][str(layer)] for layer in layers}
    if not all(
        len(row) == 512
        and all(type(x) is int and x >= 0 for x in row)
        and sum(row) == 10 * data["tokens"]
        for row in counts.values()
    ):
        raise ValueError("Invalid Flash routing profile")
    return counts


def placement(counts, layers, capacity):
    """Allocate an exact budget. Guarantee a floor, then rank by marginal frequency."""
    if not 0 <= capacity <= len(layers) * 512:
        raise ValueError("Invalid Flash record budget")
    if not counts:
        return {
            layer: sorted(range(capacity // len(layers) + int(n < capacity % len(layers))))
            for n, layer in enumerate(layers)
        }
    floor = min(capacity // len(layers), max(1, int(capacity * 0.4 / len(layers))))
    base = {}
    pool = []
    for layer in layers:
        order = sorted(range(512), key=lambda i: (-counts[layer][i], i))
        base[layer] = order[:floor]
        pool.extend(
            (-counts[layer][expert], n, layer, expert) for n, expert in enumerate(order[floor:])
        )
    for _, _, layer, expert in sorted(pool)[: capacity - floor * len(layers)]:
        base[layer].append(expert)
    return base


def boot_order(counts, layers, allocated):
    """Fill the host tier by expected reuse, skipping all already resident GPU rows."""
    if not counts:
        return []
    remaining = []
    for layer in layers:
        resident = set(allocated[layer])
        ordered = sorted(
            (i for i, n in enumerate(counts[layer]) if i not in resident and n),
            key=lambda i: (-counts[layer][i], i),
        )
        remaining.extend(
            (-counts[layer][expert], rank, layer, expert) for rank, expert in enumerate(ordered)
        )
    return [(layer, i) for _, _, layer, i in sorted(remaining)]


def initial_score(n):
    return min(4.0, 0.8 * math.log2(1 + n))
