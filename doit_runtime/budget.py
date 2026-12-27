"""Fixed-byte GPU budget. Keep the small, repeatedly invoked draft bank first."""

from doit_dt.format import LAYERS, PER_LAYER

DRAFT = (0, True)
MAIN = tuple((i, False) for i in LAYERS)


def allocate(hist, avg, mtp, adaptive=True):
    """Split the same record budget across banks, with space for every active batch."""
    if not 1 <= avg <= PER_LAYER:
        raise ValueError("Unexpected cache capacity")
    keys = MAIN + ((DRAFT,) if mtp else ())
    total = avg * len(keys)
    if not adaptive:
        return dict.fromkeys(keys, avg)
    # Never shrink a layer below its simultaneous routing window. For very
    # small budgets the remainder goes to the draft bank before other layers.
    floor = min(avg, max(40, int(avg * 0.62)))
    caps = {}
    if mtp:
        caps[DRAFT] = min(PER_LAYER, total - len(MAIN) * floor)
        total -= caps[DRAFT]
    # A mild prior cushions layer skew in small calibration sets. Retain
    # a guaranteed baseline and distribute the rest by observed expert diversity.
    weights = {key: (32 + sum(c > 0 for c in hist[str(key[0])])) ** 1.35 for key in MAIN}
    caps.update(dict.fromkeys(MAIN, floor))
    spare = total - floor * len(MAIN)
    while spare:
        eligible = [key for key in MAIN if caps[key] < PER_LAYER]
        norm = sum(weights[k] for k in eligible)
        quota = {k: spare * weights[k] / norm for k in eligible}
        for key in eligible:
            add = min(PER_LAYER - caps[key], int(quota[key]))
            caps[key] += add
            spare -= add
        for key in sorted(eligible, key=lambda k: quota[k] % 1, reverse=True):
            if spare and caps[key] < PER_LAYER:
                caps[key] += 1
                spare -= 1
    return caps
