"""Spatial selection, common study clocks, and outcome definitions."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

PARTITIONS = {"fit": (0, 14), "cal": (14, 21), "test": (21, 31)}


def issue_slots(split):
    start, stop = PARTITIONS[split]
    # All three records defining an onset are in the split.
    return np.arange(96*start + 1, 96*stop - 1)


def outcome(series, slots, sustained=False, stop=None):
    indices = [-1, 0, 1, 2] if sustained else [-1, 0, 1]
    observed = np.stack([series[:, np.minimum(slots + lag, series.shape[1]-1)] for lag in indices])
    valid = np.all(np.isfinite(observed), axis=0)
    event = (observed[0] < 70) & (observed[1] < 70) & (observed[2] >= 70)
    if sustained:
        event &= observed[3] >= 70
        valid &= slots + 2 < stop
    return np.where(valid, event, np.nan)


def geometry(targets, donors):
    a, b = targets[["x","y"]].to_numpy(), donors[["x","y"]].to_numpy()
    distance = cdist(a, b)
    direction = targets[["dx","dy"]].to_numpy()
    along = ((b[None, :, :] - a[:, None, :]) * direction[:, None, :]).sum(axis=2)
    orientation = np.where(along < -0.4 * distance, 1, np.where(along > 0.4 * distance, 2, 0))
    return distance, orientation


def greedy(kernel, count):
    current = np.ones(len(kernel))
    available = np.ones(kernel.shape[1], dtype=bool)
    order = []
    for _ in range(count):
        gain = np.log1p(kernel / current[:, None]).sum(axis=0)
        take = np.where(available, gain, -np.inf).argmax()
        order.append(take)
        available[take] = False
        current += kernel[:, take]
    return np.array(order)


def association_weights(targets, donors, load, base, distance, orientation):
    """Pool conditional point-biserial association over near neighbors of fit targets."""
    weights = np.zeros((4, 3))
    counts = np.zeros_like(weights, dtype=int)
    slots = issue_slots("fit")
    selected = np.flatnonzero(targets.split.to_numpy() == "fit")
    labels = outcome(load[targets.index[selected]], slots)
    daytype = (((slots//96 + 3) % 7) >= 5).astype(int)  # Aug 1 was Thursday
    period = (slots%96)//16
    for k, row in enumerate(selected):
        order = np.argsort(distance[row], kind="stable")
        reference = base[np.argmin(distance[row, base])]
        ref = load[donors.index[reference], slots-1]
        group = ((6 * daytype + period) * 4
                 + np.where(~np.isfinite(ref), 3, np.digitize(np.nan_to_num(ref), [30, 60])))
        y = labels[k]
        neighbors = [j for j in order[:32] if j != reference and distance[row, j] <= 4000]
        for j in neighbors:
            x = load[donors.index[j], slots-1]
            valid = np.isfinite(x) & np.isfinite(y)
            if valid.sum() < 100 or np.sum(y[valid]) < 2:
                continue
            strata = group[valid]
            freq = np.bincount(strata, minlength=48).clip(1)
            xres = x[valid] - (np.bincount(strata, weights=x[valid], minlength=48) / freq)[strata]
            yres = y[valid] - (np.bincount(strata, weights=y[valid], minlength=48) / freq)[strata]
            variance = np.dot(xres, xres) * np.dot(yres, yres)
            if variance <= 0:
                continue
            signal = (np.dot(xres, yres)**2 / variance) * valid.mean()
            bin_id = np.searchsorted([350, 750, 1500], distance[row, j])
            orient = orientation[row, j]
            weights[bin_id, orient] += signal
            counts[bin_id, orient] += 1
    overall = weights.sum() / max(counts.sum(), 1)
    multiplier = np.clip(np.sqrt(((weights + 20*overall)/(counts+20) + .0001)
                                 / (overall + .0001)), .5, 2)
    table = [{"distance_bin": d, "orientation": o, "pairs": int(counts[d, o]),
              "multiplier": multiplier[d, o]} for d in range(4) for o in range(3)]
    return multiplier, table


def place(sites, load):
    targets, donors = sites[sites.split != "donor"], sites[sites.split == "donor"]
    distance, orient = geometry(targets, donors)
    kernel = np.exp(-distance / 900)
    n5, n10, n20 = (int(np.ceil(len(donors)*q)) for q in [.05, .1, .2])
    order = greedy(kernel, n20)
    mult, table = association_weights(targets, donors, load, order[:n10], distance, orient)
    weighted = kernel * mult[np.digitize(distance, [350, 750, 1500]), orient]
    learned = greedy(weighted, n10)
    random = np.random.default_rng(20240801).permutation(len(donors))[:n10]
    result = {"geo05": order[:n5], "geo10": order[:n10], "geo20": order,
              "learn10": learned, "rand10": random}
    return {k: donors.index[v].to_numpy() for k,v in result.items()}, pd.DataFrame(table)
