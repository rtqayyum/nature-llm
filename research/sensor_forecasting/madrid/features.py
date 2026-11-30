"""Features available with a hidden target street and one quarter-hour reporting buffer."""
import numpy as np
from design import geometry


def clock(targets, slots):
    tod, weekday = slots % 96, (slots // 96 + 3) % 7
    cols = [np.sin(tod*2*np.pi/96), np.cos(tod*2*np.pi/96),
            np.sin(tod*4*np.pi/96), np.cos(tod*4*np.pi/96),
            np.sin(weekday*2*np.pi/7), np.cos(weekday*2*np.pi/7), weekday >= 5]
    shape = len(targets), len(slots)
    return [np.broadcast_to(v, shape) for v in cols]


def graph_features(targets, donors, load, slots, forecasts=None):
    dist, orient = geometry(targets, donors)
    near = np.argsort(dist, axis=1, kind="stable")[:, :4]
    distance = np.take_along_axis(dist, near, axis=1)
    rows = donors.index.to_numpy()[near]
    inv = 1 / (distance + 100)
    shape = len(targets), len(slots)
    cols = clock(targets, slots)
    for vals in [(targets.x.to_numpy()-440000)/10000, (targets.y.to_numpy()-4474000)/10000,
                 targets.dx, targets.dy, distance[:,0]/1000, distance[:,3]/1000]:
        cols.append(np.broadcast_to(np.asarray(vals)[:,None], shape))
    recent = load[rows[:,:,None], np.maximum(slots-1, 0)]
    cols.extend([recent[:,k,:] for k in range(4)])
    cols.append(np.isfinite(recent).sum(axis=1))
    # Both tree sizes may use all 32 causal readings of the closest monitor.
    for lag in range(1, 33):
        a = load[rows[:,0,None], np.maximum(slots-lag, 0)].copy()
        a[:, slots < lag] = np.nan
        if lag > 1:
            cols.append(a)
    for lag in [1, 2, 4, 8, 16, 32]:
        v = load[rows[:,:,None], np.maximum(slots-lag, 0)].copy()
        v[:,:,slots < lag] = np.nan
        weights = np.isfinite(v) * inv[:,:,None]
        total = weights.sum(axis=1)
        cols.append(np.divide(np.nansum(v*weights, axis=1), total,
                              out=np.full(shape, np.nan), where=total>0))
    for direction in (1, 2):
        masked = np.where(orient==direction, dist, np.inf)
        closest = masked.argmin(axis=1)
        usable = np.isfinite(masked.min(axis=1)) & (masked.min(axis=1)<=4000)
        observations = load[donors.index.to_numpy()[closest,None], slots-1].copy()
        observations[~usable] = np.nan
        cols.append(observations)
    if forecasts is not None:
        # Two steps ahead of the last available reading, evaluated at the nearest donor.
        for q in range(3):
            cols.append(forecasts[rows[:,0,None], slots, q])
    return np.stack(cols, axis=2).astype(np.float32)
