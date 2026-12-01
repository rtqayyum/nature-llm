"""Fixed donor predictors and fourteen-day historical commissioning profile."""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier

from sources import panel
from common import sections_of
from episodes import WARMUP
from inputs import build_inputs, geometry
from targets import build_cases

COMBINATIONS = {"combined_half": 0.5, "combined_one": 1., "combined_two": 2.}


def pressure_features(sites, clock, speed, flow, valid, allocation):
    sections = sections_of(sites)
    slots = np.arange(WARMUP, len(clock))
    night = clock[:WARMUP].hour < 6
    day = (clock[:WARMUP].hour >= 6) & (clock[:WARMUP].hour < 22)
    output = np.full((len(sections), len(slots), 33), np.nan, dtype=np.float32)
    for parity in (0, 1):
        used = allocation.query("hidden_parity == @parity and design == 'reference'").id
        idx = sites.index[sites.id.isin(used)].to_numpy()
        donors = sites.loc[idx]
        tg = sections[(sections.band_km // 5) % 2 == parity]
        dist = geometry(tg, donors)
        vel, vol = np.full(speed[idx].shape, np.nan), np.full(flow[idx].shape, np.nan)
        for j, i in enumerate(idx):
            ok = valid[i, :WARMUP]
            vref = np.quantile(speed[i, :WARMUP][ok & night], .85)
            fcal = flow[i, :WARMUP][ok & day]
            if len(fcal) >= 24:
                vol[j] = np.where(valid[i], np.clip(flow[i] / np.quantile(fcal, .85), 0, 4), np.nan)
            vel[j] = np.where(valid[i], speed[i] / vref, np.nan)
        for row, si in enumerate(tg.index):
            signed = donors.marker_km.to_numpy() - (sections.loc[si, "band_km"] + 2.5)
            near = np.flatnonzero(dist[row] <= 15)
            picks = []
            for subset in (near[signed[near] < 0], near[signed[near] >= 0], near):
                picks.append(subset[np.argmin(dist[row, subset])] if len(subset) else None)
            for k, j in enumerate(picks):
                if j is None:
                    continue
                v, q = vel[j], vol[j]
                v1, v2, v4 = v[slots-1], v[slots-2], v[slots-4]
                q1, q2, q4 = q[slots-1], q[slots-2], q[slots-4]
                recent = np.stack([q[slots-lag] for lag in range(1, 5)])
                count = np.isfinite(recent).sum(axis=0)
                mean = np.divide(np.nansum(recent, axis=0), count, out=np.full(len(slots), np.nan), where=count > 0)
                fields = [np.full(len(slots), signed[j]), v1, q1, q2, mean, q1-q4, v1-v2, v1-v4,
                          q1*(1-v1), np.maximum(q1, q4)*np.maximum(v4-v1, 0)]
                output[si, :, 10*k:10*k+10] = np.column_stack(fields)
            if picks[0] is not None and picks[1] is not None:
                a, b = picks[:2]
                output[si, :, 30] = vel[a, slots-1] - vel[b, slots-1]
                output[si, :, 31] = vol[a, slots-1] - vol[b, slots-1]
            output[si, :, 32] = np.isfinite(vol[near][:, slots-1]).sum(axis=0)
    return output


def make_packet(arrays, truth=False):
    sites, clock, speed, flow, valid = arrays
    legacy, alloc = build_inputs(sites, clock, speed, valid)
    if alloc.empty and "design" not in alloc:
        alloc = pd.DataFrame(columns=["region","hidden_parity","design","candidate_sites","rank","id","road","way","section"])
    extra = pressure_features(sites, clock, speed, flow, valid, alloc)
    pkt = {"features": {"reference": legacy["reference"]}, "pressure": np.concatenate([legacy["reference"], extra], axis=2),
           "clock": clock[WARMUP:], "sections": sections_of(sites).section.to_numpy(dtype=str), "allocation": alloc}
    if truth:
        pkt["cases"] = build_cases(sites, clock, speed, valid)
    return pkt


def commissioning(arrays, recent=False):
    sites, clock, speed, _, valid = arrays
    span = slice(-21*96, None) if recent else slice(0, 21*96)
    clock = clock[span]
    cases = build_cases(sites, clock, speed[:, span], valid[:, span])
    clock = clock[WARMUP:]
    assert len(clock) == 14*96
    key = np.asarray(clock.dayofweek*96 + clock.hour*4 + clock.minute//15)
    masks, hits = [], []
    for c in cases:
        masks.append(np.bincount(key, weights=c["mask"], minlength=672).reshape(7, 96))
        hits.append(np.bincount(key, weights=c["mask"] & c["y"], minlength=672).reshape(7, 96))
    den, num = [gaussian_filter1d(np.array(x), sigma=2., axis=2, mode="wrap") for x in (masks, hits)]
    dow = np.arange(7)
    weights = np.where((dow[:, None] < 5) == (dow < 5), 1., .05) + .5*np.eye(7)
    den, num = [np.einsum("ij,sjq->siq", weights, x) for x in (den, num)]
    prevalence = (np.sum(hits) + 1) / (np.sum(masks) + 2)
    background = (num.sum(axis=0) + 20*prevalence) / (den.sum(axis=0) + 20)
    local = (num + 5*background) / (den + 5)
    return local, background


def apply_profile(profile, clock, live):
    day = np.asarray(clock.dayofweek)
    q = np.asarray(clock.hour*4 + clock.minute//15)
    local, bg = profile[0][:, day, q], profile[1][day, q]
    def odds(x):
        return logit(np.clip(x, 1e-5, 1-1e-5))
    delta = odds(local) - odds(bg)
    scores = {"schedule": local.astype(np.float32)}
    for name, alpha in COMBINATIONS.items():
        scores[name] = expit(odds(live) + alpha*delta).astype(np.float32)
    return scores


def features(p, arm):
    return p["features"]["reference"] if arm == "speed" else p["pressure"]


def fit(packets, arm):
    xx, yy = [], []
    for p in packets:
        x = features(p, arm)
        for i, c in enumerate(p["cases"]):
            xx.append(x[i, c["mask"]])
            yy.append(c["y"][c["mask"]])
    model = HistGradientBoostingClassifier(max_iter=75, max_leaf_nodes=15, min_samples_leaf=70,
             l2_regularization=4., learning_rate=.07, early_stopping=False, random_state=20261201)
    return model.fit(np.concatenate(xx), np.concatenate(yy))


def predict(model, packet, arm):
    x = features(packet, arm)
    return model.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1].reshape(x.shape[:2]).astype(np.float32)
