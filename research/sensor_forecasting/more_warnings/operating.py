"""Full-clock warning issuance and post-issuance outcome matching."""
import numpy as np

BUDGETS = (.10, .25, .50)


def trim(cases, start):
    result = []
    for c in cases:
        mask = c["mask"][start:]
        events = c["events"] - start
        events = np.array([u for u in events if u > 0 and mask[max(0, u-3):u].any()], dtype=int)
        result.append({**c, "events": events, "mask": mask})
    return result


def outcomes(cases):
    answer = []
    for c in cases:
        lookup = np.full(len(c["mask"]), -1, dtype=int)
        for u in reversed(c["events"]):
            lookup[max(0, u-3):u] = u
        lookup[~c["mask"]] = -2
        answer.append(lookup)
    return answer


def issued(scores, threshold, reset):
    p = np.asarray(scores, dtype=np.float64)
    candidates = np.flatnonzero(p >= threshold)
    if not len(candidates):
        return candidates
    if reset:
        low = p < .8*threshold
        epoch = np.cumsum(low & np.r_[False, low[:-1]])
    result = []
    next_quarter, last_epoch = 0, -1
    for t in candidates:
        if t >= next_quarter and (not reset or epoch[t] > last_epoch):
            result.append(t)
            next_quarter = t+4
            if reset:
                last_epoch = epoch[t]
    return np.asarray(result, dtype=int)


def metrics(cases, lookups, slots, detail=False):
    hits = false = unknown = 0
    leads, alarms, matches = [], [], []
    observable = sum(int(c["mask"].sum()) for c in cases)/96
    calendar = sum(len(c["mask"]) for c in cases)/96
    for c, lookup, ts in zip(cases, lookups, slots, strict=True):
        vals = lookup[ts]
        ok = vals >= 0
        hits += int(ok.sum())
        false += int((vals == -1).sum())
        unknown += int((vals == -2).sum())
        if ok.any():
            assert len(np.unique(vals[ok])) == int(ok.sum())
            leads.extend(((vals[ok]-ts[ok])*15).tolist())
        if detail:
            won = set(np.searchsorted(c["events"], vals[ok]).tolist())
            matches.extend((c["section"], j, int(u), int(j in won)) for j, u in enumerate(c["events"]))
            alarms.extend((c["section"], int(t), "hit" if v >= 0 else "false" if v == -1 else "unverified",
                           int(v) if v >= 0 else None) for t, v in zip(ts, vals))
    total = sum(len(c["events"]) for c in cases)
    m = dict(events=total, hits=hits, misses=total-hits, false_alerts=false, unverified=unknown,
             total_issued=hits+false+unknown, observable_section_days=observable, calendar_section_days=calendar,
             recall=hits/total if total else None, precision=hits/(hits+false) if hits+false else None,
             false_per_observable_day=false/observable if observable else None,
             upper_false_per_calendar_day=(false+unknown)/calendar, median_lead_minutes=float(np.median(leads)) if leads else None)
    return m, alarms, matches


def settings(cases, scores):
    flat = np.concatenate(scores).astype(float)
    qs = np.unique(np.r_[np.arange(.92, .981, .01), np.arange(.982, .991, .002),
                         np.arange(.990, .99991, .0002), .99995, 1.])
    levels = np.unique(np.r_[np.quantile(flat, qs), np.nextafter(flat.max(), np.inf)])
    looks = outcomes(cases)
    choices = {}
    for reset in (False, True):
        for t in levels:
            ts = [issued(s, float(t), reset) for s in scores]
            m, _, _ = metrics(cases, looks, ts)
            rank = m["hits"], -m["false_alerts"], -m["unverified"], -int(reset), float(t)
            for b in BUDGETS:
                if max(m["false_per_observable_day"], m["upper_false_per_calendar_day"]) <= b:
                    if b not in choices or rank > choices[b][0]:
                        choices[b] = (rank, {"threshold": float(t), "reset": reset, **m})
    return {b: choices[b][1] for b in BUDGETS}


def ranked(cases, scores, k):
    """Retrospective use of observable opportunity masks and fixed per-cohort capacity."""
    vals = np.asarray(scores, dtype=float)
    masked = np.where(np.stack([c["mask"] for c in cases]), vals, -np.inf)
    order = np.argsort(-masked.ravel(), kind="stable")
    blocked = np.zeros_like(masked, dtype=bool)
    selected = [[] for _ in cases]
    n_time = vals.shape[1]
    count = 0
    for flat in order:
        if count >= k:
            break
        i, t = divmod(int(flat), n_time)
        if not np.isfinite(masked[i, t]):
            break
        if not blocked[i, t]:
            selected[i].append(t)
            count += 1
            blocked[i, max(0, t-3):t+4] = True
    assert count == k
    return [np.array(sorted(ts), dtype=int) for ts in selected]
