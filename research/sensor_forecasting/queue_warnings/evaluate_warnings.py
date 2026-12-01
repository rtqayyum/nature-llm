"""Adjudicate frozen warning actions and calculate matched, block-resampled differences."""
import argparse
import json

import numpy as np
import pandas as pd

from study_data import DEVELOPMENT, EVALUATION, EXTERNAL, HERE, PANELS, S3, arrays, period, sha
from issue_forecasts import QUOTAS
from operating import metrics, outcomes
from targets import build_cases

BASIC, STRONG, PROPOSED = "season14_daily", "season56_weekly", "guard_analogue"
CONTROLS = (STRONG, "guard_logistic", "guard_boosted")
COMPARISONS = [(STRONG, BASIC), ("season56_daily", BASIC), ("season14_weekly", BASIC),
               (STRONG, "season56_daily"), (STRONG, "season14_weekly"),
               (PROPOSED, BASIC), (PROPOSED, STRONG), (PROPOSED, "guard_logistic"),
               (PROPOSED, "guard_boosted"), (PROPOSED, "fixed_analogue"),
               ("fixed_analogue", STRONG), ("guard_qwen", PROPOSED),
               ("s2_analogue", BASIC), ("s2_qwen", "s2_analogue")]
GZ = {"method": "gzip", "mtime": 0}


def aggregate(frame, keys):
    values = ["events", "hits", "false_alerts", "unverified", "total_issued", "lead15", "lead30", "lead45"]
    g = frame.groupby(keys, as_index=False)[values].sum()
    g["recall"] = g.hits / g.events.replace(0, np.nan)
    g["verified_precision"] = g.hits / (g.hits + g.false_alerts).replace(0, np.nan)
    g["misses"] = g.events - g.hits
    # Derived exactly from the lead histogram, including half-step medians.
    g["median_lead"] = [np.median(np.repeat([15, 30, 45], h)) if sum(h) else np.nan
                        for h in g[["lead15", "lead30", "lead45"]].to_numpy(dtype=int)]
    return g


def paired(events, group, areas):
    year = 2026 if group == "development" else 2025
    index = ["area", "month", "section", "onset_order", "onset_slot"]
    matrix = events.pivot(index=index, columns="arm", values="hit")
    assert matrix.notna().all().all()
    wide = matrix.reset_index()
    wide["block"] = wide.onset_slot // (96 * 7)
    wide["events"] = 1
    sums = wide.groupby(["area", "month", "block"])[["events", *matrix.columns]].sum()
    rng = np.random.default_rng(12012026)
    replicated = np.zeros((5000, len(sums.columns)), dtype=np.int64)
    for area in areas:
        complete, partial = [], []
        for month in EVALUATION:
            n_days = len(period(month, year)) // 96 - 7
            for start in range(0, n_days, 7):
                key = (area, month, start // 7)
                line = sums.loc[key].to_numpy() if key in sums.index else np.zeros(len(sums.columns), dtype=int)
                (complete if start + 7 <= n_days else partial).append(line)
        for pool in (complete, partial):
            if pool:
                weights = rng.multinomial(len(pool), np.full(len(pool), 1 / len(pool)), size=5000)
                replicated += weights @ np.asarray(pool)
    result = []
    for candidate, control in COMPARISONS:
        hit, baseline = wide[candidate], wide[control]
        delta = 100 * (hit - baseline).mean()
        a, b = [sums.columns.get_loc(i) for i in (candidate, control)]
        ci = np.percentile(100 * (replicated[:, a] - replicated[:, b]) / replicated[:, 0], [2.5, 97.5])
        region = wide.assign(net=(hit - baseline)).groupby("area").net.sum().reindex(areas, fill_value=0)
        result.append(dict(candidate=candidate, control=control, gained=int(((hit == 1) & (baseline == 0)).sum()),
                           lost=int(((hit == 0) & (baseline == 1)).sum()), delta_pp=delta, lo_pp=ci[0], hi_pp=ci[1],
                           positive_regions=int((region > 0).sum())))
    return pd.DataFrame(result)


def score(group):
    areas = DEVELOPMENT if group == "development" else EXTERNAL
    dest = HERE / ("results_" + group)
    dest.mkdir(exist_ok=True)
    lock = json.loads((HERE / ("lock_" + group + ".json")).read_text())
    for file, digest in lock["files"].items():
        assert sha((HERE / file).read_bytes()) == digest, file
    input_dir = S3 / "observations" if group == "development" else PANELS
    issued, events, monthly = [], [], []
    for area in areas:
        for m, digest in lock["training"][area].items():
            assert sha((input_dir / (area + "_" + m + ".npz")).read_bytes()) == digest
        for m in EVALUATION:
            key = area + "_" + m
            path = HERE / ("forecasts_" + group) / (key + ".npz")
            assert sha(path.read_bytes()) == lock["cohorts"][key]["actions"]
            assert sha((input_dir / (key + ".npz")).read_bytes()) == lock["cohorts"][key]["inputs"]
            sites, clock, speed, _, valid = arrays(area, m)
            cases = build_cases(sites, clock, speed, valid)
            look = outcomes(cases)
            with np.load(path) as z:
                np.testing.assert_array_equal(z["sections"], [c["section"] for c in cases])
                for name in [a for a in z.files if "__" in a]:
                    arm, quota = name.split("__")
                    a = z[name]
                    section, time, booked = a.T
                    assert len(time) == int(len(cases) * QUOTAS[quota] * (len(clock) // 96 - 7))
                    assert (np.diff(time) >= 4).all() and (np.abs(time - booked) <= 3).all()
                    slots = [time[section == i] for i in range(len(cases))]
                    stats, _, ev = metrics(cases, look, slots, detail=True)
                    counts = {l: 0 for l in (15, 30, 45)}
                    for i, t, reservation in a:
                        v = int(look[i][t])
                        lead = (v - t) * 15 if v >= 0 else None
                        if v >= 0:
                            counts[lead] += 1
                        if quota == "q250":
                            issued.append((area, m, arm, cases[i]["section"], int(t), int(reservation),
                                           str(clock[7 * 96 + t]), "hit" if v >= 0 else "false" if v == -1 else "unverified",
                                           v if v >= 0 else None, lead))
                    assert sum(counts.values()) == stats["hits"]
                    monthly.append(dict(area=area, month=m, arm=arm, quota=quota, **stats,
                                        **{"lead" + str(k): val for k, val in counts.items()}))
                    if quota == "q250":
                        events.extend((area, m, arm, *row) for row in ev)
    monthly = pd.DataFrame(monthly)
    events = pd.DataFrame(events, columns=["area", "month", "arm", "section", "onset_order", "onset_slot", "hit"])
    issues = pd.DataFrame(issued, columns=["area", "month", "arm", "section", "issue_slot", "reserved_slot", "local_time",
                                          "outcome", "onset_slot", "lead_minutes"])
    totals = aggregate(monthly, ["quota", "arm"])
    regions = aggregate(monthly, ["area", "quota", "arm"])
    contrasts = paired(events, group, list(areas))
    monthly.to_csv(dest / "monthly.csv", index=False)
    totals.to_csv(dest / "totals.csv", index=False)
    regions.to_csv(dest / "regional.csv", index=False)
    contrasts.to_csv(dest / "paired.csv", index=False)
    events.to_csv(dest / "events.csv.gz", index=False, compression=GZ)
    issues.to_csv(dest / "issued.csv.gz", index=False, compression=GZ)
    primary = totals.query("quota == 'q250'").set_index("arm")
    assert primary.total_issued.nunique() == primary.events.nunique() == 1
    def qualifies(candidate, control):
        c = contrasts[(contrasts.candidate == candidate) & (contrasts.control == control)].iloc[0]
        return bool(c.delta_pp >= 5 and c.lo_pp > 0 and c.positive_regions >= 3
                    and primary.loc[candidate, "false_alerts"] <= primary.loc[control, "false_alerts"])
    result = {"group": group, "warning_budget_each": int(primary.total_issued.iloc[0]),
              "observable_onsets": int(primary.events.iloc[0]),
              "commissioning_and_weekly_plan_gate": qualifies(STRONG, BASIC),
              "guard_superiority_gate": all(qualifies(PROPOSED, k) for k in CONTROLS)}
    (dest / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["development", "external"])
    score(parser.parse_args().group)
