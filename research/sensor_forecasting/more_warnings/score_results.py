"""Score archived forecasts after the forecast digest has been committed."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sources import AREAS, CENTRES, CONFIRM, COHORTS, FRESH, HERE, dates, panel, sha
from predictors import COMBINATIONS
from operating import BUDGETS, issued, metrics, outcomes, ranked
from targets import build_cases
from evaluate import field_replay

ARM_ORDER = ["reference", "larger", "speed", "pressure", "schedule", *COMBINATIONS]


def rule(lock, arm, b):
    if arm in lock["february_controls"]:
        return lock["february_controls"][arm]["threshold"], False
    point = lock["rules"][arm][str(b)]
    return point["threshold"], point["reset"]


def independent(scores, threshold, reset):
    ticks = []
    armed, last, low = True, -4, 0
    for t, score in enumerate(np.asarray(scores, dtype=float)):
        low = low + 1 if score < .8*threshold else 0
        if low >= 2:
            armed = True
        if score >= threshold and t-last >= 4 and (armed or not reset):
            ticks.append(t)
            last, armed = t, False
    return np.asarray(ticks, dtype=int)


def collect(cache, confirmation=False):
    output = CONFIRM if confirmation else HERE
    areas, cohorts = (CENTRES, FRESH) if confirmation else (AREAS, COHORTS)
    lock = json.loads((HERE / "development_lock.json").read_text())
    receipt = json.loads((output / "forecast_lock.json").read_text())
    assert receipt["development_sha256"] == sha((HERE / "development_lock.json").read_bytes())
    tables, issues, events, equal, checks = [], [], [], [], {}
    for key in cohorts:
        frec = receipt["cohorts"][key]
        path = output / "forecasts" / f"{key}.npz"
        assert sha(path.read_bytes()) == frec["file_sha256"]
        assert sha((cache / f"road_panel_{key}.npz").read_bytes()) == frec["panel_sha256"]
        sites, clock, speed, _, valid = panel(cache, key)
        cases = build_cases(sites, clock, speed, valid)
        with np.load(path) as source:
            assert np.array_equal(source["sections"], [c["section"] for c in cases])
            scores = {a:source[a] for a in ARM_ORDER}
        look = outcomes(cases)
        k = None
        for arm in ARM_ORDER:
            for b in ((.25,) if arm in ("reference","larger") else BUDGETS):
                t, reset = rule(lock, arm, b)
                slots = [issued(s, t, reset) for s in scores[arm]]
                m, aa, ee = metrics(cases, look, slots, detail=(b==.25))
                tables.append(dict(cohort=key, arm=arm, development_allowance=b, **m))
                if b == .25:
                    for s, ts in zip(scores[arm], slots, strict=True):
                        np.testing.assert_array_equal(independent(s, t, reset), ts)
                    assert sum(x[-1] for x in ee) == m["hits"]
                    issues.extend((key, arm, *x) for x in aa)
                    events.extend((key, arm, *x) for x in ee)
                    if arm == "reference":
                        k = m["hits"]+m["false_alerts"]
                    if arm in ("reference", "larger"):
                        old, _ = field_replay(cases, scores[arm], t)
                        assert (m["hits"], m["false_alerts"], m["unverified"]) == (old["known_hits"], old["known_false"], old["unverified"])
            assert k is not None
            m, _, _ = metrics(cases, look, ranked(cases, scores[arm], k))
            assert m["hits"]+m["false_alerts"] == k and m["unverified"] == 0
            equal.append(dict(cohort=key, arm=arm, fixed_warning_count=k, **m))
        checks[key] = {"sections":len(cases), "events": sum(len(c["events"]) for c in cases),
                       "quarters_per_section":len(cases[0]["mask"]), "arms_checked":len(ARM_ORDER)}
    tables = pd.DataFrame(tables)
    tables.to_csv(output / "monthly_metrics.csv", index=False)
    equal = pd.DataFrame(equal)
    equal.to_csv(output / "equal_warning_count.csv", index=False)
    opts = {"method":"gzip", "mtime":0}
    issued_df = pd.DataFrame(issues, columns=["cohort","arm","section","issue_slot","outcome","onset_slot"])
    issued_df["onset_slot"] = issued_df.onset_slot.astype("Int64")
    issued_df.to_csv(output / "issued.csv.gz", index=False, compression=opts)
    ev = pd.DataFrame(events, columns=["cohort","arm","section","onset_order","onset_slot","hit"])
    ev.to_csv(output / "events.csv.gz", index=False, compression=opts)
    parts = []
    for area in [*areas, "pooled"]:
        region_rows = tables if area=="pooled" else tables[tables.cohort.str.startswith(area)]
        for (arm,budget), g in region_rows.groupby(["arm","development_allowance"]):
            m = g[["events","hits","misses","false_alerts","unverified","total_issued","observable_section_days","calendar_section_days"]].sum()
            e,h,f,u = (int(m[x]) for x in ("events","hits","false_alerts","unverified"))
            lead = issued_df[(issued_df.arm==arm) & (issued_df.outcome=="hit") & issued_df.cohort.isin(g.cohort)] if budget==.25 else None
            med = float(((lead.onset_slot-lead.issue_slot)*15).median()) if lead is not None and len(lead) else None
            parts.append(dict(area=area, arm=arm, development_allowance=budget, **m.to_dict(), recall=h/e if e else None,
                              precision=h/(h+f) if h+f else None, false_per_observable_day=f/m.observable_section_days if m.observable_section_days else None,
                              upper_false_per_calendar_day=(f+u)/m.calendar_section_days, median_lead_minutes=med))
    regional = pd.DataFrame(parts)
    regional.to_csv(output / "regional_metrics.csv", index=False)
    ci = bootstrap(ev, lock, output, areas, cohorts, confirmation)
    ci.to_csv(output / "paired_intervals.csv", index=False)
    primary = regional.query("development_allowance == .25").set_index(["arm","area"])
    decisions = {}
    if confirmation:
        arm = lock["live_history_comparison"]
        limits = ci[(ci.arm==arm) & (ci.control=="reference")].set_index("area")
        complete = (tables.loc[(tables.arm==arm) & (tables.development_allowance==.25),"observable_section_days"]>0).all()
        enough = complete and all(primary.loc[(arm,r),"events"]>0 for r in areas)
        decisions[arm] = all(limits.loc[r,"gain_pp"]>=5 and limits.loc[r,"lower_pp"]>0
                             and primary.loc[(arm,r),"false_per_observable_day"]<=.25 for r in areas) if enough else None
        for control in ("schedule","pressure"):
            sub = ci[(ci.arm==arm) & (ci.control==control)].set_index("area")
            decisions["gain_over_"+control] = bool(sub.loc["pooled","lower_pp"]>0
                                                and all(sub.loc[r,"gain_pp"]>0 for r in areas)) if enough else None
    else:
        for arm in [lock["blind_choice"],lock["historical_choice"]]:
            limits = ci.query("arm == @arm and control == 'reference'").set_index("area")
            decisions[arm] = bool(limits.loc["bristol","gain_pp"]>=5 and limits.loc["bristol","lower_pp"]>0
                             and limits.loc["slough","gain_pp"]>0 and all(primary.loc[(arm,r),"false_per_observable_day"]<=.25 for r in areas))
    (output/"decision.json").write_text(json.dumps(dict(strong_gain=decisions,
         primary_geography=list(areas) if confirmation else "bristol", independent_policy_replays=checks), indent=2)+"\n")
    print(primary[["events","hits","false_alerts","unverified","recall","false_per_observable_day","median_lead_minutes"]].to_string())
    print(ci.to_string(index=False))
    print("Passed strong gain criteria", decisions)


def bootstrap(ev, lock, output, areas, cohorts, confirmation, requested=None):
    comparisons = [("pressure","reference"),("pressure","speed"),(lock["historical_choice"],"reference"),
                   (lock["live_history_comparison"],"schedule"),(lock["historical_choice"],"pressure")]
    if lock["historical_choice"]!="schedule":
        comparisons.append((lock["historical_choice"],"schedule"))
    if confirmation:
        comparisons.extend([(lock["live_history_comparison"], a) for a in ("reference","pressure","schedule")])
    if requested is not None:
        comparisons = requested
    comparisons = list(dict.fromkeys(comparisons))
    strata = {}
    for key in cohorts:
        rows = ev[ev.cohort==key].pivot(index=["section","onset_order","onset_slot"], columns="arm", values="hit").reset_index()
        with np.load(output/"forecasts"/f"{key}.npz") as file:
            sections = file["sections"].tolist()
        days = len(dates(key))//96 - 7
        tally = np.zeros((len(sections), days, 1+len(comparisons)), dtype=int)
        for r in rows.to_dict("records"):
            i, d = sections.index(r["section"]), r["onset_slot"]//96
            tally[i,d,0] += 1
            for j,(a,c) in enumerate(comparisons,1):
                tally[i,d,j] += r[a]-r[c]
        strata[key] = (sections, tally)
    rng = np.random.default_rng(20261201)
    reps, direct = {}, {}
    for area in areas:
        keys = [k for k in cohorts if k.startswith(area)]
        assert strata[keys[0]][0] == strata[keys[1]][0]
        n = len(strata[keys[0]][0])
        a = np.zeros((1000, 1+len(comparisons)), dtype=int)
        for j in range(1000):
            sec = rng.integers(n,size=n)
            for k in keys:
                tally = strata[k][1]
                days = tally.shape[1]
                start = rng.integers(days,size=(days+1)//2)
                sample = np.column_stack([start,(start+1)%days]).ravel()[:days]
                a[j] += tally[sec[:,None], sample].sum(axis=(0,1))
        reps[area] = a
        direct[area] = sum(strata[k][1].sum(axis=(0,1)) for k in keys)
    reps["pooled"], direct["pooled"] = sum(reps.values()), sum(direct.values())
    output = []
    for area in reps:
        res = reps[area]
        valid = res[:,0]>0
        for j,(arm,control) in enumerate(comparisons,1):
            vals = 100*res[valid,j]/res[valid,0]
            lo,hi = np.percentile(vals,[2.5,97.5]) if len(vals) else (np.nan,np.nan)
            difference = 100*direct[area][j]/direct[area][0] if direct[area][0] else None
            output.append(dict(area=area,arm=arm,control=control,gain_pp=difference,
                               lower_pp=lo,upper_pp=hi,finite_replicates=len(vals)))
    return pd.DataFrame(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--confirmation", action="store_true")
    args = cli.parse_args()
    collect(args.cache, args.confirmation)
