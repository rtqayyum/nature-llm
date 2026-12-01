"""Exploratory causal weekly spending after the S4 external gate closed."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from study_data import DEVELOPMENT, EVALUATION, EXTERNAL, HERE, arrays
from issue_forecasts import digest, risks, train
from evaluate_warnings import GZ, aggregate
from methods import make_packet
from operating import metrics, outcomes
from targets import build_cases

ARMS = {"calendar": "season56", "analogue": "analogue56", "qwen": "qwen56",
        "logistic": "logistic56", "boosted": "boosted56"}


def weekly_actions(prior, scores):
    n, t = prior.shape
    day_count = t // 96
    cap = int(np.ceil(.5 * n))
    envelope = prior.max(axis=0).astype(float)
    actions = {arm: [] for arm in scores}
    for first in range(0, day_count, 7):
        last = min(first + 7, day_count)
        budget = last * n // 4 - first * n // 4
        slots = np.asarray([d * 96 + q for d in range(first, last) for q in range(4, 93)])
        horizon = len(slots)
        landing = np.searchsorted(slots, slots + 4)
        value = np.full((horizon + 1, budget + 1, cap + 1), -np.inf)
        value[:, 0] = 0
        threshold = np.full_like(value, np.inf)
        for j in range(horizon - 1, -1, -1):
            k = landing[j]
            next_day = j + 1 == horizon or slots[j] // 96 != slots[j + 1] // 96
            jump_day = k == horizon or slots[j] // 96 != slots[k] // 96
            wait = value[j + 1]
            after = value[k]
            if next_day:
                wait = np.broadcast_to(wait[:, -1:], wait.shape)
            if jump_day:
                after = np.broadcast_to(after[:, -1:], after.shape)
            value[j] = wait
            future = after[:-1, :-1]
            feasible = np.isfinite(future)
            cutoff = threshold[j, 1:, 1:]
            cutoff[feasible] = wait[1:, 1:][feasible] - future[feasible]
            value[j, 1:, 1:] = np.maximum(wait[1:, 1:], envelope[slots[j]] + future)
        for arm, score in scores.items():
            count, capacity, j = budget, cap, 0
            seasonal_return = 0.
            while j < horizon and count:
                u = slots[j]
                i = np.lexsort((np.arange(n), -prior[:, u], -score[:, u]))[0]
                cut = threshold[j, count, capacity]
                # A tiny tolerance makes mathematically equal calendar reservations reproducible.
                if score[i, u] >= cut - 1.e-12:
                    actions[arm].append((i, u))
                    count -= 1
                    capacity -= 1
                    seasonal_return += prior[i, u]
                    new = landing[j]
                else:
                    new = j + 1
                if new < horizon and slots[new] // 96 != u // 96:
                    capacity = cap
                j = new
            assert count == 0
            if arm == "calendar":
                np.testing.assert_allclose(seasonal_return, value[0, budget, cap], atol=2e-6)
    result = {k: np.asarray(v, dtype=np.int32) for k, v in actions.items()}
    for a in result.values():
        assert (np.diff(a[:, 1]) >= 4).all()
        assert (np.bincount(a[:, 1] // 96, minlength=day_count) <= cap).all()
    return result


def run(group, areas):
    dest = HERE / ("results_" + group)
    lock = json.loads((HERE / ("lock_" + group + ".json")).read_text())
    external_bound = pd.read_csv(dest / "expanded_ceiling_posthoc.csv").set_index(["area", "month"])
    monthly, issued, event_records = [], [], []
    for area_index, area in enumerate(areas):
        trained = train(area)
        for m in EVALUATION:
            raw = arrays(area, m)
            packet = make_packet(raw, truth=False)
            scores = risks(packet, trained)
            key = area + "_" + m
            assert {a: digest(v) for a,v in scores.items()} == lock["cohorts"][key]["scores"]
            arms = {a: scores[v] for a, v in ARMS.items()}
            prior = scores["season56"]
            actions = weekly_actions(prior, arms)
            if area_index == 0 and m == "mar":
                # Keep the known calendar unchanged. Replace every future live score.
                split = 8 * 96 + 27
                modified = {a: v.copy() for a, v in arms.items()}
                for name in modified:
                    if name != "calendar":
                        modified[name][:, split + 1:] = .99
                changed = weekly_actions(prior, modified)
                for a, before in actions.items():
                    np.testing.assert_array_equal(before[before[:,1] <= split], changed[a][changed[a][:,1] <= split])
            sites, clock, speed, _, valid = raw
            cases = build_cases(sites, clock, speed, valid)
            look = outcomes(cases)
            for arm, a in actions.items():
                ix, ts = a.T
                stats, alarms, events = metrics(cases, look, [ts[ix == i] for i in range(len(cases))], detail=True)
                assert stats["hits"] <= external_bound.loc[(area,m),"perfect_section_and_full_weekly_clock"]
                leads = [(v-t)*15 for _,t,out,v in alarms if out=="hit"]
                numeric = {"lead"+str(l): leads.count(l) for l in (15,30,45)}
                monthly.append(dict(area=area, month=m, arm=arm, **stats, **numeric))
                issued.extend((area,m,arm,*row) for row in alarms)
                event_records.extend((area,m,arm,*row) for row in events)
    df=pd.DataFrame(monthly)
    df.to_csv(dest/"full_clock_monthly.csv",index=False)
    aggregate(df, ["arm"]).to_csv(dest/"full_clock_totals.csv",index=False)
    pd.DataFrame(issued,columns=["area","month","arm","section","issue_slot","outcome","onset_slot"]).to_csv(
        dest/"full_clock_issued.csv.gz",index=False,compression=GZ)
    pd.DataFrame(event_records,columns=["area","month","arm","section","onset_order","onset_slot","hit"]).to_csv(
        dest/"full_clock_events.csv.gz",index=False,compression=GZ)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run("development", DEVELOPMENT)
        run("external", EXTERNAL)
