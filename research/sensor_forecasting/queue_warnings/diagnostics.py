"""Independent visibility and hindsight checks for the warning decision."""
import argparse
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from study_data import DEVELOPMENT, EVALUATION, EXTERNAL, HERE, arrays, sha
from issue_forecasts import issue, risks, train
from warning_policy import reservations
from experiment_new import plan
from methods import make_packet
from operating import outcomes
from targets import build_cases


def ceiling(available, booked, radius):
    # With four quarters between actions the 15–45 minute windows are disjoint.
    previous = {-4: 0}
    for j, t in enumerate(booked):
        start = max(t - radius, t // 96 * 96 + 4)
        end = min(t + radius, t // 96 * 96 + 92,
                  booked[j + 1] - 4 if j + 1 < len(booked) else t + radius)
        best = {}
        for u in range(start, end + 1):
            values = [value for p, value in previous.items() if p + 4 <= u]
            if values:
                best[u] = max(values) + int(available[u])
        assert best
        previous = best
    return max(previous.values())


def ceilings(group):
    areas = DEVELOPMENT if group == "development" else EXTERNAL
    rows = []
    for area in areas:
        for month in EVALUATION:
            key = area + "_" + month
            sites, clock, speed, _, valid = arrays(area, month)
            cases = build_cases(sites, clock, speed, valid)
            look = np.stack(outcomes(cases))
            with np.load(HERE / ("forecasts_" + group) / (key + ".npz")) as z:
                section, booked, original = z["season56_weekly__q250"].T
                np.testing.assert_array_equal(booked, original)
                i, t, same = z["guard_analogue__q250"].T
                np.testing.assert_array_equal(booked, same)
                actual = int((look[section, booked] >= 0).sum())
                guard = int((look[i, t] >= 0).sum())
                observable_advance = (look >= 0).any(axis=0)
                fixed = ceiling(observable_advance, booked, 0)
                movable = ceiling(observable_advance, booked, 3)
                assert movable >= fixed >= actual and movable >= guard
                rows.append((area, month, sum(len(c["events"]) for c in cases), len(booked), actual, guard, fixed, movable))
    out = pd.DataFrame(rows, columns=["area", "month", "events", "warnings", "seasonal_hits", "guard_hits",
                                      "perfect_section_fixed_times", "perfect_section_and_bounded_time"])
    out.to_csv(HERE / ("results_" + group) / "ceilings.csv", index=False)


def visibility(group):
    areas = DEVELOPMENT if group == "development" else EXTERNAL
    rows = []
    for area in areas:
        trained = train(area)
        sites, clock, speed, flow, valid = arrays(area, "mar")
        ix = 12 * 96 + 37
        cutoff = ix + 7 * 96
        original = make_packet((sites, clock, speed, flow, valid))
        # A five-day prefix of scores is insufficient to test a midmonth decision.
        s = risks(original, trained)
        planned = reservations(s["season14"], .25, 1)
        np.testing.assert_array_equal(planned, plan(s["season14"]))
        stored = HERE / ("forecasts_" + group) / (area + "_mar.npz")
        original_actions = issue(s)
        with np.load(stored) as z:
            for key, action in original_actions.items():
                np.testing.assert_array_equal(action, z[key])
        # Erase all raw interval rows starting at this issue time, including the current row.
        masked_speed, masked_flow, allowed = speed.copy(), flow.copy(), valid.copy()
        masked_speed[:, cutoff:] = np.nan
        masked_flow[:, cutoff:] = np.nan
        allowed[:, cutoff:] = False
        altered = risks(make_packet((sites, clock, masked_speed, masked_flow, allowed)), trained)
        for name in s:
            np.testing.assert_array_equal(s[name][:, :ix + 1], altered[name][:, :ix + 1])
        actions = issue(altered)
        for key, a in original_actions.items():
            np.testing.assert_array_equal(a[a[:, 1] <= ix], actions[key][actions[key][:, 1] <= ix])
        rows.append((area, "future and current quarter masked", len(s), len(actions), ix))
        # Each target section is forecast using donor sites from a different band parity.
        for parity in (0, 1):
            erased = sites.band_km.to_numpy() // 5 % 2 == parity
            allowed = valid.copy()
            allowed[erased] = False
            v, f = speed.copy(), flow.copy()
            v[erased], f[erased] = np.nan, np.nan
            changed = risks(make_packet((sites, clock, v, f, allowed)), trained)
            target_sections = np.isin(original["sections"], sites.section[erased])
            for name in s:
                np.testing.assert_array_equal(s[name][target_sections], changed[name][target_sections])
            rows.append((area, "target parity " + str(parity) + " erased", len(s), 0, len(clock) - 7 * 96))
    pd.DataFrame(rows, columns=["area", "check", "score_fields", "action_series", "quarter_index_or_count"]).to_csv(
        HERE / ("audit_" + group + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=["development", "external"])
    p.add_argument("check", choices=["visibility", "ceilings"])
    args = p.parse_args()
    with threadpool_limits(limits=1):
        (visibility if args.check == "visibility" else ceilings)(args.group)
