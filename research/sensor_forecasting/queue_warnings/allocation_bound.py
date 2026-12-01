"""Post-outcome ceiling when the same weekly allowance can be spent anywhere in the day."""
import itertools

import numpy as np
import pandas as pd

from study_data import DEVELOPMENT, EVALUATION, EXTERNAL, HERE, arrays
from diagnostics import build_cases, outcomes

IMPOSSIBLE = -100_000


def day_values(reward, cap, gap=4):
    """Best reward at each exact count, including zero, using positions at least gap apart."""
    n = len(reward)
    v = np.full((n + gap + 1, cap + 1), IMPOSSIBLE, dtype=int)
    v[:, 0] = 0
    for q in range(n - 1, -1, -1):
        v[q, 1:] = np.maximum(v[q + 1, 1:], int(reward[q]) + v[q + gap, :-1])
    return v[0]


def weekly_bound(available, nsections):
    days = len(available) // 96
    assert len(available) == days * 96
    quota = .25
    cap = int(np.ceil(2 * nsections * quota))
    # The admissible clock intervals 01:00 to 23:00 leave eight quarters between days.
    choices = [day_values(row[4:93], cap) for row in available.reshape(days, 96)]
    hits = 0
    for first in range(0, days, 7):
        end = min(first + 7, days)
        budget = int(end * nsections * quota) - int(first * nsections * quota)
        best = np.full(budget + 1, IMPOSSIBLE, dtype=int)
        best[0] = 0
        for day in range(first, end):
            after = best.copy()
            for count in range(1, min(cap, budget) + 1):
                after[count:] = np.maximum(after[count:], best[:-count] + choices[day][count])
            best = after
        assert best[budget] >= 0
        hits += int(best[budget])
    return hits


def check():
    for bits in itertools.product((0, 1), repeat=7):
        got = day_values(bits, 3, gap=2)
        for count in range(4):
            expected = max(sum(bits[i] for i in path) for path in itertools.combinations(range(7), count)
                           if all(j - i >= 2 for i, j in zip(path, path[1:])))
            assert got[count] == expected
    assert weekly_bound(np.ones(7 * 96, dtype=bool), 6) == 10
    assert weekly_bound(np.zeros(9 * 96, dtype=bool), 6) == 0


def run(group, areas):
    where = HERE / ("results_" + group)
    table = pd.read_csv(where / "ceilings.csv")
    expanded = []
    for item in table.itertuples():
        sites, clock, speed, _, valid = arrays(item.area, item.month)
        cases = build_cases(sites, clock, speed, valid)
        reachable = (np.stack(outcomes(cases)) >= 0).any(axis=0)
        best = weekly_bound(reachable, len(cases))
        assert item.perfect_section_and_bounded_time <= best <= min(item.events, item.warnings)
        expanded.append(best)
    table["perfect_section_and_full_weekly_clock"] = expanded
    table.to_csv(where / "expanded_ceiling_posthoc.csv", index=False)


if __name__ == "__main__":
    check()
    run("development", DEVELOPMENT)
    run("external", EXTERNAL)
