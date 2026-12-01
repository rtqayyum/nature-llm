"""Weekly warning reservations and causal, bounded moves around each reservation."""
import math

import numpy as np


def reservations(prior, quota, block_days):
    sections, times = prior.shape
    days = times // 96
    assert days * 96 == times and block_days in (1, 7)
    envelope = prior.max(axis=0)
    allowed = (np.arange(times) % 96 >= 4) & (np.arange(times) % 96 <= 92)
    chosen = []
    for first in range(0, days, block_days):
        last = min(first + block_days, days)
        budget = int(last * sections * quota) - int(first * sections * quota)
        remaining = np.full(last - first, math.ceil(2 * sections * quota), dtype=int)
        slots = np.flatnonzero(allowed[first * 96:last * 96]) + first * 96
        order = slots[np.argsort(-envelope[slots], kind="stable")]
        block = []
        for t in order:
            if len(block) == budget:
                break
            day = t // 96 - first
            if remaining[day] and all(abs(t - s) >= 4 for s in block):
                block.append(int(t))
                remaining[day] -= 1
        assert len(block) == budget
        chosen.extend(sorted(block))
    chosen = np.asarray(chosen, dtype=np.int32)
    assert len(chosen) == int(days * sections * quota) and (np.diff(chosen) >= 4).all()
    return chosen


def odds(probability):
    p = np.clip(probability, .0001, .9999)
    return p / (1 - p)


def decisions(prior, score, planned, guard):
    rows = []
    highest = odds(prior.max(axis=0))
    for j, booked in enumerate(planned):
        start = max(booked - 3, booked // 96 * 96 + 4, rows[-1][1] + 4 if rows else 0)
        end = min(booked + 3, booked // 96 * 96 + 92,
                  planned[j + 1] - 4 if j + 1 < len(planned) else booked + 3)
        assert start <= booked <= end
        if not guard:
            start = end = booked
        for issue in range(start, end + 1):
            # Only this quarter's causal risk and the pre-booked calendar are visible.
            section = np.lexsort((np.arange(len(prior)), -prior[:, issue], -score[:, issue]))[0]
            now = odds(score[section, issue])
            if issue < booked:
                if now < 2 * highest[booked] or now < 1.25 * odds(prior[section, issue]):
                    continue
            elif issue < end and now < .5 * highest[issue + 1:end + 1].max():
                continue
            rows.append((section, issue, booked))
            break
    out = np.asarray(rows, dtype=np.int32).reshape(-1, 3)
    assert len(out) == len(planned) and (np.diff(out[:, 1]) >= 4).all()
    return out
