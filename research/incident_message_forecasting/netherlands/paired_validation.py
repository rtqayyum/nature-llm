"""Describe paired warnings and plan precision on the exposed Dutch roads only."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def paired_difference(blocks):
    """Paired upstream minus named difference, deleting a whole date at a time."""
    values = np.asarray(blocks, dtype=float)
    n, direct, upstream = values.sum(axis=0)
    result = dict(count=int(n), named=int(direct), upstream=int(upstream))
    if n == 0:
        return result
    delta = (upstream - direct) / n
    result['difference_pp'] = 100 * delta
    dates = len(values)
    if dates >= 2 and (values[:, 0] < n).all():
        remaining, left, right = (values.sum(axis=0) - values).T
        leave_one_out = (right - left) / remaining
        se = (dates - 1) / math.sqrt(dates) * leave_one_out.std(ddof=1)
        margin = t.ppf(0.975, dates - 1) * se
        result['date_jackknife_95_pp'] = [100 * (delta - margin), 100 * (delta + margin)]
    return result


def examine(root):
    daily = pd.read_csv(root / 'days.csv')
    if daily.day.duplicated().any() or not daily.day.between('2026-12-02', '2026-12-16').all():
        raise ValueError('Expected unique dates within the development period')
    closed_counts, event_counts, common_events = [], [], []
    road_weeks = set()
    discordant = 0
    for day in daily.day:
        folder = root / day
        summary = json.loads((folder / 'summary.json').read_text())
        week = pd.Timestamp(day).isocalendar()[:2]
        road_weeks.update((road, week) for road in summary['roads'])
        alerts = pd.read_csv(folder / 'matched_workload.csv')
        labels = alerts.pivot(index=['group', 'issue'], columns='policy', values='outcome')
        labels = labels.reindex(columns=['official', 'upstream'])
        if labels.isna().any().any() or not labels.official.eq('pending').equals(labels.upstream.eq('pending')):
            raise ValueError('Mismatched issues or horizons on ' + day)
        closed = labels[labels.official != 'pending']
        closed_counts.append([len(closed), closed.official.eq('hit').sum(), closed.upstream.eq('hit').sum()])

        hits = alerts.loc[alerts.outcome.eq('hit')].copy()
        hits['lead'] = (pd.to_datetime(hits.onset, utc=True, format='ISO8601') -
                        pd.to_datetime(hits.issue, utc=True, format='ISO8601')).dt.total_seconds() / 60
        leads = hits.pivot(index=['section', 'onset'], columns='policy', values='lead')
        leads = leads.reindex(columns=['official', 'upstream'])
        common_events.extend(leads.dropna().reset_index().to_dict('records'))

        events = pd.read_csv(folder / 'onsets.csv')
        # For a hit with only 15 min lead, the +47 min horizon ends 32 min after onset.
        last = pd.Timestamp(summary['last_outcome_minute']) - pd.Timedelta(minutes=32)
        inside = events.full_lookback.eq(True) & (pd.to_datetime(events.onset, utc=True) <= last)
        complete = events[inside].set_index(['section', 'onset'])
        covered = leads.reindex(complete.index).notna()
        event_counts.append([len(covered), covered.official.sum(), covered.upstream.sum()])
        discordant += int((covered.official != covered.upstream).sum())

    balanced = paired_difference(event_counts)
    n = balanced['count']
    plan = {'sampled_road_weeks': len(road_weeks), 'discordant_onsets': discordant}
    if n and discordant:
        variance = discordant / n - (balanced['difference_pp'] / 100) ** 2
        # Illustrative half-width only. External model discordance and clustering are unknown.
        if variance > 0:
            target = math.ceil(1.96 ** 2 * variance / 0.05 ** 2)
            plan['independent_onsets_for_5pp'] = target
            plan['road_weeks_by_variance_multiplier'] = {
                str(factor): math.ceil(target * factor * len(road_weeks) / n)
                for factor in (1, 1.5, 2)
            }
    result = dict(dates=list(daily.day), hit_yield_per_closed_warning=paired_difference(closed_counts),
                  common_onsets_lead_minutes=common_events, complete_boundary_sensitivity=balanced,
                  illustrative_precision=plan)
    (root / 'paired_validation.json').write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cohort', type=Path)
    examine(parser.parse_args().cohort)
