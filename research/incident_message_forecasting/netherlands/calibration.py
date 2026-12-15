"""Exploratory, equal-workload diagnostics for the Dutch calibration period only."""
from math import isfinite

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def paired_issues(candidates):
    """Reserve both locations for an hour so any routing choice obeys cooldown."""
    pairs = candidates[candidates['rank'].isin([0, 1])].copy()
    pairs['received'] = pd.to_datetime(pairs.issue, utc=True, format='ISO8601')
    pairs = pairs.sort_values(['received', 'group', 'rank'])
    reserved = {}
    for _, pair in pairs.groupby('group', sort=False):
        if len(pair) < 2:
            continue
        if (list(pair['rank']) != [0, 1] or pair.received.nunique() != 1
                or pair.section.nunique() != 2):
            raise ValueError('Ambiguous direct/upstream pairing')
        now = pair.received.iloc[0]
        if any(section in reserved and now < reserved[section] for section in pair.section):
            continue
        for section in pair.section:
            reserved[section] = now + pd.Timedelta(hours=1)
        yield pair.index[0], pair.index[1]


def burden(rows):
    counts = rows.outcome.value_counts()
    hits, false, unknown, pending = [int(counts.get(key, 0))
                                     for key in ('hit', 'false', 'unverified', 'pending')]
    closed = len(rows) - pending
    correct = rows[rows.outcome == 'hit']
    if correct.duplicated(['section', 'onset']).any():
        raise ValueError('Duplicate credit for one section onset')
    lead = None
    if hits:
        times = pd.to_datetime(correct.onset, utc=True, format='ISO8601')
        issues = pd.to_datetime(correct.issue, utc=True, format='ISO8601')
        minutes = (times - issues).dt.total_seconds() / 60
        if not minutes.between(15, 45).all():
            raise ValueError('Invalid receipt-to-onset delay')
        lead = float(minutes.median())
    return dict(issued=len(rows), closed=closed, hit=hits, false=false, unverified=unknown,
                pending=pending, median_lead_minutes=lead, false_per_hit=false / hits if hits else None,
                unverified_fraction=unknown / closed if closed else None,
                within_limits=hits > 0 and false <= 4 * hits and 10 * unknown <= closed)


def cutoff_check(rows, direct, upstream):
    """Sweep observed scores on calibration only, including ties and incomplete outcomes."""
    best = None
    best_key = None
    for cutoff in sorted(rows.score.unique(), reverse=True):
        selected = rows[rows.score >= cutoff]
        metrics = burden(selected)
        if not metrics['within_limits']:
            continue
        key = (metrics['hit'], -metrics['false'], -metrics['unverified'], float(cutoff))
        if best_key is None or key > best_key:
            best_key = key
            best = dict(cutoff=float(cutoff), model=metrics, named=burden(direct.loc[selected.index]),
                        upstream=burden(upstream.loc[selected.index]))
    return best


def evaluate(frame, models):
    """Use predictions and receipt-time inputs alone to choose matched actions."""
    inputs = frame[['group', 'issue', 'section', 'rank', *models]]
    pairs = list(paired_issues(inputs))
    direct = [a for a, _ in pairs]
    upstream = [b for _, b in pairs]
    chosen = {'named': direct, 'upstream': upstream}
    for model in models:
        scores = inputs[model]
        if not scores.map(isfinite).all():
            raise ValueError('Nonfinite model score')
        chosen[model] = [b if scores[b] > scores[a] else a for a, b in pairs]

    # Every policy now has the same issues in the same order. Attach labels last.
    outputs = {}
    for policy, indices in chosen.items():
        rows = frame.loc[indices, ['day', 'group', 'issue', 'section', 'rank', 'outcome', 'onset']].copy()
        rows['policy'] = policy
        rows['score'] = frame.loc[indices, policy] if policy in models else ''
        outputs[policy] = rows.reset_index(drop=True)
    report = {'scope': 'exploratory calibration only', 'matched': {}, 'ranking': {},
              'calibration_cutoffs': {}}
    verified = frame[frame.outcome.isin(['hit', 'false'])]
    y = verified.outcome.eq('hit')
    for name, rows in outputs.items():
        report['matched'][name] = burden(rows)
        if name in models:
            both = y.nunique() == 2
            report['ranking'][name] = dict(
                candidates=len(verified), positives=int(y.sum()),
                roc_auc=float(roc_auc_score(y, verified[name])) if both else None,
                average_precision=float(average_precision_score(y, verified[name])) if both else None)
            report['calibration_cutoffs'][name] = cutoff_check(rows, outputs['named'], outputs['upstream'])
    return report, pd.concat(outputs.values(), ignore_index=True)
