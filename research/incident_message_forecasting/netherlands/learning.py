"""Fit the Dutch development models only after both independent-support checks pass."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from calibration import evaluate

CATEGORICAL = ['kind', 'subtype', 'origin', 'tmc', 'road', 'side', 'week_day']
NUMERIC = ['rank', 'distance_m', 'bearing_difference_deg', 'length_m', 'clock_sin', 'clock_cos']
FEATURES = CATEGORICAL + NUMERIC
OUTPUTS = ('calibration_scores.csv', 'calibration_all.csv', 'calibration_report.json',
           'calibration_actions.csv')


def positive_support(root, frame):
    """Collapse the source audit's linked echoes, even through nonpositive reports."""
    positives = set(frame.loc[frame.outcome == 'hit', 'group'])
    parents = {}
    for day, rows in frame.groupby('day'):
        path = root / day / 'source_audit.csv'
        if not path.exists():
            return len(positives), None
        audit = pd.read_csv(path, keep_default_na=False, dtype=str)
        if audit.group.duplicated().any() or not set(rows.group).issubset(audit.group):
            return len(positives), None
        for row in audit.itertuples():
            if row.possible_repeat_of:
                parents[row.group] = row.possible_repeat_of
    anchors = set()
    for group in positives:
        visited = set()
        while group in parents:
            if group in visited:
                raise ValueError('Cycle in source audit')
            visited.add(group)
            group = parents[group]
        anchors.add(group)
    return len(positives), len(anchors)


def candidates(table):
    df = pd.read_csv(table, keep_default_na=False, dtype={'group': str})
    issue = pd.to_datetime(df.issue, utc=True, format='ISO8601')
    if not df.day.eq(issue.dt.strftime('%Y-%m-%d')).all():
        raise ValueError('Day does not match the first receipt in UTC')
    if not df.outcome.isin(['hit', 'false', 'unverified', 'pending']).all():
        raise ValueError('Unknown verification status')
    df['week_day'] = issue.dt.weekday.astype(str)
    hour = issue.dt.hour + issue.dt.minute / 60
    df['clock_sin'] = np.sin(2 * np.pi * hour / 24)
    df['clock_cos'] = np.cos(2 * np.pi * hour / 24)
    # Assign whole situations before looking at either road agreement or outcomes.
    first_day = df.groupby('group').day.transform('min')
    return df[df.day.eq(first_day) & df.road_code.eq('matches')].copy()


def run(root):
    table = root / 'pooled_candidates.csv'
    gate_file = root / 'learning_gate.json'
    # Never leave a previous fit attached to a new, blocked or interrupted replay.
    for name in (*OUTPUTS, gate_file.name):
        (root / name).unlink(missing_ok=True)
    if not table.exists():
        gate_file.write_text(json.dumps({'decision': 'insufficient', 'reason': 'no candidate rows'}, indent=2))
        return
    frame = candidates(table)
    fit_period = frame[frame.day.between('2026-12-02', '2026-12-09')]
    train = fit_period[fit_period.outcome.isin(['hit', 'false'])]
    calibration = frame[frame.day.between('2026-12-10', '2026-12-16')].copy()
    support = {}
    for key, rows in [('train', fit_period), ('calibration', calibration)]:
        support[key], support[key + '_audited'] = positive_support(root, rows)
    gate = {'development_positive_situations': support, 'required_training': 30,
            'required_calibration': 10}
    if (support['train_audited'] or 0) < 30 or (support['calibration_audited'] or 0) < 10:
        gate['decision'] = 'insufficient development support'
        gate_file.write_text(json.dumps(gate, indent=2))
        return
    if train.outcome.nunique() < 2:
        raise ValueError('Both positive and negative fitting labels are required')
    classifiers = {
        'logistic': LogisticRegression(max_iter=500, class_weight='balanced', random_state=19),
        'boosting': HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=8,
                                                   min_samples_leaf=15, random_state=19),
        'neural': MLPClassifier(hidden_layer_sizes=(24, 12), alpha=.01,
                                max_iter=400, random_state=19),
    }
    for name, classifier in classifiers.items():
        prep = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False),
                                   CATEGORICAL), ('num', StandardScaler(), NUMERIC)])
        model = make_pipeline(prep, classifier)
        model.fit(train[FEATURES], train.outcome == 'hit')
        calibration[name] = model.predict_proba(calibration[FEATURES])[:, 1]

    # Keep the existing labeled score file. Use the entire cohort for policy replay.
    labeled = calibration.outcome.isin(['hit', 'false'])
    fields = ['group', 'issue', 'section', 'rank', 'outcome', *classifiers]
    report, actions = evaluate(calibration, list(classifiers))
    calibration.loc[labeled, fields].to_csv(root / 'calibration_scores.csv', index=False)
    calibration[['day', 'road', 'onset', *fields]].to_csv(root / 'calibration_all.csv', index=False)
    actions.to_csv(root / 'calibration_actions.csv', index=False)
    (root / 'calibration_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    gate['decision'] = 'development models fitted; freeze a policy and a fresh-road test before inference claims'
    gate_file.write_text(json.dumps(gate, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cohort', type=Path)
    run(parser.parse_args().cohort)
