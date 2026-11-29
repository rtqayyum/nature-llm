"""Inspect the frozen May boosted head using exposed development data."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parents[1] / "may_validation"
sys.path.insert(0, str(BASE))
from collect_text import inputs
from freeze_controls import Design, get_split, CATEGORIES, SEED
from freeze_qwen import station_roles, indicators
from read_extractions import read


def run(cache, notices, output):
    cases = inputs(notices, cache/"may_notices.json")
    mapping, _ = read(cases, cache/"stations", BASE/"parser_shards")
    training, test, docs, _ = get_split(cache)
    rows, features = [], []
    for fit, train in training.items():
        design = Design(train, test, docs)
        tags = station_roles(train, mapping)
        test_tags = station_roles(test, mapping)
        vocab = sorted(set().union(*tags))
        role_train, role_test = indicators(tags, vocab), indicators(test_tags, vocab)
        named_train, named_test = np.array(list(map(bool,tags))), np.array(list(map(bool,test_tags)))
        for mode in ("rail","bike"):
            base = design.matrix(train, mode, fit, "text_rules")
            x = np.column_stack((base,named_train,role_train))
            v = np.column_stack((design.matrix(test, mode, fit, "text_rules"),named_test,role_test))
            y = train[mode].to_numpy()
            offset = np.zeros(len(test))
            start = 3 if fit=="operator" else 2
            if fit=="operator":
                y = y - train["weekly_"+mode].to_numpy()
                offset = test["weekly_"+mode].to_numpy()
            model=HistGradientBoostingRegressor(loss="absolute_error",max_iter=100,learning_rate=.05,
                max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=1,early_stopping=False,
                categorical_features=list(range(start,start+len(CATEGORIES))),random_state=SEED).fit(x,y)
            frozen = pd.read_csv(BASE/f"qwen_forecasts/{fit}_{mode}.csv.gz")
            np.testing.assert_allclose(np.maximum(0,offset+model.predict(v)),frozen.roles,atol=5.1e-11,rtol=0)
            # sklearn moves categorical columns to the front internally.
            order=np.r_[np.flatnonzero(model.is_categorical_),np.flatnonzero(~model.is_categorical_)]
            splits=Counter()
            for trees in model._predictors:
                for tree in trees:
                    for node in tree.nodes:
                        if not node["is_leaf"]:
                            splits[int(order[int(node["feature_idx"])])]+=1
            # Thresholds are in the same reordered feature layout.
            inverse=np.argsort(order)
            labels=["qwen_named",*vocab]
            for j,name in enumerate(labels,base.shape[1]):
                features.append(dict(fit=fit,mode=mode,feature=name,train_nonzero=int(np.count_nonzero(x[:,j])),
                    validation_nonzero=int(np.count_nonzero(v[:,j])),splits=splits[j],
                    bins=int(model._bin_mapper.n_bins_non_missing_[inverse[j]])))
            rows.append(dict(fit=fit,mode=mode,training_rows=len(train),training_named=int(named_train.sum()),
                validation_named=int(named_test.sum()),qwen_splits=sum(splits[j] for j in range(base.shape[1],x.shape[1])),
                total_splits=sum(splits.values()),frozen_predictions_matched=True))
            print(rows[-1],flush=True)
    output.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(output/"models.csv",index=False)
    pd.DataFrame(features).to_csv(output/"features.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path);p.add_argument("notices",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    with threadpool_limits(limits=1):run(a.cache,a.notices,a.output)
