"""Fixed forecasting models and the leave-one-region-out operating point selection."""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import EXTERNAL,HERE,REGIONS,load_region,sections_of,sha
from episodes import WARMUP
from inputs import build_inputs
from policy import calibrate,replay
from targets import build_cases

ARMS={"calendar":"reference","logistic":"reference","reference":"reference","extra":"extra",
      "placement":"placement","larger":"reference"}
CHOICES=["larger","placement","extra"]


def prepare(region,cache,truth):
    sites,clock,speed,valid=load_region(region,cache)
    features,allocation=build_inputs(sites,clock,speed,valid)
    c=clock[WARMUP:]
    key=c.dayofweek.to_numpy()*96+c.hour.to_numpy()*4+c.minute.to_numpy()//15
    packet={"features":features,"key":key,"sections":sections_of(sites).section.to_numpy(dtype=str),"allocation":allocation}
    if truth:
        packet["cases"]=build_cases(sites,clock,speed,valid)
    return packet


def train(arm,packets):
    X=[]; Y=[]
    design=ARMS[arm]
    for packet in packets:
        for idx,case in enumerate(packet["cases"]):
            mask=case["mask"]
            X.append(packet["key"][mask] if arm=="calendar" else packet["features"][design][idx,mask])
            Y.append(case["y"][mask])
    x,y=np.concatenate(X),np.concatenate(Y)
    if arm=="calendar":
        counts=np.bincount(x,minlength=672)
        successes=np.bincount(x,weights=y,minlength=672)
        return (successes+20*y.mean())/(counts+20)
    if arm=="logistic":
        model=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True,add_indicator=True),
                            StandardScaler(),LogisticRegression(C=.1,max_iter=400,random_state=4429))
    else:
        large=arm=="larger"
        model=HistGradientBoostingClassifier(max_iter=120 if large else 35,max_leaf_nodes=31 if large else 7,
            min_samples_leaf=40,l2_regularization=2.,learning_rate=.075 if large else .1,
            early_stopping=False,random_state=4429)
    model.fit(x,y)
    return model


def predict(model,arm,packet):
    data=packet["features"][ARMS[arm]]
    if arm=="calendar":
        p=np.broadcast_to(model[packet["key"]],data.shape[:2])
    else:
        p=model.predict_proba(data.reshape(-1,data.shape[-1]))[:,1].reshape(data.shape[:2])
    assert np.isfinite(p).all()
    return p.astype(np.float32)


def model_size(arm,model):
    if arm=="calendar":
        return len(model),"time_of_week_rates"
    if arm=="logistic":
        return int(model[-1].coef_.size+1),"coefficients_with_intercept"
    return sum(len(tree[0].nodes) for tree in model._predictors),"fitted_tree_nodes"


def development(cache):
    parts={r:prepare(r,cache,True) for r in REGIONS}
    pd.concat([p["allocation"] for p in parts.values()]).to_csv(HERE/"development_allocations.csv",index=False)
    support=[]
    for r,p in parts.items():
        for c in p["cases"]:
            support.append({"region":r,"section":c["section"],"label_sites":c["label_sites"],
                            "eligible_quarters":int(c["mask"].sum()),"observable_events":len(c["events"]),
                            "corroborated_starts_in_section":c["all_observed_starts"]})
    pd.DataFrame(support).to_csv(HERE/"development_case_support.csv",index=False)
    scores={a:{} for a in ARMS}
    for hold in REGIONS:
        trainset=[parts[r] for r in REGIONS if r!=hold]
        for arm in ARMS:
            m=train(arm,trainset)
            scores[arm][hold]=predict(m,arm,parts[hold])
        print("Held-out development forecasts completed:",hold,flush=True)
    cases=[c for p in parts.values() for c in p["cases"]]
    metrics=[]; per_region=[]; rules={}; sizes=[]
    folder=cache/"speed_warning_models"
    folder.mkdir(exist_ok=True)
    for arm in ARMS:
        pred=[series for r in REGIONS for series in scores[arm][r]]
        threshold,pooled=calibrate(cases,pred)
        metrics.append({"arm":arm,"threshold":threshold,**pooled})
        for r in REGIONS:
            m,_,_=replay(parts[r]["cases"],scores[arm][r],threshold)
            per_region.append({"arm":arm,"region":r,**m})
        start=time.monotonic()
        model=train(arm,list(parts.values()))
        n,unit=model_size(arm,model)
        model_file=folder/f"{arm}.joblib"
        joblib.dump(model,model_file,compress=3)
        rules[arm]={"threshold":threshold,"model_sha256":sha(model_file.read_bytes())}
        sizes.append({"arm":arm,"size":n,"size_unit":unit,"full_fit_local_cpu_wall_seconds":round(time.monotonic()-start,3)})
    t=pd.DataFrame(metrics).set_index("arm")
    choice=max(CHOICES,key=lambda a:(t.loc[a,"hits"],-t.loc[a,"false_alerts"],-CHOICES.index(a)))
    t.to_csv(HERE/"development_operating_points.csv")
    pd.DataFrame(per_region).to_csv(HERE/"development_by_region.csv",index=False)
    pd.DataFrame(sizes).to_csv(HERE/"model_sizes.csv",index=False)
    lock={"choice":choice,"rules":rules,"sklearn_version":sklearn.__version__,"numpy_version":np.__version__,
          "development_table_sha256":sha((HERE/"development_operating_points.csv").read_bytes()),
          "development_regions":REGIONS,"external_month":"2026-02","false_alert_allowance_per_section_day":.25}
    (HERE/"development_lock.json").write_text(json.dumps(lock,indent=2)+"\n")
    print(t[["events","hits","false_alerts","recall","false_alerts_per_day"]].round(4).to_string(),flush=True)
    print("Locked choice:",choice,flush=True)


def external_predictions(cache):
    lock=json.loads((HERE/"development_lock.json").read_text())
    assert sha((HERE/"development_operating_points.csv").read_bytes())==lock["development_table_sha256"]
    packet=prepare(EXTERNAL,cache,False)
    packet["allocation"].to_csv(HERE/"external_allocations.csv",index=False)
    folder=HERE/"forecasts";folder.mkdir(exist_ok=True)
    hashes={}
    for arm,rule in lock["rules"].items():
        path=cache/"speed_warning_models"/f"{arm}.joblib"
        assert sha(path.read_bytes())==rule["model_sha256"]
        pred=predict(joblib.load(path),arm,packet)
        target=folder/f"{arm}.npz"
        np.savez_compressed(target,scores=pred,sections=packet["sections"])
        hashes[arm]=sha(target.read_bytes())
    receipt={"development_lock_sha256":sha((HERE/"development_lock.json").read_bytes()),
             "external_sources_sha256":sha((HERE/"external_sources.csv").read_bytes()),
             "external_inventory_sha256":sha((HERE/"external_inventory.csv").read_bytes()),
             "external_allocations_sha256":sha((HERE/"external_allocations.csv").read_bytes()),
             "prediction_hashes":hashes,"shape":list(pred.shape),"clock":"2026-02-01 through 2026-02-28 in 15-minute increments",
             "source_buffer_quarters":1}
    (HERE/"forecast_lock.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Frozen external forecast shape for each arm",pred.shape,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["development","predict"])
    cli.add_argument("cache",type=Path)
    args=cli.parse_args()
    (development if args.stage=="development" else external_predictions)(args.cache)
