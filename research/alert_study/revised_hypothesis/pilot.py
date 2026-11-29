"""Test updated text versus stale text with shared current native fields on exposed May."""
import argparse
import gzip
import io
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"may_validation"))
from freeze_controls import get_split, Design, boost, KEY, sha, SEED
from audit_cohort import cause_screen


def run(cache, snapshots, output):
    train,test,docs,split=get_split(cache)
    train=train["operator"].copy()
    records=pd.read_json(snapshots,lines=True).set_index("event_id",verify_integrity=True)
    for frame in (train,test):
        snap=records.loc[frame.event_id]
        if list(snap.forecast_origin)!=list(frame.hour):
            raise ValueError("Snapshot and target origin differ")
        frame["routes"]=snap.latest_routes.to_numpy()
        frame["status"]=snap.latest_status.to_numpy()
        frame["cue"]=snap.latest_text.map(cause_screen).to_numpy()
    latest=records.latest_text
    design=Design(train,test,latest)
    train_ids=np.sort(train.event_id.unique())
    words=TfidfVectorizer(ngram_range=(1,2),min_df=2,token_pattern=r"(?u)\b\w+\b")
    encoded=words.fit_transform(latest.loc[train_ids])
    svd=TruncatedSVD(n_components=16,random_state=SEED).fit(encoded)
    def text(frame,field):
        return svd.transform(words.transform(records.loc[frame.event_id,field]))
    def native(frame,mode):
        ages=records.loc[frame.event_id,["elapsed_minutes","update_age_minutes","revisions_available"]].to_numpy()
        return np.column_stack((design.matrix(frame,mode,"operator","native"),ages))
    output.mkdir(exist_ok=True,parents=True)
    receipt=dict(source_snapshots_sha256=sha(snapshots),split=split["operator"],files={})
    for mode in ("rail","bike"):
        x,v=native(train,mode),native(test,mode)
        y=train[mode].to_numpy()-train["weekly_"+mode].to_numpy()
        baseline=test["weekly_"+mode].to_numpy()
        pred=test[KEY].copy()
        pred["weekly"]=baseline
        pred["native_age"]=np.maximum(0,baseline+boost(x,y,v,"operator"))
        # Both texts are passed to the same fitted head in one prediction call.
        both=np.vstack((np.column_stack((v,text(test,"latest_text"))),
                        np.column_stack((v,text(test,"first_text")))))
        result=boost(np.column_stack((x,text(train,"latest_text"))),y,both,"operator")
        pred["updated_text"]=np.maximum(0,baseline+result[:len(test)])
        pred["stale_text"]=np.maximum(0,baseline+result[len(test):])
        path=output/f"{mode}.csv.gz"
        with path.open("wb") as raw,gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as gz:
            with io.TextIOWrapper(gz,encoding="utf8",newline="") as f:pred.to_csv(f,index=False,float_format="%.10f",lineterminator="\n")
        receipt["files"][path.name]=sha(path)
    (output/"forecast_receipt.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    # Forecasts are now frozen. Open exposed May outcomes for development scoring.
    target=pd.read_csv(HERE.parent/"may_validation/panel/primary.csv.gz").dropna(subset=["rail","bike","weekly_rail","weekly_bike"])
    scores=[]
    for mode in ("rail","bike"):
        pred=pd.read_csv(output/f"{mode}.csv.gz")
        merged=target.merge(pred,on=KEY,validate="one_to_one")
        if len(merged)!=len(test):raise ValueError("Paired population mismatch")
        for arm in ("weekly","native_age","updated_text","stale_text"):
            scores.append(dict(mode=mode,arm=arm,mae=float(np.abs(merged[mode]-merged[arm]).mean()),
                rows=len(merged),changed_vs_stale=int((pred[arm]!=pred.stale_text).sum())))
    pd.DataFrame(scores).to_csv(output/"scores.csv",index=False)
    print(pd.DataFrame(scores).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path);p.add_argument("snapshots",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    with threadpool_limits(limits=1):run(a.cache,a.snapshots,a.output)
