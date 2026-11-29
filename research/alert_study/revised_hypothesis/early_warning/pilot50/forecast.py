"""Freeze like-for-like rolling forecasts on the pilot's paired marker station-hours."""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

from select_sample import HERE, STUDY, sources
sys.path.insert(0,str(STUDY/"may_validation"))
sys.path.insert(0,str(STUDY/"may_parser"))
from read_extractions import StationDictionary, valid_roles
from score import rule_output, resolve
from infer import LABELS


def read_csv(path):
    opener = gzip.open if path.suffix==".gz" else open
    with opener(path,"rt") as stream:
        return list(csv.DictReader(stream))


def save(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)


def assemble(cache):
    sample={r["event_id"]:r for r in read_csv(HERE/"sample.csv")}
    readings={r["event_id"]:r for r in read_csv(HERE/"readings.csv")}
    geometry={r["event_id"]:r for r in read_csv(HERE/"geometry.csv") if r["anchor_suffix_pairs"]}
    paired={}
    for path in [*sorted((STUDY/"winter_spring").glob("2026-??.csv.gz")),STUDY/"may_validation/panel/primary.csv.gz"]:
        with gzip.open(path,"rt") as f:
            for row in csv.DictReader(f):
                event=row["event_id"]
                if event in sample and row["hour"]==sample[event]["target_hour"]:
                    key=event,row["complex_id"]
                    if key in paired: raise ValueError(f"Duplicate complex-hour {key}")
                    paired[key]=row
    raw=(cache/"stations").read_bytes()
    if hashlib.sha256(raw).hexdigest()!="40f829816b08434dfd23ddd6e2b75a98ad7bd9bc2c00861c9a257726435cb0cb":
        raise ValueError("Changed station dictionary")
    station_rows=json.loads(raw)
    station={r["gtfs_stop_id"]:r for r in station_rows}
    docks=defaultdict(set)
    for path in [STUDY/"winter_spring/docks.csv",STUDY/"may_validation/panel/docks.csv"]:
        for r in read_csv(path):
            docks[r["month"],r["complex_id"]].add(r["dock"])
    trains=defaultdict(list)
    for r in read_csv(HERE/"signatures.csv.gz"):
        if int(r["offset"])==0:
            event=r["event_id"]
            t=datetime.fromisoformat(r["download_utc"])
            start=datetime.fromisoformat(sample[event]["revision_utc"])
            if not start<=t<start+timedelta(minutes=1):
                raise ValueError("Out-of-window train input")
            trains[event].append(set(r["present_markers"].split()))
    hist=sources(cache)
    panel=[]; coverage=[]
    for event,s in sample.items():
        origin=datetime.fromisoformat(s["revision_utc"])+timedelta(minutes=1)
        available=[r for r in hist[event] if datetime.fromisoformat(r["date"]).replace(tzinfo=origin.tzinfo)<origin]
        unambiguous=available[-1]["alert_id"]==s["revised_alert_id"]
        ids=defaultdict(list)
        if event in geometry:
            for marker in readings[event]["interior_markers"].split():
                ids[station[marker]["complex_id"]].append(marker)
        n=0
        for cid,markers in ids.items():
            r=paired.get((event,cid))
            if not unambiguous or r is None or not all(r[k]!="" for k in ("rail","bike","weekly_rail","weekly_bike")):
                continue
            catchment=sorted(docks[s["month"],cid])
            if not catchment: raise ValueError("Paired bike outcome without a mapped dock")
            frac=float(np.mean([bool(stops.intersection(markers)) for stops in trains[event]])) if trains[event] else 0.
            n+=1
            panel.append(dict(month=s["month"],event_id=event,previous_alert_id=s["previous_alert_id"],
                              revised_alert_id=s["revised_alert_id"],forecast_utc=origin.isoformat(),hour=r["hour"],
                              complex_id=cid,marker_ids=" ".join(markers),station=station[markers[0]]["stop_name"],
                              dock_ids=" ".join(catchment),train_count=len(trains[event]),train_call_fraction=frac,
                              rail=r["rail"],bike=r["bike"],weekly_rail=r["weekly_rail"],weekly_bike=r["weekly_bike"]))
        coverage.append(dict(event_id=event,marker_complexes=len(ids),paired_marker_complexes=n,
                             latest_at_origin=int(unambiguous),eligible_trains_at_origin=len(trains[event])))
    return panel,coverage,StationDictionary(station_rows)


def role_maps(versions, outputs, dictionary):
    qwen, rules={},{}
    counts=Counter()
    for ident,record in versions.items():
        case=dict(routes=record["affected"],header=record["header"],description=record["description"])
        qwen[ident]=valid_roles(outputs[ident],case,dictionary,counts)
        local=defaultdict(set)
        for name,role in rule_output(case,dictionary):
            cid=resolve(name,set(case["routes"].split(" | ")),dictionary)
            if cid:local[int(cid)].add(role)
        rules[ident]=local
    return rules,qwen


def encoding(role_map,rows,key):
    vectors=[]
    for row in rows:
        rs=role_map[row[key]].get(int(row["complex_id"]),set())
        vectors.append([bool(rs),*[x in rs for x in LABELS]])
    return np.asarray(vectors,dtype=float)


def run(cache,out):
    panel,coverage,dictionary=assemble(cache)
    out.mkdir(parents=True,exist_ok=True)
    save(out/"marker_hours.csv",panel);save(out/"marker_coverage.csv",coverage)
    blocks=[json.loads(s) for s in (HERE/"notice_pairs.jsonl").read_text().splitlines()]
    versions={r["alert_id"]:r for b in blocks for r in b["versions"][-2:]}
    starts={b["event_id"]:datetime.fromisoformat(b["versions"][0]["date"]) for b in blocks}
    outputs={r["alert_id"]:r for r in json.loads((HERE/"qwen_versions.json").read_text())["outputs"]}
    rules,qwen=role_maps(versions,outputs,dictionary)
    def text(row,key):
        version=versions[row[key]]
        return version["header"]+"\n"+version["description"]
    def common(rows,mode):
        numeric=[]; native=[]
        for r in rows:
            v=versions[r["revised_alert_id"]];old=versions[r["previous_alert_id"]]
            t=datetime.fromisoformat(r["forecast_utc"]).replace(tzinfo=None)
            minutes=lambda v:(t-v).total_seconds()/60
            numeric.append([float(r["weekly_"+mode]),r["train_call_fraction"],bool(r["train_count"]),
                            minutes(starts[r["event_id"]]),minutes(datetime.fromisoformat(old["date"])),
                            minutes(datetime.fromisoformat(v["date"]))])
            native.append(["route="+x for x in v["affected"].split(" | ")]+
                          ["status="+x for x in v["status_label"].split(" | ")])
        return numeric,native
    predictions=[]; fits=[]
    for month in ["2026-03","2026-04","2026-05"]:
        training=[r for r in panel if r["month"]<month]
        test=[r for r in panel if r["month"]==month]
        if not training or not test: continue
        if set(r["event_id"] for r in training)&set(r["event_id"] for r in test):
            raise ValueError("Forecast fold crossed an incident")
        if max(datetime.fromisoformat(r["hour"])+timedelta(hours=1) for r in training)>min(datetime.fromisoformat(r["forecast_utc"]) for r in test):
            raise ValueError("Training target unfinished at evaluation")
        tfidf=TfidfVectorizer(ngram_range=(1,2),max_features=500,token_pattern=r"(?u)\b\w+\b")
        new_key,old_key="revised_alert_id","previous_alert_id"
        train_text=tfidf.fit_transform([text(r,new_key) for r in training]).toarray()
        current=tfidf.transform([text(r,new_key) for r in test]).toarray()
        stale=tfidf.transform([text(r,old_key) for r in test]).toarray()
        rb,rt=encoding(rules,training,new_key),encoding(rules,test,new_key)
        qb,qt=encoding(qwen,training,new_key),encoding(qwen,test,new_key)
        for mode in ("rail","bike"):
            scale=StandardScaler()
            num,native=common(training,mode);test_num,test_native=common(test,mode)
            categories=MultiLabelBinarizer()
            tr=np.column_stack((scale.fit_transform(num),categories.fit_transform(native)))
            vocabulary=set(categories.classes_)
            te=np.column_stack((scale.transform(test_num),categories.transform([set(v)&vocabulary for v in test_native])))
            baseline=np.array([float(r["weekly_"+mode]) for r in training])
            future=np.array([float(r["weekly_"+mode]) for r in test])
            y=np.array([float(r[mode]) for r in training])
            residual=(y-baseline)/(1+baseline)
            def model(features):
                return Ridge(alpha=10,solver="svd").fit(features,residual)
            def predict(fitted,features):
                return np.maximum(0,future+(1+future)*fitted.predict(features))
            full=model(np.c_[tr,train_text])
            arms={"weekly":future,"train_native":predict(model(tr),te),
                  "stale_text":predict(full,np.c_[te,stale]),"current_text":predict(full,np.c_[te,current]),
                  "current_rules":predict(model(np.c_[tr,train_text,rb]),np.c_[te,current,rt]),
                  "current_qwen":predict(model(np.c_[tr,train_text,rb,qb]),np.c_[te,current,rt,qt])}
            for i,r in enumerate(test):
                predictions.append(dict(month=month,event_id=r["event_id"],hour=r["hour"],complex_id=r["complex_id"],mode=mode,
                                        **{name:format(vals[i],".10f") for name,vals in arms.items()}))
            fits.append(dict(month=month,mode=mode,train_rows=len(training),train_incidents=len({r["event_id"] for r in training}),
                             test_rows=len(test),test_incidents=len({r["event_id"] for r in test}),
                             train_qwen_named=int(qb[:,0].sum()),test_qwen_named=int(qt[:,0].sum()),
                             train_rule_named=int(rb[:,0].sum()),test_rule_named=int(rt[:,0].sum()),text_features=train_text.shape[1]))
    save(out/"predictions.csv",predictions)
    save(out/"folds.csv",fits)
    receipt={p:hashlib.sha256((out/p).read_bytes()).hexdigest() for p in ("marker_hours.csv","marker_coverage.csv","folds.csv","predictions.csv")}
    (out/"forecast_receipt.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_cache",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();run(a.source_cache,a.output)
