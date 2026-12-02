"""Calibrate on two A2 dates, validate on a third, and apply the frozen geographical transfer check."""
import argparse
import csv
import hashlib
import itertools
import json
import multiprocessing as mp
import os
import tempfile
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from dynamic import analyze, prospective
from traffic import observed, rows, simulate

CACHE={}
GRID=list(itertools.product((.05,.15,.30),(1.0,1.5),(20,45,75)))


def windows(session, data, road):
    from zoneinfo import ZoneInfo
    sites={i for i,v in json.loads((session/"stations.json").read_text()).items() if v["road"]==road}
    by_day=defaultdict(list)
    for t,x in sorted(data.items()):
        if sites.intersection(x):
            day=datetime.fromtimestamp(t*60,ZoneInfo("Europe/Amsterdam")).date().isoformat()
            spans=by_day[day]
            if not spans or t-spans[-1][-1]>3:spans.append([])
            spans[-1].append(t)
    return {d:max(spans,key=lambda s:len(s)) for d,spans in by_day.items()}


def work(args):
    session,road,day,setting,seed,stage,tmp=args
    series,msg,spans=CACHE[session]
    observed_times=spans[road][day]
    times=range(observed_times[0],observed_times[-1]+1)
    # Fill only the time axis; missing minutes retain empty observation dictionaries.
    data={t:series.get(t,{}) for t in times}
    cache=tmp.parent/"run_metrics";cache.mkdir(exist_ok=True)
    identity=[session.name,day,road,list(setting),seed,stage]
    key=hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
    receipt=cache/(key+".json")
    if receipt.exists():return json.loads(receipt.read_text())
    with tempfile.TemporaryDirectory(dir=tmp) as td:
        try:
            result=simulate(Path(td),session,road,data,msg,times,seed,*setting)
        except Exception:
            logs=tmp.parent/"failed_runs"/key;logs.mkdir(parents=True,exist_ok=True)
            for f in Path(td).glob("*.log"):shutil.copyfile(f,logs/f.name)
            raise
    result.update(day=day,stage=stage,session=session.name,observed_minutes_in_span=len(observed_times))
    pending=receipt.with_suffix(".tmp");pending.write_text(json.dumps(result));pending.replace(receipt)
    return result


def launch(tasks,workers,out):
    if not tasks:return []
    answers=[]
    with mp.get_context("fork").Pool(min(workers,len(tasks))) as pool:
        for item in pool.imap_unordered(work,tasks):
            answers.append(item)
    answers.sort(key=lambda r:(r["day"],r["road"],r["exit_share"],r["tau"],r["obstruction_speed"],r["seed"]))
    rows(out/(tasks[0][5]+".csv"),answers)
    return answers


def roll(data):
    def total(k):return sum(x[k] for x in data)
    def div(a,b):return a/b if b else None
    return dict(paired_coverage=div(total("paired_minutes"),total("field_target_minutes")),mae_kmh=div(total("abs_error_sum"),total("paired_minutes")),
        obs_mean_spell=div(total("obs_spell_sum"),total("obs_spell_n")),sim_mean_spell=div(total("sim_spell_sum"),total("sim_spell_n")),
        obs_mean_lag=div(total("obs_lag_sum"),total("obs_lag_n")),sim_mean_lag=div(total("sim_lag_sum"),total("sim_lag_n")))


def main(root,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    inventory=defaultdict(dict)
    for session in sorted(root.glob("session-*")):
        if not (session/"finished.json").exists():continue
        series,msg=observed(session)
        spans={r:windows(session,series,r) for r in ["A2","A12"]}
        CACHE[session]=(series,msg,spans)
        for r in spans:
            for d,t in spans[r].items():
                current=inventory[d].get(r)
                if len(t)>=90 and (not current or len(t)>current[1]):inventory[d][r]=(session,len(t))
    dates=sorted(d for d in inventory if "A2" in inventory[d])
    status={"usable_dates":dates,"decision":"collect at least three distinct A2 dates with a 90-observed-minute span"}
    dst=out/"decision.json"
    dst.write_text(json.dumps(status,indent=2))
    if len(dates)<3:return status
    scratch=out/"temporary";scratch.mkdir(exist_ok=True)
    def tasks(days,r,settings,seeds,stage):
        return [(inventory[d][r][0],r,d,p,s,stage,scratch) for d in days if r in inventory[d] for p in settings for s in seeds]
    train=launch(tasks(dates[:2],"A2",GRID,[17,53],"development"),workers,out)
    options=[]
    for params in GRID:
        group=[x for x in train if (x["exit_share"],x["tau"],x["obstruction_speed"])==params]
        m=roll(group)
        if m["mae_kmh"] is not None and (m["paired_coverage"] or 0)>=.70:
            # Penalize mismatched spell duration, when supported in training.
            if m["sim_mean_spell"] is None or m["obs_mean_spell"] is None:continue
            loss=m["mae_kmh"]+abs(m["sim_mean_spell"]-m["obs_mean_spell"])
            options.append((loss,params))
    status["development_runs"]=len(train)
    if not options:
        status["decision"]="development lacks coverage or completed slowdown spells";dst.write_text(json.dumps(status,indent=2));return status
    chosen=min(options)[1]
    freeze={"development_dates":dates[:2],"turn_share":chosen[0],"tau":chosen[1],"incident_speed_kmh":chosen[2],
            "warning_rules":["issue_only","update_or_withdraw","wait_for_revision","adaptive_three_arm"]}
    (out/"frozen_settings.json").write_text(json.dumps(freeze,indent=2))
    status["frozen_sha256"]=hashlib.sha256((out/"frozen_settings.json").read_bytes()).hexdigest()
    validation=launch(tasks([dates[2]],"A2",[chosen],[83,109,149],"validation"),workers,out)
    metrics=roll(validation);status["validation"]=metrics
    # Counts from one observed day must not be multiplied by the number of simulation seeds.
    passed=True
    for rec in validation:
        m=roll([rec])
        if rec["obs_spell_n"]<5 or rec["obs_lag_n"]<5 or rec["sim_lag_n"]<5 or rec["sim_spell_n"]<5:passed=False
        for key in ("spell","lag"):
            a=m["obs_mean_"+key];b=m["sim_mean_"+key]
            if not a or b is None or not 2/3<=b/a<=1.5:passed=False
        if (m["paired_coverage"] or 0)<.70:passed=False
        if rec["vehicles"]==0 or rec["waiting_to_enter"]/max(1,rec["vehicles"])>.10:passed=False
    status["validation_passed"]=passed
    transfer_dates=[d for d in dates[3:] if "A12" in inventory[d]]
    if passed and transfer_dates:
        tr=launch(tasks(transfer_dates,"A12",[chosen],[83,109,149],"geographic_transfer"),workers,out)
        status["A12_transfer"]=roll(tr)
        for d in transfer_dates:
            session=inventory[d]["A12"][0];feed,eligible,up,speeds=prospective(session)
            edges=json.loads((session/"roads.json").read_text())
            local={k for k,v in edges.items() if v["road"]=="A12"}
            from zoneinfo import ZoneInfo
            def same_day(t):
                return datetime.fromtimestamp(t,ZoneInfo("Europe/Amsterdam")).date().isoformat()==d
            filtered=[(t,p,ids,[r for r in rs if r.get("edge") in local]) for t,p,ids,rs in feed if same_day(t)]
            analyze((filtered,eligible,{k:v for k,v in up.items() if k in local},{k:{m:s for m,s in v.items() if same_day(m*60)} for k,v in speeds.items() if k in local}),out/("warnings-A12-"+d))
        status["decision"]="A12 transfer diagnostics completed; fresh-road forecasting test remains separate"
    elif passed:status["decision"]="validation passed; awaiting a later A12 date"
    else:status["decision"]="A2 validation failed or propagation evidence insufficient; A12 transfer stays unopened"
    dst.write_text(json.dumps(status,indent=2));return status


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("out",type=Path);p.add_argument("--workers",type=int,default=4)
    a=p.parse_args();print(json.dumps(main(a.root,a.out,max(1,a.workers)),indent=2))
