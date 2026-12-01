"""Measure pair-level timing at frozen report clocks and preselected weekly controls."""
import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from archive import HERE, sha
from acquire import fetch_report

FIRST = pd.Timestamp("2026-04-26")
END = pd.Timestamp("2026-06-06")
QUARTER = pd.Timedelta(minutes=15)
GZ = {"method": "gzip", "mtime": 0}


def collect(cache, study=HERE):
    detectors = pd.read_csv(study / "detectors.csv")
    folder = "s5_webtris"
    (cache / folder).mkdir(parents=True, exist_ok=True)
    def fetch(row):
        return fetch_report(row, cache, FIRST.strftime("%d%m%Y"), (END - pd.Timedelta(days=1)).strftime("%d%m%Y"), folder)
    with ThreadPoolExecutor(6) as pool:
        receipts = pd.DataFrame(pool.map(fetch, detectors.itertuples()))
    receipts.to_csv(study / "detector_receipts.csv", index=False)
    if "error" in receipts and receipts.error.notna().any():
        raise RuntimeError(receipts.dropna(subset=["error"])[["id","error"]].to_dict("records"))
    index = pd.date_range(FIRST + QUARTER, END, freq=QUARTER)
    speed = np.full((len(detectors),len(index)),np.nan)
    for i,r in enumerate(receipts.itertuples()):
        b=gzip.decompress((cache/folder/f"{r.id}.json.gz").read_bytes())
        assert sha(b)==r.sha256
        if not r.returned_rows:
            continue
        df=pd.DataFrame(json.loads(b)["Rows"])
        local_end=pd.to_datetime(df["Report Date"]).dt.normalize()+pd.to_timedelta(df["Time Period Ending"])
        # Some reports end in an earlier minute of their native interval. Never
        # move that interval's aggregate ahead of the quarter-hour close.
        interval=pd.to_numeric(df["Time Interval"],errors="raise")
        assert interval.between(0,95).all() and (interval==np.floor(interval)).all()
        tick=local_end.dt.normalize()+pd.to_timedelta((interval+1)*15,unit="min")
        assert ((tick-local_end)>pd.Timedelta(0)).all() and ((tick-local_end)<=QUARTER).all()
        assert tick.isin(index).all()
        mph=pd.to_numeric(df["Avg mph"],errors="coerce")
        flow=pd.to_numeric(df["Total Volume"],errors="coerce")
        s=pd.DataFrame({"tick":tick,"speed":mph*1.609344,"flow":flow}).drop_duplicates()
        s=s[~s.tick.duplicated(keep=False)]
        s=s[s.speed.gt(0)&s.speed.le(160)&s.flow.gt(0)]
        speed[i,index.get_indexer(s.tick)]=s.speed
    np.savez_compressed(study/"detector_panel.npz",ids=detectors.id.to_numpy(),end_boundary_ns=index.asi8,speed_kmh=speed)


def assess(pair, clock, decision):
    tick=clock.get_indexer([decision])[0]
    if tick < 1 or tick+5>=len(clock):
        raise ValueError("anchor outside downloaded window")
    local=clock-pd.Timedelta(seconds=1)
    start=decision.normalize()
    night=(local>=start-pd.Timedelta(days=7))&(local<start)&(local.hour<6)
    refs=[]
    for values in pair:
        available=night & np.isfinite(values)
        refs.append(np.quantile(values[available],.85) if available.sum()>=48 and local[available].normalize().nunique()>=4 else np.nan)
    win=pair[:,tick-1:tick+6]
    rec={"reference_a":refs[0],"reference_b":refs[1],"issue_a_kmh":win[0,1],"issue_b_kmh":win[1,1]}
    for j,label in enumerate(("a","b")):
        for k in range(7):
            rec[f"speed_{label}_{k-1:+d}"]=win[j,k]
    if not np.isfinite(refs).all() or not np.isfinite(win).all():
        return {**rec,"state":"unverified","onset_lead_minutes":None}
    # Conversion from integer mph can round 39 mph and 60% of 65 mph apart.
    # The registered threshold explicitly includes equality.
    slow=win<=.6*np.asarray(refs)[:,None]+1e-9
    if slow[:,1].all():
        return {**rec,"state":"already_slow","onset_lead_minutes":None}
    starts=[]
    for v in slow:
        starts.append([h for h in range(1,5) if not v[h-1:h+1].any() and v[h+1:h+3].all()])
    onsets=[min(a,b) for a in starts[0] for b in starts[1] if abs(a-b)<=1 and min(a,b)<=3]
    return {**rec,"state":"new_onset" if onsets else "neither","onset_lead_minutes":15*min(onsets) if onsets else None}


def score(study=HERE):
    sample=pd.read_csv(study/"sample.csv")
    lock=json.loads((study/"sample_lock.json").read_text())
    assert sha((study/"sample.csv").read_bytes())==lock["sample_sha256"]
    with np.load(study/"detector_panel.npz") as z:
        ids,clock,v=z["ids"],pd.DatetimeIndex(z["end_boundary_ns"].astype("datetime64[ns]")),z["speed_kmh"]
    rows=[]
    for r in sample.dropna(subset=["site_a","site_b"]).itertuples():
        pair=v[[np.flatnonzero(ids==i)[0] for i in (r.site_a,r.site_b)]]
        for shift in (0,-60,60):
            eligible=(pd.Timestamp(r.local_report_clock)+pd.Timedelta(minutes=shift)).ceil("15min")
            for weeks in (0,1,2,3):
                t=eligible-pd.Timedelta(weeks=weeks)
                rows.append({"archive_id":r.archive_id,"road":r.road,"reported_local":r.local_report_clock,
                             "direction":r.direction,"site_a":int(r.site_a),"site_b":int(r.site_b),
                             "decision_local":t,"week_lag":weeks,"clock_shift_minutes":shift,**assess(pair,clock,t)})
    frame=pd.DataFrame(rows)
    frame.to_csv(study/"matched_windows.csv.gz",index=False,compression=GZ,float_format="%.17g")
    summary=[]
    for shift,g in frame.groupby("clock_shift_minutes"):
        n_verified=g.assign(ok=g.state.ne("unverified")).groupby("archive_id").ok.sum()
        for support,subset in [("all_mapped",g),("all_four_verified",g[g.archive_id.isin(n_verified[n_verified==4].index)])]:
            for arm,group in [("report",subset[subset.week_lag==0]),("matched_clock",subset[subset.week_lag>0])]:
                counts=group.state.value_counts()
                summary.append({"shift_minutes":shift,"support":support,"arm":arm,"windows":len(group),
                                **{name:int(counts.get(name,0)) for name in ["new_onset","already_slow","neither","unverified"]}})
    pd.DataFrame(summary).to_csv(study/"timing_summary.csv",index=False)
    print(pd.DataFrame(summary).query("shift_minutes == 0").to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--collect",type=Path)
    args=parser.parse_args()
    if args.collect:
        collect(args.collect)
    score()
