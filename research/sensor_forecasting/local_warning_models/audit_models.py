"""Independently replay fixed decisions and trace example events to agency observations."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cohorts import HERE, TEST, arrays
from methods import bins, make_packet
from audit_new import read_raw, visibility
from census import site_eligibility
from episodes import WARMUP, neighbors, link_runs, site_runs
from targets import build_cases


def run(cache):
    records=pd.read_csv(HERE/"issued.csv.gz")
    records=records[records.policy=="fixed"].copy()
    lock=json.loads((HERE/"development_lock.json").read_text())
    chosen,base=lock["proposed"],lock["strongest_classical"]
    out=[];examples=[]
    for key in TEST:
        ar=arrays(cache,key)
        sites,clock,speed,_,valid=ar
        checks=visibility(ar)
        cases=build_cases(sites,clock,speed,valid)
        x=make_packet(ar)
        ref,keep,_=site_eligibility(sites,clock,speed,valid)
        with np.load(HERE/"forecasts"/f"{key}.npz") as z:
            t=z["issue_slots"]
            schedule=z["schedule"]
            for arm in lock["forecast_arms"]:
                scores=z[arm]
                reps=records[(records.cohort==key)&(records.arm==arm)].set_index("issue_slot")
                assert set(reps.index)==set(t)
                for when in t:
                    i=max(range(len(cases)),key=lambda s:(scores[s,when],schedule[s,when],-s))
                    c=cases[i]
                    event=next((u for u in c["events"] if when<u<=when+3),None)
                    state="unverified" if not c["mask"][when] else "false" if event is None else "hit"
                    rr=reps.loc[when]
                    assert rr.section==c["section"] and rr.outcome==state
                    if state=="hit":
                        assert int(rr.onset_slot)==event
        hits=records[(records.cohort==key)&(records.outcome=="hit")]
        wins=hits[hits.arm==chosen].sort_values("issue_slot").copy()
        other=set(zip(hits[hits.arm==base].section,hits[hits.arm==base].onset_slot))
        wins["also_baseline"]=[(r.section,r.onset_slot) in other for r in wins.itertuples()]
        out.append({"cohort":key,"sites":len(sites),"eligible_sites":int(keep.sum()),"sections":len(cases),
                    "issue_slots":len(t),"arms_replayed":len(lock["forecast_arms"]),"visibility_checks":checks,
                    "cases":sum(len(c["events"]) for c in cases)})
        if wins.empty:
            continue
        row=wins.sort_values(["also_baseline","issue_slot"]).iloc[0]
        i=next(i for i,c in enumerate(cases) if c["section"]==row.section)
        members=sites.index[keep & (sites.section==row.section)].to_numpy()
        pts=sites.iloc[members].reset_index(drop=True)
        runs=site_runs(speed[members],valid[members],ref[members],np.ones(len(pts),bool),.6)
        runs["component"]=link_runs(runs,neighbors(pts),valid[members])
        issue,onset=int(row.issue_slot),int(row.onset_slot)
        component=next(g for _,g in runs.groupby("component") if g.i.nunique()>=2 and g.start.min()==onset+WARMUP)
        manifest=pd.read_csv(HERE/"sources"/f"{key}.csv").set_index("id")
        state=[int(values[i,issue]) for values in bins(x,schedule)]
        for r in component.sort_values(["start","i"]).drop_duplicates("i").head(2).itertuples():
            sid=int(pts.iloc[r.i].id)
            raw=read_raw(cache,key,sid,manifest)
            night=raw.reindex(clock[:WARMUP][clock[:WARMUP].hour<6])
            ok=night.kmh.between(0,160,inclusive="right")&(night.volume>0)
            refraw=np.quantile(night.loc[ok,"kmh"],.85)
            np.testing.assert_allclose(refraw,ref[members[r.i]],rtol=0,atol=1e-10)
            kmh=raw.reindex(clock[r.start-2:r.start+2]).kmh.to_numpy()
            np.testing.assert_allclose(kmh,speed[members[r.i],r.start-2:r.start+2])
            assert (kmh[:2]>.6*refraw).all() and (kmh[2:]<=.6*refraw).all()
            examples.append({"cohort":key,"section":row.section,"issue_time":str(clock[issue+WARMUP]),"onset_time":str(clock[onset+WARMUP]),
                             "also_caught_by_schedule":bool(row.also_baseline),"qwen_state":"-".join(map(str,state)),
                             "id":sid,"site_name":pts.iloc[r.i].site,"detector_onset":str(clock[r.start]),"reference_kmh":refraw,
                             "kmh_minus30":kmh[0],"kmh_minus15":kmh[1],"kmh_at_start":kmh[2],"kmh_plus15":kmh[3],
                             "source_sha256":manifest.loc[sid,"sha256"]})
    pd.DataFrame(out).to_csv(HERE/"audit.csv",index=False)
    pd.DataFrame(examples).to_csv(HERE/"trace_examples.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    with threadpool_limits(limits=2): run(p.parse_args().cache)
