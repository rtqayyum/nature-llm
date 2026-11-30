"""Score the locked Slough predictions, archive warning decisions, and quantify paired uncertainty."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import EXTERNAL,HERE,load_region,sections_of,sha
from episodes import WARMUP
from inputs import build_inputs
from policy import replay
from targets import build_cases


def field_replay(cases,scores,threshold):
    known_hits=known_false=unknown=0
    days=sum(len(c["mask"]) for c in cases)/96
    rows=[]
    for c,p in zip(cases,scores):
        last=-4
        credited=set()
        for t in np.flatnonzero(np.asarray(p,dtype=np.float64)>=threshold):
            if t<last+4:
                continue
            last=t
            match=None
            if not c["mask"][t]:
                state="unverified"
                unknown+=1
            else:
                for j in range(np.searchsorted(c["events"],t+1),np.searchsorted(c["events"],t+3,side="right")):
                    if j not in credited:
                        match=j
                        break
                state="verified_false" if match is None else "hit"
                if match is None:
                    known_false+=1
                else:
                    credited.add(match)
                    known_hits+=1
            rows.append({"section":c["section"],"issue_slot":int(t),"outcome":state,
                         "matched_onset_slot":int(c["events"][match]) if match is not None else None})
    return {"calendar_section_days":days,"total_issued":known_hits+known_false+unknown,"known_hits":known_hits,
            "known_false":known_false,"unverified":unknown,"false_per_calendar_day_lower":known_false/days,
            "false_per_calendar_day_upper":(known_false+unknown)/days},rows


def intervals(cases,all_events,choice,nrep=1000):
    sections=[c["section"] for c in cases]
    n=len(sections); days=28
    counts=np.zeros((n,days),int)
    byarm={}
    for arm,rows in all_events.items():
        wins=np.zeros_like(counts)
        denomin=np.zeros_like(counts)
        for row in rows:
            i=sections.index(row["section"])
            j=row["onset_slot"]//96
            wins[i,j]+=row["hit"]
            denomin[i,j]+=1
        if byarm:
            assert np.array_equal(counts,denomin)
        counts=denomin
        byarm[arm]=wins
    rng=np.random.default_rng(20260228)
    comparisons=["reference","logistic"]
    values={a:[] for a in comparisons}
    for _ in range(nrep):
        sw=np.bincount(rng.integers(n,size=n),minlength=n)
        b=rng.integers(days,size=days//2)
        dw=np.bincount(np.column_stack([b,(b+1)%days]).ravel(),minlength=days)
        mult=sw[:,None]*dw
        denom=(mult*counts).sum()
        if denom:
            for a in comparisons:
                values[a].append(100*((byarm[choice]-byarm[a])*mult).sum()/denom)
    out=[]
    for a in comparisons:
        vals=values[a]
        lo,hi=(np.percentile(vals,[2.5,97.5]) if vals else [np.nan,np.nan])
        diff=100*(byarm[choice]-byarm[a]).sum()/counts.sum() if counts.sum() else np.nan
        out.append({"selected":choice,"control":a,"recall_gain_pp":diff,"lower_pp":lo,"upper_pp":hi,
                    "finite_replicates":len(vals),"requested_replicates":nrep})
    return pd.DataFrame(out)


def check_feature_visibility(sites,clock,speed,valid,published):
    sample=[WARMUP+5,WARMUP+12*96+46,WARMUP+27*96+50]
    sections=sections_of(sites)
    reference,_=build_inputs(sites,clock,speed,valid)
    for parity in (0,1):
        target=(sites.band_km.to_numpy()//5)%2==parity
        keep=(sections.band_km.to_numpy()//5)%2==parity
        for t in sample:
            clone=speed.copy(); mask=valid.copy()
            clone[target]=149;mask[target]=True
            clone[:,t:]=1;mask[:,t:]=True
            altered,_=build_inputs(sites,clock,clone,mask)
            for key in reference:
                np.testing.assert_array_equal(reference[key][keep,t-WARMUP],altered[key][keep,t-WARMUP])
    assert set(sections.section)==set(published)
    return {"hidden_site_and_future_perturbation_issues":len(sample),"complementary_deployments":2,
            "feature_designs":len(reference)}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    a=cli.parse_args()
    receipt=json.loads((HERE/"forecast_lock.json").read_text())
    for file,key in [("development_lock.json","development_lock_sha256"),("external_sources.csv","external_sources_sha256"),
                     ("external_inventory.csv","external_inventory_sha256"),("external_allocations.csv","external_allocations_sha256")]:
        assert sha((HERE/file).read_bytes())==receipt[key]
    lock=json.loads((HERE/"development_lock.json").read_text())
    scores={}
    for arm,digest in receipt["prediction_hashes"].items():
        path=HERE/"forecasts"/f"{arm}.npz"
        assert sha(path.read_bytes())==digest
        with np.load(path) as a_data:
            scores[arm]=a_data["scores"];order=a_data["sections"]
    sites,clock,speed,valid=load_region(EXTERNAL,a.cache)
    assert np.array_equal(order,sections_of(sites).section.to_numpy())
    cases=build_cases(sites,clock,speed,valid)
    metrics=[]; field=[]; all_events={}; alarms=[]; field_rows=[]
    for arm,p in scores.items():
        threshold=lock["rules"][arm]["threshold"]
        m,w,e=replay(cases,p,threshold,detail=True)
        metrics.append({"arm":arm,"threshold":threshold,**m})
        all_events[arm]=e
        alarms.extend(dict(arm=arm,**v) for v in w)
        f,res=field_replay(cases,p,threshold)
        field.append({"arm":arm,**f})
        field_rows.extend(dict(arm=arm,**v) for v in res)
    table=pd.DataFrame(metrics).set_index("arm")
    table.to_csv(HERE/"external_metrics.csv")
    pd.DataFrame(field).to_csv(HERE/"calendar_time_metrics.csv",index=False)
    for filename,rows in [("issued_warnings",alarms),("calendar_time_warnings",field_rows),
                          ("event_matches",[dict(arm=k,**r) for k,v in all_events.items() for r in v])]:
        pd.DataFrame(rows).to_csv(HERE/f"{filename}.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    support=pd.DataFrame([{"section":c["section"],"eligible_target_sites":c["label_sites"],
                           "observable_quarters":int(c["mask"].sum()),"corroborated_starts":c["all_observed_starts"],
                           "observable_events":len(c["events"])} for c in cases])
    support.to_csv(HERE/"external_case_support.csv",index=False)
    choice=lock["choice"]
    pair=intervals(cases,all_events,choice)
    pair.to_csv(HERE/"paired_recall_intervals.csv",index=False)
    checks={"at_least_50_external_events":bool(table.loc[choice,"events"]>=50),
            "at_least_four_event_sections":bool((support.observable_events>0).sum()>=4),
            "gain_at_least_5pp_vs_both":bool((pair.recall_gain_pp>=5).all()),
            "positive_lower_bound_vs_both":bool((pair.lower_pp>0).all()),
            "within_false_warning_allowance":bool(table.loc[choice,"false_alerts_per_day"]<=.25)}
    output={"development_choice":choice,"criteria":checks,"meets_all":all(checks.values()),
            "sections_with_events":int((support.observable_events>0).sum()),"mapped_sections":len(support),
            "mapped_sites":len(sites),"masked_eligible_sites":int(support.eligible_target_sites.sum()),
            **check_feature_visibility(sites,clock,speed,valid,order)}
    (HERE/"external_decision.json").write_text(json.dumps(output,indent=2)+"\n")
    print(table[["hits","events","false_alerts","observable_section_days","false_alerts_per_day","recall"]].round(4).to_string())
    print(output)


if __name__=="__main__":
    main()
