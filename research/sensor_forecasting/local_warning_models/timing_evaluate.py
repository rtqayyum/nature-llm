"""Score the frozen timing decisions, including matched-workload false-alert and timing audits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cohorts import HERE, TIMING, TIMING_TEST, arrays, sha
from evaluate_new import EVENT_COLUMNS, ISSUE_COLUMNS, intervals, pooled_metrics
from experiment_new import dump
from operating import metrics, outcomes
from targets import build_cases
from timing_policy import METHODS, OUTPUT
from audit_new import visibility
from census import site_eligibility


def main(cache):
    receipt=json.loads((OUTPUT/"forecast_lock.json").read_text())
    assert receipt["original_model_lock"]==sha((HERE/"development_lock.json").read_bytes())
    tables,alerts,events,diag,support=[],[],[],[],[]
    for key in TIMING_TEST:
        meta=receipt["cohorts"][key]
        area=key.split("_")[0]
        path=OUTPUT/"forecasts"/f"{key}.npz"
        for path0,digest in [(path,meta["file_sha256"]),(cache/f"road_panel_{key}.npz",meta["monthly_panel_sha256"]),
                  (cache/f"road_panel_{area}_history.npz",meta["history_sha256"]),
                  (OUTPUT/"forecasts"/f"{area}_thresholds.npz",meta["thresholds_sha256"])]:
            assert sha(path0.read_bytes())==digest
        ar=arrays(cache,key)
        sites,c,s,_,v=ar
        cases=build_cases(sites,c,s,v)
        look=outcomes(cases)
        _,keep,_=site_eligibility(sites,c,s,v)
        support.append(dict(cohort=key,sites=len(sites),sections=len(cases),eligible_sites=int(keep.sum()),
                            observed_onsets=sum(len(x["events"]) for x in cases),visibility_checks=visibility(ar)))
        with np.load(path) as z:
            np.testing.assert_array_equal(z["sections"],[a["section"] for a in cases])
            for signal in METHODS:
                for timing in ("static","dynamic"):
                    arm=timing+"_"+signal
                    issued=z[arm]
                    assert (np.diff(issued[:,1])>=4).all()
                    by=[issued[issued[:,0]==i,1] for i in range(len(cases))]
                    m,aa,ee=metrics(cases,look,by,detail=True)
                    assert sum(x[-1] for x in ee)==m["hits"]
                    assert m["total_issued"]==meta["warnings_for_every_policy"]
                    # Reclassify each saved alert from the ground-truth event clock independently.
                    expected={"hit":0,"false":0,"unverified":0}
                    for i,t in issued:
                        case=cases[i]
                        state="unverified" if not case["mask"][t] else "hit" if any(1<=u-t<=3 for u in case["events"]) else "false"
                        expected[state]+=1
                    assert tuple(expected.values())==(m["hits"],m["false_alerts"],m["unverified"])
                    tables.append(dict(cohort=key,arm=arm,policy="matched_quota",**m))
                    alerts.extend((key,"matched_quota",arm,*r) for r in aa)
                    events.extend((key,"matched_quota",arm,*r) for r in ee)
                    potential=int((np.stack(look)[:,issued[:,1]]>=0).any(axis=0).sum())
                    origin=set(z["static_"+signal][:,1])
                    overlap=len(origin & set(issued[:,1]))
                    diag.append(dict(cohort=key,arm=arm,issued=len(issued),issue_times_outside_fixed_schedule=len(issued)-overlap,
                                     slots_with_an_observable_onset_anywhere=potential,hits=m["hits"]))
    af=pd.DataFrame(alerts,columns=ISSUE_COLUMNS)
    af["onset_slot"]=af.onset_slot.astype("Int64")
    ef=pd.DataFrame(events,columns=EVENT_COLUMNS)
    gzip={"method":"gzip","mtime":0}
    af.to_csv(OUTPUT/"issued.csv.gz",index=False,compression=gzip)
    ef.to_csv(OUTPUT/"events.csv.gz",index=False,compression=gzip)
    m=pd.DataFrame(tables)
    m.to_csv(OUTPUT/"monthly_results.csv",index=False)
    reg=pooled_metrics(m,af,areas=TIMING)
    reg.to_csv(OUTPUT/"regional_results.csv",index=False)
    pd.DataFrame(support).to_csv(OUTPUT/"audit.csv",index=False)
    pd.DataFrame(diag).to_csv(OUTPUT/"timing_comparison.csv",index=False)
    proposed="dynamic_analogue";base="static_schedule"
    pairs=[(proposed,c) for c in (base,"static_analogue","dynamic_schedule")]
    pairs.extend([("dynamic_qwen_analogue",proposed),("static_qwen_analogue","static_analogue"),("dynamic_schedule",base)])
    ci=intervals(ef,{},TIMING_TEST,OUTPUT,pairs)
    ci.to_csv(OUTPUT/"paired_differences.csv",index=False)
    x=ci[(ci.arm==proposed)&(ci.control==base)].set_index("area")
    reg0=reg[reg.area=="pooled"].set_index("arm")
    passed=bool(x.loc["pooled","recall_gain_pp"]>=10 and x.loc["pooled","lower_pp"]>0 and all(x.loc[k,"recall_gain_pp"]>0 for k in TIMING)
             and reg0.loc[proposed,"false_alerts"]<=reg0.loc[base,"false_alerts"] and reg0.loc[proposed,"unverified"]<=reg0.loc[base,"unverified"])
    lower=float(ci[(ci.area=="pooled")&(ci.arm==proposed)&(ci.control=="dynamic_schedule")].iloc[0].lower_pp)
    dump(OUTPUT/"decision.json",{"proposed":proposed,"reference":base,"large_transferable_gain":passed,
         "positive_pooled_lower_bound_vs_dynamic_classical":bool(lower>0),"paired_replicates":2000})
    print(reg0[["events","hits","false_alerts","unverified","total_issued","median_lead_minutes"]].to_string())
    print(ci[ci.area=="pooled"].to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    main(p.parse_args().cache)
