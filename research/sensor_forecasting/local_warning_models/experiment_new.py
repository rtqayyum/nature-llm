"""Select forecasters on exposed data, freeze fresh forecasts, and allocate alerts online."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cohorts import DEV, TEST, FOLLOW, HERE, arrays, clock_for, sha
from methods import CLASSICAL, VARIANTS, prepare_area, regional_scores
from operating import metrics, outcomes, settings


def dump(file, obj):
    file.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


def plan(prior):
    n,t=prior.shape
    day_count=t//96
    assert day_count*96==t
    result=[]
    for day in range(day_count):
        budget=((day+1)*n)//4-(day*n)//4
        envelope=prior[:,day*96:(day+1)*96].max(axis=0)
        order=np.argsort(-envelope,kind="stable")
        times=[]
        for q in order:
            if 4<=q<=92 and all(abs(q-other)>=4 for other in times):
                times.append(int(q))
                if len(times)==budget:
                    break
        assert len(times)==budget
        result.extend(day*96+q for q in sorted(times))
    result=np.asarray(result,dtype=int)
    assert len(result)==(n*day_count)//4 and (np.diff(result)>=4).all()
    return result


def allocate(scores, prior, times):
    # Every method receives identical issue times. Break equal risks by the same local schedule, then map order.
    by_section=[[] for _ in range(len(scores))]
    ids=np.arange(len(scores))
    for t in times:
        i=np.lexsort((ids,-prior[:,t],-scores[:,t]))[0]
        by_section[i].append(t)
    return [np.asarray(v,dtype=int) for v in by_section]


def develop(cache):
    cases=[]
    stacked={}
    workload=[]
    area_cache={}
    for key in DEV:
        area=key.split("_")[0]
        if area not in area_cache:
            area_cache[area]=prepare_area(cache,area)
        p,arms=regional_scores(cache,key,area_cache[area],truth=True)
        with np.load(FOLLOW/"forecasts"/f"{key}.npz") as saved:
            for old,new in [("schedule","schedule"),("combined_two","prior_combination")]:
                np.testing.assert_array_equal(saved[old],arms[new])
        cc=p["cases"]
        cases.extend(cc)
        lu=outcomes(cc)
        times=plan(arms["schedule"])
        for a,s in arms.items():
            stacked.setdefault(a,[]).extend(list(s))
            m,_,_=metrics(cc,lu,allocate(s,arms["schedule"],times))
            assert m["total_issued"]==len(times)
            workload.append(dict(cohort=key,arm=a,**m))
        print("Development forecasts",key,flush=True)
    table=pd.DataFrame(workload)
    stats=table.groupby("arm")[["hits","unverified"]].sum()
    def select(choices):
        return max(choices,key=lambda a:(stats.loc[a,"hits"],-stats.loc[a,"unverified"],-choices.index(a)))
    numerical=select(list(VARIANTS))
    extensions=[numerical+"_qwen_half",numerical+"_qwen_full"]
    best_qwen=select(extensions)
    proposed=select([numerical,*extensions])
    classical=select(CLASSICAL)
    selected=list(dict.fromkeys([*CLASSICAL,"qwen",numerical,*extensions]))
    rules={}
    for a in selected:
        rules[a]={str(b):rule for b,rule in settings(cases,stacked[a]).items() if b in (.1,.25)}
    table.to_csv(HERE/"development_fixed_workload.csv",index=False)
    meta={"calibration_cohorts":DEV,"test_cohorts":TEST,"numerical":numerical,"best_qwen_extension":best_qwen,
          "proposed":proposed,"strongest_classical":classical,"forecast_arms":selected,"continuous_rules":rules,
          "development_workload_sha256":sha((HERE/"development_fixed_workload.csv").read_bytes()),
          "qwen_states_sha256":sha((HERE/"qwen_state_scores.csv").read_bytes()),"legacy_model_sha256":
             json.loads((FOLLOW/"development_lock.json").read_text())["models"]["pressure"]}
    dump(HERE/"development_lock.json",meta)
    print(stats.to_string(),flush=True)
    print("Selected",numerical,best_qwen,proposed,classical,flush=True)


def freeze(cache):
    lock=json.loads((HERE/"development_lock.json").read_text())
    assert sha((HERE/"qwen_state_scores.csv").read_bytes())==lock["qwen_states_sha256"]
    dest=HERE/"forecasts"
    dest.mkdir(exist_ok=True)
    receipt={}
    hist={}
    for key in TEST:
        area=key.split("_")[0]
        if area not in hist:
            hist[area]=prepare_area(cache,area)
        p,scores=regional_scores(cache,key,hist[area],truth=False)
        use={a:scores[a] for a in lock["forecast_arms"]}
        slots=plan(use["schedule"])
        path=dest/f"{key}.npz"
        np.savez_compressed(path,sections=p["sections"],issue_slots=slots,**use)
        p["allocation"].query("design=='reference'").to_csv(HERE/"sources"/f"allocation_{key}.csv",index=False)
        receipt[key]={"forecast_file_sha256":sha(path.read_bytes()),"fixed_alerts_per_method":len(slots),
                      "source_sha256":sha((HERE/"sources"/f"{key}.csv").read_bytes()),"shape":list(use["schedule"].shape),
                      "panel_sha256":sha((cache/f"road_panel_{key}.npz").read_bytes()),"history_panel_sha256":sha((cache/f"road_panel_{area}_history.npz").read_bytes())}
    dump(HERE/"forecast_lock.json",{"development_lock_sha256":sha((HERE/"development_lock.json").read_bytes()),"cohorts":receipt})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["develop","freeze"])
    ap.add_argument("cache",type=Path)
    a=ap.parse_args()
    with threadpool_limits(limits=2):
        (develop if a.stage=="develop" else freeze)(a.cache)
