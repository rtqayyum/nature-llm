"""Open target outcomes only after the external score files and hashes have been frozen."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cohorts import CENTRES, HERE, TEST, arrays, clock_for, sha
from experiment_new import allocate, dump, plan
from operating import issued, metrics, outcomes
from targets import build_cases
from score_results import independent

EVENT_COLUMNS=["cohort","policy","arm","section","onset_order","onset_slot","hit"]
ISSUE_COLUMNS=["cohort","policy","arm","section","issue_slot","outcome","onset_slot"]


def equal_false(cases,lookups,scores,budget):
    cap=int(np.floor(sum(c["mask"].sum() for c in cases)/96*budget))
    values=np.where(np.stack([c["mask"] for c in cases]),scores,-np.inf)
    order=np.argsort(-values.ravel(),kind="stable")
    blocked=np.zeros_like(values,dtype=bool)
    slots=[[] for _ in cases]
    false=0
    for pos in order:
        if false==cap:
            break
        i,t=divmod(int(pos),values.shape[1])
        if not np.isfinite(values[i,t]):
            break
        if blocked[i,t]:
            continue
        slots[i].append(t)
        blocked[i,max(0,t-3):t+4]=True
        false+=int(lookups[i][t]<0)
    assert false==cap
    return [np.sort(np.asarray(t,dtype=int)) for t in slots]


def pooled_metrics(table,alarms,areas=CENTRES):
    rows=[]
    for area in [*areas,"pooled"]:
        df=table if area=="pooled" else table[table.cohort.str.startswith(area)]
        detail=alarms if area=="pooled" else alarms[alarms.cohort.str.startswith(area)]
        for (policy,arm),g in df.groupby(["policy","arm"]):
            m=g[["events","hits","misses","false_alerts","unverified","total_issued","observable_section_days","calendar_section_days"]].sum()
            ev,h,f,u=[int(m[k]) for k in ("events","hits","false_alerts","unverified")]
            wins=detail[(detail.policy==policy)&(detail.arm==arm)&(detail.outcome=="hit")]
            assert len(wins)==h
            rows.append(dict(area=area,policy=policy,arm=arm,**m.to_dict(),recall=h/ev if ev else None,
                             precision=h/(h+f) if h+f else None,
                             false_per_observable_day=f/m.observable_section_days if m.observable_section_days else None,
                             upper_false_per_calendar_day=(f+u)/m.calendar_section_days,
                             median_lead_minutes=float(((wins.onset_slot-wins.issue_slot)*15).median()) if len(wins) else None))
    return pd.DataFrame(rows)


def intervals(eventlog,lock,cohorts=TEST,dest=HERE,comparisons=None):
    if comparisons is None:
        proposed,numerical,extension=lock["proposed"],lock["numerical"],lock["best_qwen_extension"]
        comparisons=[(proposed,c) for c in [lock["strongest_classical"],"schedule","logistic","boosted","prior_combination","qwen"]]
        comparisons.extend([(extension,numerical),("qwen","categorical_logistic"),("qwen","schedule")])
    pairs=list(dict.fromkeys(comparisons))
    output=[]
    for policy,sub in eventlog.groupby("policy"):
        by_area={}
        sections={}
        for cohort in cohorts:
            t=sub[sub.cohort==cohort].pivot(index=["section","onset_order","onset_slot"],columns="arm",values="hit").reset_index()
            with np.load(dest/"forecasts"/f"{cohort}.npz") as archive:
                section_names=archive["sections"].tolist()
            area=cohort.split("_")[0]
            assert area not in sections or sections[area]==section_names
            sections[area]=section_names
            days=len(clock_for(cohort))//96-7
            cube=np.zeros((len(section_names),days,1+len(pairs)),dtype=int)
            for r in t.to_dict("records"):
                cell=cube[section_names.index(r["section"]),r["onset_slot"]//96]
                cell[0]+=1
                for j,(a,b) in enumerate(pairs,1):
                    cell[j]+=r[a]-r[b]
            by_area.setdefault(area,[]).append(cube)
        rng=np.random.default_rng(20261219)
        draws,totals={},{}
        for area,cubes in by_area.items():
            n=len(sections[area])
            totals[area]=sum(c.sum(axis=(0,1)) for c in cubes)
            val=np.zeros((2000,len(pairs)+1),int)
            for rep in range(len(val)):
                sec=rng.integers(n,size=n)
                for cube in cubes:
                    days=cube.shape[1]
                    first=rng.integers(days,size=(days+1)//2)
                    ds=np.column_stack([first,(first+1)%days]).ravel()[:days]
                    val[rep]+=cube[sec[:,None],ds].sum(axis=(0,1))
            draws[area]=val
        draws["pooled"]=sum(draws.values())
        totals["pooled"]=sum(totals.values())
        for area,x in draws.items():
            good=x[:,0]>0
            for j,(a,b) in enumerate(pairs,1):
                pct=100*x[good,j]/x[good,0]
                lo,hi=np.quantile(pct,[.025,.975]) if len(pct) else (np.nan,np.nan)
                base=totals[area]
                output.append(dict(area=area,policy=policy,arm=a,control=b,net_events=int(base[j]),
                                   recall_gain_pp=100*base[j]/base[0] if base[0] else None,
                                   lower_pp=lo,upper_pp=hi,finite_replicates=len(pct)))
    return pd.DataFrame(output)


def evaluate(cache):
    lock=json.loads((HERE/"development_lock.json").read_text())
    receipt=json.loads((HERE/"forecast_lock.json").read_text())
    assert receipt["development_lock_sha256"]==sha((HERE/"development_lock.json").read_bytes())
    tables,events,alerts,ceilings=[],[],[],[]
    for cohort in TEST:
        meta=receipt["cohorts"][cohort]
        path=HERE/"forecasts"/f"{cohort}.npz"
        assert sha(path.read_bytes())==meta["forecast_file_sha256"]
        assert sha((cache/f"road_panel_{cohort}.npz").read_bytes())==meta["panel_sha256"]
        sites,clock,speed,_,valid=arrays(cache,cohort)
        cases=build_cases(sites,clock,speed,valid)
        look=outcomes(cases)
        with np.load(path) as f:
            scores={arm:f[arm] for arm in lock["forecast_arms"]}
            times=f["issue_slots"]
            np.testing.assert_array_equal(f["sections"],[c["section"] for c in cases])
        np.testing.assert_array_equal(times,plan(scores["schedule"]))
        max_hits=int(np.any(np.stack(look)[:,times]>=0,axis=0).sum())
        unique_events=sum(len(np.unique(l[times][l[times]>=0])) for l in look)
        ceilings.append(dict(cohort=cohort,events=sum(len(c["events"]) for c in cases),fixed_warnings=len(times),
                             slots_with_at_least_one_verifiable_onset=max_hits,section_onsets_addressable=unique_events))
        for arm,s in scores.items():
            selections={"fixed":allocate(s,scores["schedule"],times)}
            assert np.array_equal(np.sort(np.concatenate(selections["fixed"])),times)
            for q in (.10,.25):
                rule=lock["continuous_rules"][arm][str(q)]
                selections["continuous_"+str(q)]=[issued(x,rule["threshold"],rule["reset"]) for x in s]
                for series,ticks in zip(s,selections["continuous_"+str(q)]):
                    np.testing.assert_array_equal(independent(series,rule["threshold"],rule["reset"]),ticks)
                selections["hindsight_"+str(q)]=equal_false(cases,look,s,q)
            for policy,ts in selections.items():
                m,aa,ee=metrics(cases,look,ts,detail=True)
                assert sum(r[-1] for r in ee)==m["hits"]
                if policy=="fixed":
                    assert m["hits"]<=max_hits and m["total_issued"]==len(times)
                if policy.startswith("hindsight"):
                    assert m["unverified"]==0
                tables.append(dict(cohort=cohort,arm=arm,policy=policy,**m))
                alerts.extend((cohort,policy,arm,*r) for r in aa)
                events.extend((cohort,policy,arm,*r) for r in ee)
    af=pd.DataFrame(alerts,columns=ISSUE_COLUMNS)
    af["onset_slot"]=af.onset_slot.astype("Int64")
    ef=pd.DataFrame(events,columns=EVENT_COLUMNS)
    gzip={"method":"gzip","mtime":0}
    af.to_csv(HERE/"issued.csv.gz",index=False,compression=gzip)
    ef.to_csv(HERE/"events.csv.gz",index=False,compression=gzip)
    monthly=pd.DataFrame(tables)
    monthly.to_csv(HERE/"monthly_results.csv",index=False)
    regional=pooled_metrics(monthly,af)
    regional.to_csv(HERE/"regional_results.csv",index=False)
    ci=intervals(ef,lock)
    ci.to_csv(HERE/"paired_differences.csv",index=False)
    pd.DataFrame(ceilings).to_csv(HERE/"workload_ceiling.csv",index=False)
    a,b=lock["proposed"],lock["strongest_classical"]
    comp=ci[(ci.policy=="fixed")&(ci.arm==a)&(ci.control==b)].set_index("area")
    primary=regional.query("policy=='fixed' and area=='pooled'").set_index("arm")
    passed=bool(comp.loc["pooled","recall_gain_pp"]>=10 and comp.loc["pooled","lower_pp"]>0
             and all(comp.loc[r,"recall_gain_pp"]>0 for r in CENTRES) and primary.loc[a,"false_alerts"]<=primary.loc[b,"false_alerts"])
    dump(HERE/"decision.json",{"proposed":a,"strongest_classical":b,"large_transferable_gain":passed,
                               "criterion_points":10,"comparison":"fixed common times and total alerts","bootstrap_draws":2000})
    print(primary[["events","hits","false_alerts","unverified","total_issued","recall","median_lead_minutes"]].to_string())
    print(comp.to_string())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    evaluate(cli.parse_args().cache)
