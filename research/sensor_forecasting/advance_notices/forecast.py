"""Freeze all daily notice inputs, section scores and matched-budget issue decisions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data import CENTRES, COHORTS, HERE, PANELS, RECORDS, S2, arrays, period, save_json, sha
from experiment_new import plan
from methods import fit_profile, make_packet
from timing_policy import three_scores

QUOTAS = {"q125": 1/8, "q250": 1/4, "q500": 1/2}
# Base at issue, notice field, maximum odds multiplier, same S1 times.
ARMS = {
    "s1": ("schedule",None,1,False), "s2_num": ("analogue",None,1,False),
    "s2_llm": ("qwen_analogue",None,1,False),
    "fields": ("schedule","native",4,False), "rules": ("schedule","rules",4,False),
    "s3": ("schedule","text",4,False), "s2_s3": ("qwen_analogue","text",4,False),
    "fixed_times": ("schedule","text",4,True), "weak": ("schedule","text",2,False),
    "strong": ("schedule","text",8,False), "late": ("schedule","late",4,False),
    "earlier_hour": ("schedule","earlier_hour",4,False),
    "later_hour": ("schedule","later_hour",4,False),
}
CORE = ("s1","s2_num","s2_llm","fields","rules","s3","s2_s3")


def inputs():
    files = pd.read_csv(RECORDS/"weekly_snapshots.csv",parse_dates=["available_utc"])
    files["available_utc"] = pd.to_datetime(files.available_utc,utc=True)
    works = pd.read_csv(RECORDS/"linked_versions.csv.gz",keep_default_na=False)
    works["record_id"] = np.arange(len(works))
    for name in ("start","end"):
        works[name] = pd.to_datetime(works[name],format="%d-%b-%Y %H:%M",errors="coerce")
    works["published"] = pd.to_datetime(works.published,format="mixed",errors="coerce",utc=True)
    works = works.merge(files[["date","available_utc"]],left_on="snapshot",right_on="date",validate="many_to_one")
    works["first_seen"] = works.groupby(["version"])["available_utc"].transform("min")
    works["first_seen"] = works[["first_seen","published"]].max(axis=1)
    q = pd.read_csv(HERE/"qwen_weights.csv")
    works = works.merge(q,on=["road","direction","text_id"],how="left",validate="many_to_one")
    assert works.loc[works.area.isin(CENTRES),"text_weight"].notna().all()
    assert works.record_id.is_unique
    return files,works


def exposure(area,sections,clock,files,works,lag=0,summer_shift=0):
    n,t=len(sections),len(clock)
    result={key:np.zeros((n,t),dtype=np.float32) for key in ("native","rules","text")}
    witness=np.full((3,n,t),-1,dtype=np.int32)
    winner=np.full((n,t),-1,dtype=np.int32)
    si={name:i for i,name in enumerate(sections)}
    local=works[works.area==area]
    subsets={key:frame for key,frame in local.groupby("snapshot")}
    snapshot_used=[]
    for day in range(t//96):
        start=day*96
        midnight=clock[start]
        local_day=midnight.tz_localize("Europe/London")
        cutoff=local_day.tz_convert("UTC")-pd.Timedelta(days=lag)
        seen=files[files.available_utc<=cutoff]
        snapshot_used.append(-1)
        if seen.empty:
            continue
        release=seen.iloc[-1]
        if cutoff-release.available_utc>pd.Timedelta(days=14):
            continue
        snapshot_used[-1]=int(release.date.replace("-",""))
        group=subsets.get(release.date)
        if group is None:
            continue
        lead_times=clock[start:start+96].to_numpy()[None,:]+np.arange(1,4)[:,None]*np.timedelta64(15,"m")
        if summer_shift:
            mask_dst=np.array([bool(ts.tz_localize("Europe/London",nonexistent="shift_forward",ambiguous=False).dst())
                               for ts in pd.to_datetime(lead_times.ravel())]).reshape(lead_times.shape)
            lead_times=lead_times-mask_dst.astype(int)*np.timedelta64(summer_shift,"h")
        possible=group[group.status.eq("Published") & (group.published<=cutoff) & (group.start<midnight+pd.Timedelta(hours=27)) &
                       (group.end>midnight-pd.Timedelta(hours=2)) & (group.end>group.start)]
        for v in possible.itertuples():
            i=si[v.section]
            active=(lead_times>=v.start.to_datetime64()) & (lead_times<v.end.to_datetime64())
            covered=active.any(axis=0)
            if not covered.any():
                continue
            sl=result["native"][i,start:start+96]
            sl[covered]=np.maximum(sl[covered],v.weight)
            for h in range(3):
                pos=start+np.flatnonzero(active[h])+h+1
                pos=pos[pos<t]
                witness[h,i,pos[witness[h,i,pos]<0]]=v.record_id
            if v.night and v.end-v.start>pd.Timedelta(hours=24):
                # Work described as overnight is restricted to 20:00–06:00 for long date ranges.
                hour=(lead_times.astype("datetime64[h]").astype(int)%24)
                active &= (hour>=20)|(hour<6)
            covered=active.any(axis=0)
            for key,value in (("rules",v.rule),("text",v.text_weight)):
                if pd.isna(value):
                    continue
                dst=result[key][i,start:start+96]
                score=np.float32(value*v.weight)
                better=covered & (score>dst)
                dst[better]=score
                if key=="text":
                    winner[i,start:start+96][better]=v.record_id
    result.update(onset_witness=witness,issue_witness=winner,snapshot_dates=np.asarray(snapshot_used,dtype=np.int32))
    return result


def adjust(base, feature, strength):
    if feature is None:
        return base
    multiplier=np.power(np.float32(strength),feature)
    return base*multiplier/(1+base*(multiplier-1))


def issue_times(envelope,quota):
    n,t=envelope.shape
    slots=[]
    for day in range(t//96):
        budget=int((day+1)*n*quota)-int(day*n*quota)
        if budget==0:
            continue
        maximum=envelope[:,day*96:(day+1)*96].max(axis=0)
        chosen=[]
        for q in np.argsort(-maximum,kind="stable"):
            if 4<=q<=92 and all(abs(int(q)-x)>=4 for x in chosen):
                chosen.append(int(q))
                if len(chosen)==budget:
                    break
        assert len(chosen)==budget
        slots.extend(day*96+q for q in sorted(chosen))
    return np.asarray(slots,dtype=np.int32)


def decisions(base,signals):
    prior=base["schedule"]
    issued={}
    for arm,(model,key,strength,fixed) in ARMS.items():
        field=signals[key] if key else None
        at_issue=adjust(base[model],field,strength)
        planner=prior if fixed else adjust(prior,field,strength)
        for q,quota in QUOTAS.items():
            if q!="q250" and arm not in CORE:
                continue
            slots=issue_times(planner,quota)
            loc=[np.lexsort((np.arange(len(prior)),-prior[:,t],-at_issue[:,t]))[0] for t in slots]
            issued[arm+"__"+q]=np.column_stack([loc,slots]).astype(np.int32)
            assert len(slots)==int(prior.shape[0]*prior.shape[1]//96*quota)
            assert (np.diff(slots)>=4).all()
            if arm=="s1" and q=="q250":
                np.testing.assert_array_equal(slots,plan(prior))
    return issued


def freeze():
    files,works=inputs()
    dest=HERE/"forecasts"
    dest.mkdir(exist_ok=True)
    lock={}
    for area in CENTRES:
        hist=make_packet(arrays(area+"_history"),truth=True)
        profile=fit_profile(hist["cases"],hist["clock"])
        for key in [x for x in COHORTS if x.startswith(area+"_")]:
            p=make_packet(arrays(key),truth=False)
            clock,sections=p["clock"],p["sections"]
            base=three_scores(hist,profile,p)
            signals=exposure(area,sections,clock,files,works)
            signals["late"]=exposure(area,sections,clock,files,works,lag=7)["text"]
            for label,hours in (("earlier_hour",-1),("later_hour",1)):
                signals[label]=(exposure(area,sections,clock,files,works,summer_shift=hours)["text"]
                                if clock[-1]>=pd.Timestamp("2026-03-29") else signals["text"])
            issued=decisions(base,signals)
            assert np.array_equal(adjust(base["schedule"],np.zeros_like(base["schedule"]),4),base["schedule"])
            pivot=8*96
            past=files[files.available_utc<=clock[pivot].tz_localize("Europe/London").tz_convert("UTC")]
            x=exposure(area,sections,clock[:pivot],past,works)
            for name in ("native","rules","text","issue_witness"):
                np.testing.assert_array_equal(x[name],signals[name][:,:pivot])
            path=dest/(key+".npz")
            np.savez_compressed(path,sections=sections,**base,**signals,**issued)
            lock[key]={"sha256":sha(path.read_bytes()),"observations":sha((PANELS/(key+".npz")).read_bytes()),
                       "commissioning":sha((PANELS/(area+"_history.npz")).read_bytes()),
                       "receipt":sha((RECORDS/(key+".csv")).read_bytes()),"warnings":len(issued["s1__q250"])}
            print("Frozen",key,len(issued),"policies and budgets",flush=True)
    inputs_used=[RECORDS/"weekly_snapshots.csv",RECORDS/"linked_versions.csv.gz",RECORDS/"descriptions.csv.gz",
                 RECORDS/"inventory.csv",HERE/"qwen_weights.csv",HERE/"qwen_notice_logits.csv.gz"]
    save_json(HERE/"forecast_lock.json",{"study":"S3 advance notices","cohorts":lock,
              "inputs":{str(p.relative_to(HERE)):sha(p.read_bytes()) for p in inputs_used},
              "base_study":"dd292d1e6ee8b949d21355bf2fbe1216fbdbc801"})


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        freeze()
