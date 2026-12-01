"""Commission an optimal stopping rule and freeze its actual actions on new roads."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from cohorts import HERE, TIMING_TEST, arrays, commission_arrays, sha
from methods import analogues, fit_profile, logits, lookup, make_packet, qwen_evidence
from experiment_new import allocate, dump, plan

OUTPUT=HERE/"timing"
METHODS=("schedule","analogue","qwen_analogue")


def three_scores(history,profile,p):
    prior,_=lookup(profile,p["clock"])
    num=analogues(history,p,prior)["analog_72_high"]
    _,delta=qwen_evidence(p,prior)
    return {"schedule":prior.astype(np.float32),"analogue":num,"qwen_analogue":expit(logits(num)+.5*delta).astype(np.float32)}


def thresholds(samples,weekdays,max_budget):
    """V(q,b) is the expected future sum of useful-warning probabilities with b warnings left."""
    days,horizon=samples.shape
    assert (days,horizon)==(14,96)
    cuts=np.full((7,96,max_budget+1),np.inf)
    for day in range(7):
        weight=np.where((weekdays<5)==(day<5),1.,.05)+.5*(weekdays==day)
        value=np.full((100,max_budget+1),-np.inf)
        value[:,0]=0.
        for q in range(92,3,-1):
            near=np.arange(q-2,q+3)
            w=weight[:,None]*np.exp(-.5*((near-q)/1.3)**2)
            w=w/w.sum()
            x=samples[:,near]
            for b in range(1,max_budget+1):
                wait,after=value[q+1,b],value[q+4,b-1]
                if not np.isfinite(after):
                    value[q,b]=wait
                    continue
                cuts[day,q,b]=wait-after
                value[q,b]=np.sum(w*np.maximum(wait,x+after))
    return cuts


def train(cache,area):
    data=commission_arrays(cache,area)
    h=make_packet(data,truth=True)
    profile=fit_profile(h["cases"],h["clock"])
    samples={a:np.empty((14,96)) for a in METHODS}
    for day in range(14):
        sl=slice(day*96,(day+1)*96)
        eligible=np.ones(len(h["clock"]),dtype=bool)
        eligible[max(0,day*96-3):min(len(eligible),(day+1)*96+3)]=False
        hist={**h,"cases":[{**c,"mask":c["mask"] & eligible} for c in h["cases"]]}
        held={"clock":h["clock"][sl],"features":{"reference":h["features"]["reference"][:,sl]},"pressure":h["pressure"][:,sl]}
        risk=three_scores(hist,fit_profile(h["cases"],h["clock"],day),held)
        for a,score in risk.items():
            samples[a][day]=score.max(axis=0)
    max_b=(len(h["sections"])+3)//4
    dow=h["clock"][::96].dayofweek.to_numpy()
    return h,profile,{a:thresholds(v,dow,max_b) for a,v in samples.items()}


def dynamic(scores,prior,clock,cutoffs):
    n,t=prior.shape
    selected=[]
    ids=np.arange(n)
    for day in range(t//96):
        left=((day+1)*n)//4-(day*n)//4
        daynum=clock[day*96].dayofweek
        q=4
        while left and q<=92:
            t0=day*96+q
            loc=np.lexsort((ids,-prior[:,t0],-scores[:,t0]))[0]
            if scores[loc,t0]>=cutoffs[daynum,q,left]:
                selected.append((int(loc),t0))
                left-=1
                q+=4
            else:
                q+=1
        assert left==0
    return np.array(selected,dtype=int).reshape(-1,2)


def static(scores,prior):
    by=allocate(scores,prior,plan(prior))
    return np.array(sorted(((i,int(t)) for i,ss in enumerate(by) for t in ss),key=lambda v:v[1]),dtype=int).reshape(-1,2)


def freeze(cache):
    lock=json.loads((HERE/"development_lock.json").read_text())
    assert lock["numerical"]=="analog_72_high" and lock["proposed"]=="analog_72_high_qwen_half"
    assert sha((HERE/"qwen_state_scores.csv").read_bytes())==lock["qwen_states_sha256"]
    dest=OUTPUT/"forecasts"
    dest.mkdir(exist_ok=True)
    learned={}
    receipts={}
    for key in TIMING_TEST:
        area=key.split("_")[0]
        if area not in learned:
            learned[area]=train(cache,area)
            np.savez_compressed(dest/f"{area}_thresholds.npz",**learned[area][2])
        hist,profile,cut=learned[area]
        p=make_packet(arrays(cache,key),truth=False)
        scores=three_scores(hist,profile,p)
        prior=scores["schedule"]
        decisions={}
        for arm,s in scores.items():
            decisions["static_"+arm]=static(s,prior)
            decisions["dynamic_"+arm]=dynamic(s,prior,p["clock"],cut[arm])
            # Scores changed only after a specified instant cannot affect a prior choice.
            pivot=16*96+48
            clone=s.copy()
            clone[:,pivot:]=1-s[:,pivot:]
            altered=dynamic(clone,prior,p["clock"],cut[arm])
            previous=decisions["dynamic_"+arm]
            np.testing.assert_array_equal(previous[previous[:,1]<pivot],altered[altered[:,1]<pivot])
        n=len(plan(prior))
        assert all(len(v)==n and (np.diff(v[:,1])>=4).all() for v in decisions.values())
        path=dest/f"{key}.npz"
        np.savez_compressed(path,sections=p["sections"],**scores,**decisions)
        receipts[key]={"file_sha256":sha(path.read_bytes()),"monthly_panel_sha256":sha((cache/f"road_panel_{key}.npz").read_bytes()),
                       "history_sha256":sha((cache/f"road_panel_{area}_history.npz").read_bytes()),
                       "thresholds_sha256":sha((dest/f"{area}_thresholds.npz").read_bytes()),
                       "source_receipts_sha256":sha((OUTPUT/"sources"/f"{key}.csv").read_bytes()),
                       "warnings_for_every_policy":n,"score_shape":list(prior.shape)}
    dump(OUTPUT/"forecast_lock.json",{"original_model_lock":sha((HERE/"development_lock.json").read_bytes()),"cohorts":receipts})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    with threadpool_limits(limits=2): freeze(p.parse_args().cache)
