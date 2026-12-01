"""Commission local models, compare numerical analogues and add an optional Qwen residual."""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cohorts import FOLLOW, HERE, arrays, commission_arrays, sha
from predictors import apply_profile, commissioning, make_packet, predict as old_predict

CLASSICAL = ["persistence","schedule","logistic","boosted","categorical_logistic","prior_combination"]
VARIANTS = {f"analog_{k}_{tag}":(k,weight) for k in (24,72) for tag,weight in (("low",.5),("high",1.5))}


def logits(a):
    return logit(np.clip(a,.0001,.9999))


def time_keys(clock):
    return np.asarray(clock.dayofweek),np.asarray(clock.hour*4+clock.minute//15)


def lookup(profile, clock):
    day,q=time_keys(clock)
    return profile[0][:,day,q],np.broadcast_to(profile[1][day,q],(len(profile[0]),len(clock)))


def fit_profile(cases, clock, held=None):
    n = len(clock)
    take = np.ones(n,bool)
    if held is not None:
        take[max(0,held*96-3):min(n,(held+1)*96+3)] = False
    day,q=time_keys(clock)
    key=day*96+q
    dens,nums=[],[]
    for case in cases:
        mask=take & case["mask"]
        dens.append(np.bincount(key[mask],minlength=672).reshape(7,96))
        nums.append(np.bincount(key[mask & case["y"]],minlength=672).reshape(7,96))
    den,num=[gaussian_filter1d(np.asarray(a,dtype=float),sigma=2.,axis=2,mode="wrap") for a in (dens,nums)]
    ds=np.arange(7)
    weights=np.where((ds[:,None]<5)==(ds<5),1.,.05)+.5*np.eye(7)
    den,num=[np.einsum("ij,sjq->siq",weights,a) for a in (den,num)]
    prev=(np.sum(nums)+1)/(np.sum(dens)+2)
    bg=(num.sum(0)+20*prev)/(den.sum(0)+20)
    return (num+5*bg)/(den+5),bg


def sensor(p):
    x=p["pressure"]
    offset=p["features"]["reference"].shape[2]
    z=x[...,offset:]
    return z[...,21],z[...,27],z[...,22]


def bins(p, prior):
    v,d,q=sensor(p)
    ip=np.digitize(prior,[.02,.08,.18])
    iv=np.where(~np.isfinite(v),0,np.where(v>.85,1,np.where(v>=.60,2,3)))
    it=np.where(~np.isfinite(d),0,1+np.digitize(d,[-.06,.06]))
    iq=np.where(~np.isfinite(q),0,1+np.digitize(q,[.65,1.15]))
    return ip,iv,np.where(iv==0,0,it),np.where(iv==0,0,iq)


def xmatrix(p, prior, bg, kind):
    if kind=="categorical_logistic":
        return np.concatenate([np.eye(4,dtype=np.float32)[idx] for idx in bins(p,prior)],axis=2)
    x=p["pressure"]
    n,t=prior.shape
    onehot=np.broadcast_to(np.eye(n,dtype=np.float32)[:,None,:],(n,t,n))
    return np.concatenate([x,logits(prior)[...,None],logits(bg)[...,None],onehot],axis=2).astype(np.float32)


def kernel_data(p,weight):
    day,q=time_keys(p["clock"])
    t=2*np.pi*q/96
    nt=2*np.pi*day/7
    calendar=np.stack([3*np.sin(t),3*np.cos(t),2.5*(day>=5),.5*np.sin(nt),.5*np.cos(nt)],axis=1)
    v,d,f=sensor(p)
    signals=np.stack([(np.clip(v,.2,1.6)-1)/.18, np.clip(d,-.6,.6)/.10,
                      (np.clip(f,0,2.5)-.8)/.45],axis=2)
    flags=np.isfinite(signals)
    z=weight*np.concatenate([np.nan_to_num(signals),flags],axis=2)
    return np.concatenate([np.broadcast_to(calendar,(len(v),*calendar.shape)),z],axis=2)


def analogues(history, packet, prior):
    result={}
    v,_,_=sensor(packet)
    for tag,weight in (("low",.5),("high",1.5)):
        train,test=kernel_data(history,weight),kernel_data(packet,weight)
        answers={k:prior.copy() for k in (24,72)}
        for i,c in enumerate(history["cases"]):
            take=c["mask"]
            if not take.any():
                continue
            labels=c["y"][take].astype(float)
            tree=cKDTree(train[i,take])
            dist,idx=tree.query(test[i],k=list(range(1,min(72,len(labels))+1)),workers=1)
            weights=np.exp(-.5*dist**2)
            for k,arr in answers.items():
                w=weights[:,:k]
                est=(np.sum(w*labels[idx[:,:k]],axis=1)+6*prior[i])/(w.sum(axis=1)+6)
                arr[i]=np.where(np.isfinite(v[i]),est,prior[i])
        for k,arr in answers.items():
            result[f"analog_{k}_{tag}"]=arr.astype(np.float32)
    return result


def prepare_area(cache, area):
    data=commission_arrays(cache,area)
    p=make_packet(data,truth=True)
    c=p["clock"]
    profile=fit_profile(p["cases"],c)
    old_profile=commissioning(data)
    for x,y in zip(profile,old_profile):
        np.testing.assert_allclose(x,y,rtol=0,atol=1.e-12)
    pri,bg=[np.empty((len(p["cases"]),len(c))) for _ in range(2)]
    for day in range(14):
        sl=slice(day*96,(day+1)*96)
        pri[:,sl],bg[:,sl]=lookup(fit_profile(p["cases"],c,day),c[sl])
    masks=np.stack([a["mask"] for a in p["cases"]])
    y=np.stack([a["y"] for a in p["cases"]])[masks]
    models={}
    for arm in ("logistic","boosted","categorical_logistic"):
        if not len(y) or np.unique(y).size<2:
            models[arm]=float((y.sum()+1)/(len(y)+2))
            continue
        x=xmatrix(p,pri,bg,arm)[masks]
        if arm=="boosted":
            model=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=9,min_samples_leaf=50,
                      learning_rate=.07,l2_regularization=7.,early_stopping=False,random_state=1201)
        else:
            model=make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
                                StandardScaler(),LogisticRegression(C=.1,max_iter=400,random_state=1201))
        models[arm]=model.fit(x,y)
    return p,profile,models


def qwen_evidence(p,pri):
    table=pd.read_csv(HERE/"qwen_state_scores.csv")
    grid=np.full((4,4,4,4),np.nan)
    grid[tuple(table[c] for c in ["prior","speed","trend","flow"])]=table.log_odds
    ib=bins(p,pri)
    raw=grid[ib]
    assert np.isfinite(raw).all()
    return raw,np.clip(raw-grid[ib[0],0,0,0],-2,2)


def regional_scores(cache,key,commissioned,truth=False):
    hist,profile,models=commissioned
    p=make_packet(arrays(cache,key),truth=truth)
    pri,bg=lookup(profile,p["clock"])
    v,_,_=sensor(p)
    scores={"schedule":pri.astype(np.float32),"persistence":np.nan_to_num(np.clip(1-v,0,1)).astype(np.float32)}
    path=cache/"warning_models"/"pressure.joblib"
    old_lock=json.loads((FOLLOW/"development_lock.json").read_text())
    assert sha(path.read_bytes())==old_lock["models"]["pressure"]
    old_live=old_predict(joblib.load(path),p,"pressure")
    scores["prior_combination"]=apply_profile(profile,p["clock"],old_live)["combined_two"]
    for arm,model in models.items():
        x=xmatrix(p,pri,bg,arm)
        scores[arm]=(np.full(pri.shape,model) if isinstance(model,float) else
                     model.predict_proba(x.reshape(-1,x.shape[-1]))[:,1].reshape(pri.shape)).astype(np.float32)
    scores.update(analogues(hist,p,pri))
    raw,residual=qwen_evidence(p,pri)
    scores["qwen"]=expit(raw).astype(np.float32)
    for arm in VARIANTS:
        for tag,weight in (("half",.5),("full",1.)):
            scores[arm+"_qwen_"+tag]=expit(logits(scores[arm])+weight*residual).astype(np.float32)
    assert all(np.isfinite(x).all() and x.shape==pri.shape for x in scores.values())
    return p,scores
