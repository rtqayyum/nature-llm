"""Construct each deployment's features using only prospective donor measurements."""
import math

import numpy as np
import pandas as pd

from common import sections_of
from episodes import WARMUP

DESIGNS=("reference","extra","placement")


def greedy(kernel,n):
    total=np.ones(kernel.shape[0])
    used=np.zeros(kernel.shape[1],bool)
    order=[]
    for _ in range(n):
        gain=np.log1p(kernel/total[:,None]).sum(axis=0)
        j=int(np.where(used,-np.inf,gain).argmax())
        order.append(j)
        used[j]=True
        total+=kernel[:,j]
    return np.asarray(order,dtype=int)


def geometry(tg,don):
    same=(tg.road.to_numpy()[:,None]==don.road.to_numpy()) & (tg.way.to_numpy()[:,None]==don.way.to_numpy())
    linear=abs((tg.band_km.to_numpy()+2.5)[:,None]-don.marker_km.to_numpy())
    aerial=np.hypot(tg.x.to_numpy()[:,None]-don.x.to_numpy(),tg.y.to_numpy()[:,None]-don.y.to_numpy())
    return np.where(same,np.maximum(linear,aerial),np.inf)


def calendar_columns(clock):
    dow=clock.dayofweek.to_numpy()
    quarter=clock.hour.to_numpy()*4+clock.minute.to_numpy()//15
    return np.column_stack([np.sin(2*np.pi*quarter/96),np.cos(2*np.pi*quarter/96),
                            np.sin(4*np.pi*quarter/96),np.cos(4*np.pi*quarter/96),
                            np.sin(2*np.pi*dow/7),np.cos(2*np.pi*dow/7),dow>=5]).astype(np.float32)


def donor_features(dist,don,relative,slots,calendar):
    # Series are local to donor positions. No target arrays are passed into this function.
    selected=np.flatnonzero(dist<=15)
    selected=selected[np.argsort(dist[selected],kind="stable")[:3]]
    columns=[calendar[:,j] for j in range(calendar.shape[1])]
    empty=np.full(len(slots),np.nan)
    for k in range(3):
        if k>=len(selected):
            columns.extend([empty]*8)
            continue
        j=selected[k]
        x=relative[j]
        latest=x[slots-1]
        lag4=x[slots-4]
        window=np.stack([x[slots-l] for l in range(1,9)])
        n=np.isfinite(window).sum(axis=0)
        mean=np.divide(np.nansum(window,axis=0),n,out=empty.copy(),where=n>0)
        minimum=np.min(np.where(np.isfinite(window[:4]),window[:4],np.inf),axis=0)
        minimum[~np.isfinite(minimum)]=np.nan
        columns.extend([np.full(len(slots),dist[j]),latest,x[slots-2],lag4,x[slots-8],mean,minimum,latest-lag4])
    if len(selected):
        weights=(1/(1+dist[selected]))[:,None]
        x=relative[selected][:,slots-1]
        total=(weights*np.isfinite(x)).sum(axis=0)
        average=np.divide(np.nansum(weights*x,axis=0),total,out=empty.copy(),where=total>0)
        columns.extend([average,np.isfinite(x).sum(axis=0)])
    else:
        columns.extend([empty,np.zeros(len(slots))])
    return np.column_stack(columns).astype(np.float32)


def build_inputs(sites,clock,speed,valid):
    sections=sections_of(sites)
    slots=np.arange(WARMUP,len(clock))
    cal=calendar_columns(clock[slots])
    blocks={design:[None]*len(sections) for design in DESIGNS}
    allocations=[]
    night=clock[:WARMUP].hour<6
    daytime=(clock[:WARMUP].hour>=6)&(clock[:WARMUP].hour<22)
    band_parity=(sites.band_km.to_numpy()//5)%2
    for parity in (0,1):
        target=sites[band_parity==parity]
        tg=sections[(sections.band_km//5)%2==parity]
        pool=sites[band_parity!=parity]
        ids=[]; refs=[]; priorities=[]
        for donor in pool.itertuples():
            same=target[(target.road==donor.road)&(target.way==donor.way)]
            if (np.hypot(same.x-donor.x,same.y-donor.y)<.35).any():
                continue
            old=speed[donor.Index,:WARMUP]
            ok=valid[donor.Index,:WARMUP]
            take=ok&night
            if take.sum()<48 or take.reshape(7,96).any(axis=1).sum()<4:
                continue
            ref=np.quantile(old[take],.85)
            if not 40<=ref<=150:
                continue
            day=daytime&ok
            share=(old[day]<.8*ref).mean() if day.any() else 0.
            ids.append(donor.Index);refs.append(ref);priorities.append(min(2.5,.5+10*share))
        donors=sites.loc[ids]
        distance=geometry(tg,donors)
        kernel=np.where(distance<=15,np.exp(-distance/4),0)
        n=len(donors)
        n1,n2=math.ceil(n/3),math.ceil(2*n/3)
        order=greedy(kernel,n2)
        choices={"reference":order[:n1],"extra":order,"placement":greedy(kernel*np.asarray(priorities),n1)}
        rel=np.divide(speed[ids],np.asarray(refs)[:,None],out=np.full((len(ids),len(clock)),np.nan),where=valid[ids])
        for design,pick in choices.items():
            allocated=donors.iloc[pick]
            for rank,r in enumerate(allocated.itertuples(),1):
                allocations.append({"region":sites.region.iloc[0],"hidden_parity":parity,"design":design,
                                    "candidate_sites":n,"rank":rank,"id":r.id,"road":r.road,"way":r.way,"section":r.section})
            for k,section_index in enumerate(tg.index):
                blocks[design][section_index]=donor_features(distance[k,pick],allocated,rel[pick],slots,cal)
    return {key:np.stack(values) for key,values in blocks.items()},pd.DataFrame(allocations)
