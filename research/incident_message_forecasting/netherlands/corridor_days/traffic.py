"""Run lane-level SUMO traffic on the two NWB networks using measured entrance flows."""
import csv
import gzip
import json
import math
import random
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from sources import stamp


def rows(path, records):
    if records:
        with path.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)


def xml(path, root):
    ET.ElementTree(root).write(path,encoding="utf-8",xml_declaration=True)


def observed(folder):
    series=defaultdict(dict); messages=[]; seen_flow=set(); last_msg=""
    for name in sorted(folder.glob("sample-*.json.gz")):
        with gzip.open(name,"rt") as f: item=json.load(f)
        f=item.get("flow",{})
        if "data" in f and f["sha256"] not in seen_flow:
            seen_flow.add(f["sha256"])
            receipt=stamp(f["received"]); published=stamp(f["publication"])
            if not -5<=receipt-published<=600:continue
            for site,t,q,v in f["data"]:
                if -5<=published-t*60<=720:series[t].setdefault(site,(q,v))
        m=item.get("messages",{})
        if "data" in m and -5<=stamp(m["received"])-stamp(m["publication"])<=180 and m["publication"]>last_msg:
            messages.append(m);last_msg=m["publication"]
    return series,messages


def count_sites(by_edge,edges,node_out,node_in,source,point_limit=3500):
    edge=source; walked=0;visited=set()
    while edge not in visited and walked<=point_limit:
        visited.add(edge)
        for pos,site in sorted(by_edge.get(edge,[])):
            if walked+pos<=point_limit:return site
        walked+=edges[edge]["length"]; n=edges[edge]["end"]
        if len(node_out[n])!=1 or len(node_in[n])!=1:break
        edge=node_out[n][0]
    return None


def network(folder, all_edges, sites, road):
    edges={k:v for k,v in all_edges.items() if v["road"]==road}
    point={}; incoming=defaultdict(list); outgoing=defaultdict(list); by_edge=defaultdict(list)
    for k,s in sites.items():
        if s["edge"] in edges:by_edge[s["edge"]].append((s["metres"],k))
    for k,e in edges.items():
        point[e["start"]]=e["shape"][0];point[e["end"]]=e["shape"][-1]
        outgoing[e["start"]].append(k);incoming[e["end"]].append(k)
    def coords(pt):return "%.2f,%.2f"%((pt[0]-4.9)*68150,(pt[1]-52)*111250)
    nodes=ET.Element("nodes");links=ET.Element("edges")
    for k,p in point.items():
        x,y=coords(p).split(",");ET.SubElement(nodes,"node",id=k,x=x,y=y,type="priority")
    for k,e in edges.items():
        observed_lanes=[sites[i]["lanes"] for _,i in by_edge[k]]
        lanes=int(median(observed_lanes)) if observed_lanes else (2 if e["class"]=="HR" else 1)
        ET.SubElement(links,"edge",attrib={"id":k,"from":e["start"],"to":e["end"],"numLanes":str(lanes),
            "speed":"30.56" if e["class"]=="HR" else "19.44","priority":"3" if e["class"]=="HR" else "1",
            "shape":" ".join(coords(p) for p in e["shape"]),"length":str(max(1,e["length"]))})
    xml(folder/"nodes.xml",nodes);xml(folder/"edges.xml",links)
    with (folder/"netconvert.log").open("w") as log:
        subprocess.run(["netconvert","-n","nodes.xml","-e","edges.xml","-o","net.xml","--no-turnarounds","true"],
                       cwd=folder,stdout=log,stderr=subprocess.STDOUT,check=True)
    # Use legal connections constructed by netconvert, including lane continuity.
    net=ET.parse(folder/"net.xml"); successors=defaultdict(set)
    for link in net.findall("connection"):
        a,b=link.get("from"),link.get("to")
        if a in edges and b in edges:successors[a].add(b)
    origins={k:count_sites(by_edge,edges,outgoing,incoming,k) for k,e in edges.items() if not incoming[e["start"]]}
    return edges,by_edge,successors,origins


def route_paths(source,successors):
    paths=[]
    def walk(path):
        nxt=successors[path[-1]]
        if not nxt: paths.append(path);return
        for k in sorted(nxt):
            if k not in path:walk(path+[k])
    walk([source])
    return paths


def draw_path(paths,edges,rng,exit_share):
    # Condition on paths reaching the model boundary. At a fork favour mainline continuation.
    i=1; options=paths
    while len(options)>1:
        nxt=sorted({p[i] for p in options})
        main=[k for k in nxt if edges[k]["class"]=="HR"]
        other=[k for k in nxt if k not in main]
        group=(other if rng.random()<exit_share else main) if main and other else nxt
        selected=rng.choice(group);options=[p for p in options if p[i]==selected];i+=1
    return options[0]


def route_incidence(paths, edges, turn):
    # Expected edge use by one entering vehicle, under the same split model used for route draws.
    weights=[(p,1.) for p in paths]
    for i in range(1,max(map(len,paths))):
        branches=defaultdict(set)
        for p,_ in weights:
            if i<len(p):branches[tuple(p[:i])].add(p[i])
        revised=[]
        for p,weight in weights:
            if i<len(p):
                opts=branches[tuple(p[:i])];main={k for k in opts if edges[k]["class"]=="HR"}
                other=opts-main
                if main and other:weight*=((1-turn)/len(main) if p[i] in main else turn/len(other))
                else:weight/=len(opts)
            revised.append((p,weight))
        weights=revised
    assert abs(sum(w for _,w in weights)-1)<1e-8
    counts=Counter()
    for path,w in weights:
        for k in path:counts[k]+=w
    return counts


def infer_demand(paths,edges,by_edge,series,times,exit_share):
    import numpy as np
    from scipy.optimize import nnls
    origins=sorted(paths)
    observed_edges=sorted((k for k in by_edge if by_edge[k]),key=int)
    held={k for k in observed_edges if edges[k]["class"]=="HR"} 
    targets=set(sorted(held,key=int)[::3])
    fit=[k for k in observed_edges if k not in targets]
    inc=[route_incidence(paths[s],edges,exit_share) for s in origins]
    mat=np.array([[r[k] for r in inc] for k in fit],dtype=float)
    out={};rank=0; count=0; supported=set()
    for start in range(0,len(times),5):
        chunk=times[start:start+5];active=[];q=[]
        for j,k in enumerate(fit):
            # Multiple longitudinal detectors on one edge measure the same stream.
            obs=[median([series[t][site][0] for _,site in by_edge[k] if site in series[t]])
                 for t in chunk if any(site in series[t] for _,site in by_edge[k])]
            if obs and mat[j].any():active.append(j);q.append(median(obs))
        x=np.zeros(len(origins))
        if active:
            A=mat[active];rank+=np.linalg.matrix_rank(A);count+=1
            supported.update(origins[i] for i in np.flatnonzero(A.sum(axis=0)))
            # Small ridge chooses a stable split among indistinguishable boundary flows.
            x,_=nnls(np.vstack([A,.10*np.eye(len(origins))]), np.r_[q,np.zeros(len(origins))])
        for t in chunk:out[t]=dict(zip(origins,x))
    return out,targets,dict(demand_fitted_bins=count,mean_observation_rank=rank/max(count,1),
                            supported_origins=len(supported),demand_fit_edges=len(fit))


def incident_intervals(messages,road,edges,begin,end):
    # Only use verified positions and observed state transitions. An item that leaves a full
    # publication stops constraining the network. Its physical clearance time is unknown.
    active={}; periods=[]; last=None
    def close(key,t):
        a,start=active.pop(key)
        if t>start:periods.append((a,start,t))
    for m in messages:
        t=stamp(m["received"])
        if t>=end:break
        if last is not None and t-last>180:
            for key in list(active):close(key,min(end,last+60))
        states={r["group"]:r for r in m["data"]["rows"] if r["road"]==road and r["official"]==road
                and r["edge"] in edges and r["status"]!="suspended" and not (r["end"] and stamp(r["end"])<=t)}
        for key,(edge,_) in list(active.items()):
            if key not in states or states[key]["edge"]!=edge:close(key,t)
        for key,r in states.items():
            if key not in active:active[key]=(r["edge"],max(t,begin))
        last=t
    for key in list(active):close(key,min(end,last+60))
    return periods


def contiguous_runs(series,sites):
    times=sorted(t for t,n in series.items() if any(i in sites for i in n))
    spans=[]
    for t in times:
        if not spans or t!=spans[-1][-1]+1:spans.append([])
        spans[-1].append(t)
    return spans


def duration(values):
    spells=[]
    for minute,v in values.items():
        if v>50 or values.get(minute-1,0)<=50:continue
        end=minute+1
        while end in values and values[end]<=50:end+=1
        if end-minute>=3 and values.get(end,0)>50:spells.append(end-minute)
    return spells


def starts(values):
    events=[]; last=-10000
    for t in sorted(values):
        if t-last<60:continue
        a=[values.get(m) for m in range(t-10,t+3)]
        if None not in a and max(a[:10])>=70 and a[9]>50 and max(a[10:])<=50:
            events.append(t);last=t
    return events


def propagation(traces,edges,eligible):
    # Unique upstream follower in the next 1–45 min on immediately connected mainline edges.
    head=defaultdict(list)
    for k in eligible:head[edges[k]["start"]].append(k)
    event={k:starts(traces[k]) for k in eligible}; lags=[];used=set()
    for up in sorted(eligible):
        if edges[up]["class"]!="HR":continue
        for down in head[edges[up]["end"]]:
            if edges[down]["class"]!="HR":continue
            for t in event[down]:
                options=[x for x in event[up] if 1<=x-t<=45 and (up,x) not in used]
                if len(options)==1:lags.append(options[0]-t);used.add((up,options[0]))
    return lags


def simulate(folder,session,road,series,messages,times,seed,exit_share,tau,obstruction_speed,warmup=30):
    folder.mkdir(parents=True,exist_ok=True)
    all_edges=json.loads((session/"roads.json").read_text());sites=json.loads((session/"stations.json").read_text())
    edges,by_edge,succ,origins=network(folder,all_edges,sites,road)
    route=ET.Element("routes");ET.SubElement(route,"vType",id="car",tau=str(tau),speedDev="0.08",carFollowModel="Krauss")
    rng=random.Random(seed); first=times[0];begin=first*60;stop=(times[-1]+1)*60
    counts=Counter();sites_used={s for s in origins.values() if s}
    paths={k:p for k in origins if (p:=route_paths(k,succ))}
    demand,target,fit_stats=infer_demand(paths,edges,by_edge,series,times,exit_share)
    for t in times:
        veh=[]
        for edge,options in sorted(paths.items()):
            site=origins[edge];v=series[t].get(site)
            if v is not None:counts["valid_source_minutes"]+=1
            whole,frac=divmod(demand[t][edge]/60,1)
            for j in range(int(whole)+(rng.random()<frac)):
                p=draw_path(options,edges,rng,exit_share);veh.append(((t-first)*60+rng.random()*60,p))
        for at,path in sorted(veh):
            car=ET.SubElement(route,"vehicle",id="v"+str(counts["vehicles"]),type="car",depart="%.3f"%at,departLane="best",departSpeed="max")
            ET.SubElement(car,"route",edges=" ".join(path));counts["vehicles"]+=1
    xml(folder/"routes.xml",route);extra=ET.Element("additional")
    ET.SubElement(extra,"edgeData",id="speed",file="edge-means.xml",period="60",excludeEmpty="true")
    block=incident_intervals(messages,road,edges,begin,stop)
    intervals=defaultdict(list)
    for k,a,b in block:intervals[k].append((max(0,int(a-begin)),min(stop-begin,int(b-begin))))
    for k,iv in intervals.items():
        combined=[]
        for a,b in sorted(iv):
            if b<=a:continue
            if combined and a<=combined[-1][1]:combined[-1][1]=max(combined[-1][1],b)
            else:combined.append([a,b])
        if not combined:continue
        lanes=next(e.get("numLanes") for e in ET.parse(folder/"edges.xml").getroot() if e.get("id")==k)
        sign=ET.SubElement(extra,"variableSpeedSign",id="obs"+k,lanes=" ".join(k+"_"+str(i) for i in range(int(lanes))))
        for a,b in combined:
            ET.SubElement(sign,"step",time=str(a),speed=str(obstruction_speed/3.6))
            ET.SubElement(sign,"step",time=str(b),speed="-1")
    xml(folder/"extra.xml",extra)
    with (folder/"sumo.log").open("w") as log:
        subprocess.run(["sumo","-n","net.xml","-r","routes.xml","-a","extra.xml","--end",str(stop-begin),"--seed",str(seed),
                        "--no-step-log","true","--time-to-teleport","-1","--statistic-output","statistics.xml"],
                       cwd=folder,stdout=log,stderr=subprocess.STDOUT,check=True)
    sim=defaultdict(dict);obs=defaultdict(dict)
    for k,entries in by_edge.items():
        if k not in target:continue
        interior={s for _,s in entries}
        for t in times[warmup:]:
            vs=[series[t][s][1] for s in interior if s in series[t] and series[t][s][1] is not None]
            if vs:obs[k][t]=median(vs)
    for _,interval in ET.iterparse(folder/"edge-means.xml",events=["end"]):
        if interval.tag!="interval":continue
        t=first+int(float(interval.get("begin")))//60
        for e in interval.findall("edge"):
            k=e.get("id")
            if k in target and t in obs[k] and e.get("speed"):sim[k][t]=float(e.get("speed"))*3.6
        interval.clear()
    paired={k:{t:obs[k][t] for t in sim[k]} for k in target}
    pairs=[(v,sim[k][t]) for k in target for t,v in paired[k].items()]
    od=[x for k in target for x in duration(paired[k])];sd=[x for k in target for x in duration(sim[k])]
    ol=propagation(paired,edges,target); sl=propagation(sim,edges,target)
    stats=ET.parse(folder/"statistics.xml").getroot().find("vehicles")
    return dict(road=road,utc_start_min=first,minutes=len(times),edges=len(edges),boundaries=len(origins),
                counted_boundaries=len(sites_used),source_minute_coverage=counts["valid_source_minutes"]/(len(times)*max(len(origins),1)),
                vehicles=counts["vehicles"],inserted=int(stats.get("inserted","0")),waiting_to_enter=int(stats.get("waiting","0")),
                incident_periods=len(block),overlapping_period_pairs=sum(max(a,c)<min(b,d) for i,(_,a,b) in enumerate(block) for _,c,d in block[:i]),
                field_target_minutes=sum(map(len,obs.values())),paired_minutes=len(pairs),abs_error_sum=sum(abs(a-b) for a,b in pairs),
                obs_low=sum(a<=50 for a,b in pairs),sim_low=sum(b<=50 for a,b in pairs),obs_spell_n=len(od),sim_spell_n=len(sd),
                obs_spell_sum=sum(od),sim_spell_sum=sum(sd),obs_lag_n=len(ol),sim_lag_n=len(sl),obs_lag_sum=sum(ol),sim_lag_sum=sum(sl),
                seed=seed,exit_share=exit_share,tau=tau,obstruction_speed=obstruction_speed,**fit_stats)
