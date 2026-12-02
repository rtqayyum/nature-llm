"""Public Dutch road geometry, per-lane sensor definitions and observed values."""
import gzip
import hashlib
import io
import json
import math
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from lxml import etree as E

BOXES = {"A2": (4.96,52.09,5.065,52.215), "A12": (5.22,52.023,5.43,52.085)}
HOST = "https://opendata.ndw.nu/"
CONFIG = HOST+"snelheden_en_intensiteiten_configuratie_meetlocaties.xml.gz"
FLOW = HOST+"snelheden_en_intensiteiten_meetgegevens.xml.gz"
MESSAGES = HOST+"actueel_beeld.xml.gz"
MAP = "https://api.pdok.nl/rws/nationaal-wegenbestand-wegen/ogc/v1/collections/wegvakken/items"
TYPES = {"mainCarriageway":{"HR"}, "entrySlipRoad":{"OPR"}, "exitSlipRoad":{"AFR"}, "connectingCarriageway":{"VBR"}}


def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent":"UAEU motorway research"}), timeout=35) as res:
        data = res.read(64*1024**2+1)
    if len(data)>64*1024**2:
        raise ValueError("Unexpected response size")
    return data, {"url":url,"received":datetime.now(timezone.utc).isoformat(),"sha256":hashlib.sha256(data).hexdigest(),"bytes":len(data)}


def stamp(s):
    return datetime.fromisoformat(s.replace("Z","+00:00")).timestamp()


def stream(blob, tag):
    with gzip.GzipFile(fileobj=io.BytesIO(blob)) as f:
        for _,el in E.iterparse(f,events=["end"],tag="{*}"+tag,huge_tree=True):
            yield el
            el.clear()
            while el.getprevious() is not None:
                del el.getparent()[0]


def tag(n,key):
    return n.findtext(".//{*}"+key)


def project(pt, heading, edge):
    x,y=pt
    best=(float("inf"),0)
    offset=0.
    for (u,v),(w,z) in zip(edge["shape"],edge["shape"][1:]):
        dx=(w-u)*68150; dy=(z-v)*111250
        size=math.hypot(dx,dy)
        if size==0: continue
        px=(x-u)*68150; py=(y-v)*111250
        t=max(0,min(1,(px*dx+py*dy)/size**2))
        angle=math.degrees(math.atan2(dx,dy))
        if abs((heading-angle+180)%360-180)<=35:
            best=min(best,(math.hypot(px-t*dx,py-t*dy),offset+t*size))
        offset+=size
    return best


def within(x,y,b):
    return b[0]<=x<=b[2] and b[1]<=y<=b[3]


def closest(x,y,heading,edges,classes):
    candidates=[]
    for ident,e in edges.items():
        if e["class"] not in classes or not within(x,y,e["bbox"]): continue
        dist,along=project((x,y),heading,e)
        if dist<=45: candidates.append((dist,ident,along))
    candidates.sort()
    if not candidates or (len(candidates)>1 and candidates[1][0]-candidates[0][0]<5):
        return None
    d,k,m=candidates[0]
    return (k,round(m,1),round(d,1))


def roads(folder):
    edges={}; provenance=[]
    for road,bounds in BOXES.items():
        url=MAP+"?"+urllib.parse.urlencode({"bbox":",".join(map(str,bounds)),"limit":1000,"f":"json","wegnummer":road[1:].zfill(3)})
        while url:
            raw,receipt=fetch(url); provenance.append(receipt)
            data=json.loads(raw)
            for f in data["features"]:
                p=f["properties"]; ident=str(p["wvk_id"])
                if p["wegnummer"]!=road[1:].zfill(3) or p["bst_code"] not in {"HR","OPR","AFR","PST","VBR"}:continue
                shape=f["geometry"]["coordinates"]
                if len(shape)!=1 or p["rijrichtng"] not in {"H","T"}:continue
                line=shape[0]; a,b=str(p["jte_id_beg"]),str(p["jte_id_end"])
                if p["rijrichtng"]=="T": a,b=b,a; line=line[::-1]
                xs,ys=zip(*[(v[0],v[1]) for v in line])
                edges[ident]=dict(road=road,start=a,end=b,shape=line,length=p["st_lengthshape"],
                                  bbox=[min(xs)-.001,min(ys)-.001,max(xs)+.001,max(ys)+.001],**{"class":p["bst_code"]})
            url=next((v["href"] for v in data["links"] if v["rel"]=="next"),None)
    (folder/"roads.json").write_text(json.dumps(edges,separators=(",",":")))
    (folder/"map_sources.json").write_text(json.dumps(provenance,indent=2))
    return edges


def stations(blob,edges):
    keep={}
    for n in stream(blob,"measurementSite"):
        ident=n.get("id","")
        match=re.match(r"RWS01_MONIBAS_(002|012)",ident)
        if not match:continue
        if n.findtext(".//{*}measurementEquipmentTypeUsed//{*}value")!="lus":continue
        try: x=float(tag(n,"longitude"));y=float(tag(n,"latitude")); heading=float(tag(n,"bearing"))
        except (TypeError,ValueError): continue
        road="A"+str(int(match[1]))
        if not within(x,y,BOXES[road]):continue
        carriage=n.findtext(".//{*}carriageway/{*}carriageway")
        m=closest(x,y,heading,{k:e for k,e in edges.items() if e["road"]==road},TYPES.get(carriage,set()))
        if m is None:continue
        lanes=int(tag(n,"measurementSiteNumberOfLanes") or 0); idx={}
        for item in n.findall("{*}measurementSpecificCharacteristics"):
            typ=tag(item,"specificMeasurementValueType"); lane=tag(item,"laneNumber")
            if lane and typ in {"trafficFlow","trafficSpeed"} and tag(item,"vehicleType")=="anyVehicle" and tag(item,"period") in {"60","60.0"}:
                idx[item.get("index")]=[typ,int(lane)]
        if lanes<1 or sorted(v[1] for v in idx.values() if v[0]=="trafficFlow") != list(range(1,lanes+1)): continue
        keep[ident]=dict(edge=m[0],metres=m[1],offset=m[2],road=road,lanes=lanes,indices=idx,version=n.get("version"),lon=x,lat=y,bearing=heading)
    return keep


def values(blob,sites):
    rows=[]
    for n in stream(blob,"siteMeasurements"):
        ref=n.find("{*}measurementSiteReference")
        if ref is None:continue
        k=ref.get("id"); s=sites.get(k)
        if s is None or ref.get("version")!=s["version"]:continue
        measurements={}; t=n.findtext("{*}measurementTimeDefault/{*}timeValue")
        if not t:continue
        for p in n.findall("{*}physicalQuantity"):
            idx=s["indices"].get(p.get("index"))
            if not idx:continue
            is_flow=idx[0]=="trafficFlow"
            v=p.find(".//{*}"+("vehicleFlow" if is_flow else "averageVehicleSpeed"))
            if v is None or v.get("dataError")=="true" or v.get("numberOfIncompleteInputs","0")!="0":continue
            try: num=float(tag(v,"vehicleFlowRate" if is_flow else "speed"))
            except (TypeError,ValueError):continue
            if 0<=num<=(4500 if is_flow else 200): measurements[tuple(idx)]=num
        pairs=[(measurements.get(("trafficFlow",i)),measurements.get(("trafficSpeed",i))) for i in range(1,s["lanes"]+1)]
        if any(q is None for q,_ in pairs):continue
        q=sum(x[0] for x in pairs)
        v=round(sum(f*v for f,v in pairs if f and v is not None)/q,3) if q>0 and all(f==0 or (v is not None and v>0) for f,v in pairs) else None
        rows.append([k,int(stamp(t)//60),q,v])
    return rows
