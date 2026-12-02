"""Collect paired public measurements and versioned incident bulletins on two development corridors."""
import argparse
import concurrent.futures
import gzip
import hashlib
import io
import json
import os
import struct
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from sources import BOXES, CONFIG, FLOW, MESSAGES, closest, fetch, roads, stations, stream, tag, values, within


def location_codes(folder):
    path=folder/"VILD6.14.A.zip"
    if not path.exists():
        data,receipt=fetch("https://opendata.ndw.nu/VILD6.14.A.zip"); path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest()!="41e0bb9c71dc85f3e855df8976ade33a0d9619578990762240af242f78fb7f43":
        raise ValueError("VILD reference digest changed")
    with zipfile.ZipFile(path) as z: data=z.read("VILD6.14.A.dbf")
    n=struct.unpack_from("<I",data,4)[0]; hs,size=struct.unpack_from("<HH",data,8)
    fields=[(data[i:i+11].split(b'\0')[0].decode(),data[i+16]) for i in range(32,hs-1,32)]
    codes={}
    for i in range(n):
        pos=hs+i*size
        if data[pos:pos+1]==b"*":continue
        pos+=1;row={}
        for name,length in fields:
            if name in ("LOC_NR","ROADNUMBER"):row[name]=data[pos:pos+length].decode("latin1").strip()
            pos+=length
        codes[row["LOC_NR"]]=row["ROADNUMBER"].upper().replace(" ","")
    return codes


def messages(blob,edges,codes):
    rows=[]; ids=[]
    for situation in stream(blob,"situation"):
        group=situation.get("id"); ids.append(group)
        for n in situation.findall("{*}situationRecord"):
            kind=n.get("{http://www.w3.org/2001/XMLSchema-instance}type","").split(":")[-1]
            if kind not in ("Accident","VehicleObstruction"): continue
            point=n.find(".//{*}pointByCoordinates")
            if point is None: continue
            try:x=float(tag(point,"longitude"));y=float(tag(point,"latitude"));bearing=float(tag(point,"bearing"))
            except (TypeError,ValueError):continue
            if not any(within(x,y,b) for b in BOXES.values()):continue
            carriage=[e.text for e in n.findall(".//{*}carriageway") if (e.text or "").strip()]
            if carriage and "mainCarriageway" not in carriage:continue
            m=closest(x,y,bearing,edges,{"HR"})
            if m is None:continue
            loc=n.find(".//{*}alertCPoint"); official=""
            if loc is not None and tag(loc,"alertCLocationTableNumber")=="6.14" and tag(loc,"alertCLocationTableVersion")=="A":
                official=codes.get(tag(loc,"specificLocation"),"")
            rows.append(dict(group=group,record=n.get("id"),version=n.get("version"),kind=kind,edge=m[0],metres=m[1],
                             road=edges[m[0]]["road"],official=official,created=tag(n,"situationRecordCreationTime"),
                             issued=tag(n,"situationRecordVersionTime"),status=tag(n,"validityStatus"),end=tag(n,"overallEndTime")))
    return {"situations":ids,"rows":rows}


def setup(folder):
    folder.mkdir(exist_ok=True,parents=True)
    edge=roads(folder); blob,receipt=fetch(CONFIG); selected=stations(blob,edge)
    if not selected:raise ValueError("No sensors matched the current NWB map")
    (folder/"config_source.json").write_text(json.dumps(receipt,indent=2))
    (folder/"stations.json").write_text(json.dumps(selected,separators=(",",":")))
    return edge,selected,location_codes(folder)


def write_json(path,obj):
    pending=path.with_suffix(".part")
    pending.write_bytes(gzip.compress(json.dumps(obj,separators=(",",":")).encode(),compresslevel=3,mtime=0))
    pending.replace(path)


def run(folder,polls):
    if folder.exists() and list(folder.glob("sample-*.json.gz")):
        raise ValueError("A collection session needs a fresh directory")
    edges,sites,codes=setup(folder)
    print("Mapped",len(edges),"directed edges and",len(sites),"count stations",flush=True)
    start=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(2) as ex:
        for i in range(polls):
            time.sleep(max(0,start+i*60-time.monotonic()))
            batch={}
            jobs={name:ex.submit(fetch,url) for name,url in [("flow",FLOW),("messages",MESSAGES)]}
            for name,f in jobs.items():
                try:
                    blob,receipt=f.result()
                    publication=next(stream(blob,"publicationTime")).text
                    content=values(blob,sites) if name=="flow" else messages(blob,edges,codes)
                    batch[name]=dict(**receipt,publication=publication,data=content)
                except Exception as err:
                    batch[name]=dict(error=str(err),attempt_utc=datetime.now(timezone.utc).isoformat())
            write_json(folder/("sample-%05d.json.gz"%i),batch)
            if i%10==0:print(i,{k:(v.get("publication") or v.get("error")) for k,v in batch.items()},flush=True)
    receipts={"flow":set(),"messages":set()}
    for p in sorted(folder.glob("sample-*.json.gz")):
        sample=json.loads(gzip.decompress(p.read_bytes()))
        for feed in receipts:
            if "data" in sample[feed]:receipts[feed].add(sample[feed]["sha256"])
    if not all(receipts.values()):raise RuntimeError("Missing flow or message evidence")
    (folder/"finished.json").write_text(json.dumps({"polls":polls,"distinct_publications":{k:len(v) for k,v in receipts.items()}},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("directory",type=Path);p.add_argument("--polls",type=int,default=151)
    args=p.parse_args();run(args.directory,args.polls)
