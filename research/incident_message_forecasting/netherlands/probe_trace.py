"""Check the example against time-aligned NDW floating-car measurements (secondary only)."""
import csv
import gzip
import json
import math
import numpy as np
from network import ROOT, records, xy
from extract import ts, tag, iso

def trace():
    with (ROOT / "road_checked/traces.csv").open() as file:
        rows = [r for r in csv.DictReader(file) if r["rank"] == "0"]
    selected = next((r for r in rows if all(r["speed_" + str(i)] for i in (0, 15, 30, 45))),
                    rows[0] if rows else None)
    if selected is None:
        return []
    net = json.load(gzip.open(ROOT / "network.json.gz"))
    section = net["sections"][selected["section"]]
    shape = np.vstack([xy(net["links"][i]["coords"]) for i in section["links"]])
    shape = shape[np.r_[True, np.linalg.norm(np.diff(shape, axis=0), axis=1) > 0]]
    seg = np.diff(shape, axis=0)
    lengths = np.linalg.norm(seg, axis=1)
    chain = np.r_[0, np.cumsum(lengths)]
    total = chain[-1]
    def projection(point):
        frac = np.clip(np.einsum("ij,ij->i", point-shape[:-1], seg) / lengths**2, 0, 1)
        residual = np.linalg.norm(point-shape[:-1]-frac[:, None]*seg, axis=1)
        j = np.argmin(residual)
        return chain[j] + frac[j]*lengths[j], residual[j]
    links = {}
    prefix = "RWS08_" + section["road"][1:] + "_HR" + section["side"].upper() + "_"
    for n in records(next((ROOT / "raw/config").glob("*.gz")), "measurementSite"):
        key = n.get("id", "")
        line = tag(n, "posList")
        if not key.startswith(prefix) or not line:
            continue
        points = xy(np.fromstring(line, sep=" ").reshape(-1, 2))
        if (points.max(axis=0) < shape.min(axis=0)-65).any() or (points.min(axis=0) > shape.max(axis=0)+65).any():
            continue
        along, error = np.asarray([projection(point) for point in points]).T
        inside = (along > 1) & (along < total-1)
        if not inside.any() or max(error[inside]) > 55 or min(np.diff(along)) < -15 or along[-1]-along[0] < 50:
            continue
        links[key] = (along[0], along[-1], float(tag(n, "lengthAffected")), n.get("version"))
    confirmed = set()
    for n in records(next((ROOT / "raw/config_v2").glob("*.gz")), "measurementSiteRecord"):
        k = n.get("id")
        if k in links and abs(float(tag(n, "lengthAffected") or 0)-links[k][2]) <= 1:
            confirmed.add(k)
    ledger = ROOT / "analysed_receipts.jsonl"
    if not ledger.exists():
        ledger = ROOT / "receipts.jsonl"
    logs = [json.loads(line) for line in ledger.read_text().splitlines()]
    times = sorted((r for r in logs if r["feed"]=="time" and r.get("sha256")), key=lambda r:r["received"])
    output = []
    for offset in (-5, 0, 15, 30, 45):
        if not selected["speed_" + str(offset)]:
            continue
        minute = (math.floor if offset <= 0 else math.ceil)((ts(selected["issue"])+offset*60)/60)
        found = {}
        digests = set()
        for receipt in times:
            if not 0 <= ts(receipt["received"])-minute*60 <= 300:
                continue
            digest = receipt["sha256"]
            for n in records(ROOT / "raw/time" / (digest+".gz"), "siteMeasurements"):
                ref = n.find("{*}measurementSiteReference")
                if ref is None:
                    continue
                k = ref.get("id")
                if k not in confirmed or k in found or ref.get("version") != links[k][3]:
                    continue
                if int(ts(tag(n,"measurementTimeDefault"))//60) != minute:
                    continue
                v = n.find(".//{*}basicData/{*}travelTime")
                if v is None or v.get("dataError","false")=="true" or v.get("numberOfIncompleteInputs","0")!="0" or float(v.get("numberOfInputValuesUsed","0"))<1:
                    continue
                duration = float(tag(v,"duration") or 0)
                a,b,length,_ = links[k]
                if duration>0 and 1 <= length/duration*3.6 <= 180:
                    found[k]=(a,b,duration/length,k)
                    digests.add(digest)
            if len(found)==len(confirmed):
                break
        end=covered=travel=0
        used=[]
        for a,b,pace,k in sorted(found.values()):
            left=max(a,end)
            if b>left:
                covered+=b-left
                travel+=(b-left)*pace
                end=b
                used.append(k)
        output.append([selected["group"],selected["section"],offset,iso(minute*60),
                       selected["speed_"+str(offset)],round(covered/total,4),
                       round(3.6*covered/travel,3) if covered>=.9*total else "",
                       len(used),"|".join(used),"|".join(sorted(digests))])
    return output

if __name__=="__main__":
    with (ROOT/"probe_trace.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["group","section","offset_min","minute_utc","loop_kmh","probe_length_coverage",
                    "probe_kmh","n_probe_links","probe_links","source_sha256"])
        w.writerows(trace())
