"""Link only as-released works versions to the independent motorway inventory."""
import argparse
import gzip
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree
from scipy.spatial.distance import cdist

from data import CENTRES, HERE, RECORDS, S2, sha, with_grid

GZIP = {"method":"gzip","mtime":0}
OLD = {"kent": ("april","may"), "sheffield": ("april","may"),
       "leicester": ("march","april"), "preston": ("march","april")}
DIR = {"clockwise":"clockwise","anticlockwise":"anticlockwise","northbound":"northbound",
       "southbound":"southbound","eastbound":"eastbound","westbound":"westbound"}
PATTERNS = {"clockwise": r"\bclockwise\b|\bc[ /-]?w\b", "anticlockwise": r"\banti[ -]?clockwise\b|\ba[ /-]?c[ /-]?w\b",
            **{a+"bound": rf"\b{a}[ -]?bound\b|\b{a[0]}[ /-]?b\b" for a in ("north","south","east","west")}}


def directions(text):
    text = re.sub(r"anti[ -]+clockwise","anticlockwise",text.lower())
    return {name for name, pattern in PATTERNS.items() if re.search(pattern,text)}


def rule_applies(text, way):
    val = text.lower()
    before = re.split(r"\bdiversion(?: route)?\s*[:=]|\bdiversion (?:via|is via|route via)",val)[0]
    ds = directions(before)
    both = re.search(r"\bboth (?:carriageways|directions)\b",before)
    if ds and way not in ds and not both:
        return 0.
    ramp = re.search(r"\b(?:slip ?roads?|slips?|on[ -]?slip|off[ -]?slip|hard shoulder|lay[ -]?by|roundabout|link road)\b",before)
    main = re.search(r"\b(?:main (?:line|carriageway)|mainline|full carriageway|running lanes?|lane[s ]*\d|carriageway clos(?:ure|ed))\b",before)
    if ramp and not main:
        return 0.
    return 1.


def night_restriction(text):
    """Explicit overnight wording gates long multi-day notices. Short scheduled intervals retain their native times."""
    return bool(re.search(r"\bover[ -]?night\b|\bnight(?:ly|s|time| time)\b", text, re.I))


def clean_text(text):
    return " ".join(html.unescape(text or "").split())


def make_links(cache, site_cache):
    oldsites = []
    spatial = pd.read_csv(RECORDS / "inventory.csv")
    catalog = json.loads((site_cache / "uk-sites.json").read_text())
    for area in OLD:
        folder = S2 / "timing" if area in ("leicester","preston") else S2
        site = with_grid(pd.read_csv(folder / "sources" / f"{area}_inventory.csv"), catalog)
        site["region"] = area
        oldsites.append(site)
    locations = pd.concat([spatial, *oldsites], ignore_index=True)
    by_road = {}
    for road, rows in locations.groupby("road"):
        by_road[road] = [(area,section,g[["easting","northing"]].to_numpy(),g.direction.mode().iloc[0])
                         for (area,section),g in rows.groupby(["region","section"])]
    matches, texts, audits = [], {}, []
    receipts = pd.read_csv(RECORDS / "weekly_snapshots.csv")
    for s in receipts.itertuples():
        raw = gzip.decompress((cache/"weekly"/s.file).read_bytes())
        assert sha(raw) == s.sha256
        root = etree.fromstring(raw)
        records = root.findall(".//{*}HE_PLANNED_WORKS")
        count = 0
        for entry in records:
            meta = entry.attrib
            roads = sorted({el.get("ROAD_NUMBER","").upper().strip() for el in entry.findall(".//{*}ROAD")})
            common = by_road.keys() & set(roads)
            if not common:
                continue
            xy = [(float(o.get("CENTRE_EASTING")),float(o.get("CENTRE_NORTHING")))
                  for o in entry.findall(".//{*}EASTNORTH") if o.get("CENTRE_EASTING") and o.get("CENTRE_NORTHING")]
            if not xy:
                continue
            text = clean_text(meta.get("DESCRIPTION"))
            text_id = sha(text.encode())
            version = sha(etree.tostring(entry))
            for road in sorted(common):
                for area, section, detectors, way in by_road[road]:
                    distance = float(np.min(cdist(xy,detectors)))
                    if distance > 3000:
                        continue
                    if way not in DIR:
                        raise ValueError((road,way))
                    texts[text_id] = text
                    delay = meta.get("EXPDEL","")
                    weight = 1. if any(v in delay.lower() for v in ("severe","over 30","more than 30")) else .7 if "moderate" in delay.lower() else .4 if "slight" in delay.lower() else .5
                    matches.append(dict(snapshot=s.date,area=area,section=section,road=road,direction=way,
                                        ref=meta.get("NEW_EVENT_NUMBER",""),start=meta.get("SDATE",""),
                                        end=meta.get("EDATE",""),published=meta.get("PUBLISHED_DATE",""),
                                        status=meta.get("STATUS",""),delay=delay,kind=meta.get("CLOSURE_TYPE",""),
                                        distance_m=round(distance,2),version=version,text_id=text_id,
                                        weight=weight,rule=rule_applies(text,way),night=night_restriction(text)))
                    count += 1
        audits.append(dict(snapshot=s.date,source_entries=len(records),matched_section_rows=count))
    frame = pd.DataFrame(matches).drop_duplicates().sort_values(["snapshot","area","section","ref","version"])
    frame.to_csv(RECORDS / "linked_versions.csv.gz", index=False,compression=GZIP)
    pd.DataFrame(sorted(texts.items()),columns=["text_id","description"]).to_csv(RECORDS/"descriptions.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(audits).to_csv(RECORDS/"source_counts.csv",index=False)
    print("Linked section-versions",len(frame),"unique works",frame.ref.nunique(),"descriptions",len(texts),flush=True)
    print(frame.groupby("area").ref.nunique().to_string(),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("site_cache",type=Path)
    a=p.parse_args()
    make_links(a.cache,a.site_cache)
