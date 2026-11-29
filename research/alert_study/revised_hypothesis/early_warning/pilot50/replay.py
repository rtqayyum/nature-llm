"""Replay time-stamped train stop lists against precommitted notice readings."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from google.transit import gtfs_realtime_pb2 as gtfs
from extract_captures import FEEDS
from select_sample import HERE, NY


def read_csv(name):
    with (HERE/name).open() as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows, fields=None):
    data = io.StringIO(newline="")
    writer = csv.DictWriter(data, fieldnames=fields or list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    raw=data.getvalue().encode()
    path.write_bytes(gzip.compress(raw,mtime=0) if path.suffix == ".gz" else raw)


def member_time(name):
    return datetime.strptime(name.split("_")[2], "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=timezone.utc)


def stopping_signature(trip, left, right, directions, markers, cutoff):
    visits = trip.stop_time_update
    starts = [n for n,x in enumerate(visits) if x.stop_id[:-1] in left]
    ends = [n for n,x in enumerate(visits) if x.stop_id[:-1] in right]
    if len(starts)!=1 or len(ends)!=1 or starts[0]>=ends[0]:
        return None
    start, end = starts[0], ends[0]
    suffix = visits[start].stop_id[-1]
    if suffix+visits[end].stop_id[-1] not in directions:
        return None
    seen, hit = set(), []
    previous_time = cutoff
    for n in range(start,end+1):
        visit = visits[n]
        if visit.schedule_relationship == gtfs.TripUpdate.StopTimeUpdate.SKIPPED:
            if n in (start,end):
                return None
            continue
        if visit.schedule_relationship != gtfs.TripUpdate.StopTimeUpdate.SCHEDULED:
            return None
        times = [getattr(visit,key).time for key in ("arrival","departure")
                 if visit.HasField(key) and getattr(visit,key).HasField("time")]
        if (not times or min(times) <= cutoff or min(times) < previous_time or
                visit.stop_id in seen or not visit.stop_id.endswith(suffix)):
            return None
        previous_time = min(times)
        seen.add(visit.stop_id)
        station = visit.stop_id[:-1]
        if station in markers:
            hit.append(station)
    if hit != [station for station in markers if station in hit]:
        return None
    return frozenset(hit)


def examine(payload, capture, allowed, scope):
    feed = gtfs.FeedMessage.FromString(payload)
    if not feed.IsInitialized() or not feed.header.HasField("timestamp"):
        return None, False, {}
    producer = datetime.fromtimestamp(feed.header.timestamp, timezone.utc)
    fresh = 0 <= (capture-producer).total_seconds() <= 120
    trains, duplicate = {}, set()
    if fresh and scope:
        for entity in feed.entity:
            if entity.is_deleted or not entity.HasField("trip_update"):
                continue
            update=entity.trip_update
            vehicle=update.trip
            if vehicle.route_id not in allowed or not vehicle.trip_id:
                continue
            if vehicle.schedule_relationship not in (gtfs.TripDescriptor.SCHEDULED,
                                                      gtfs.TripDescriptor.ADDED,gtfs.TripDescriptor.UNSCHEDULED):
                continue
            key = (vehicle.route_id,vehicle.trip_id,vehicle.start_date,vehicle.start_time)
            signature=stopping_signature(update,*scope,capture.timestamp())
            if signature is not None:
                if key in trains:
                    duplicate.add(key)
                trains[key]=signature
    for key in duplicate:
        del trains[key]
    return producer, fresh, trains


def replay_case(row, reading, geometry, archive, minute_members):
    event=row["event_id"]
    minute=datetime.fromisoformat(row["revision_utc"])
    routes=set(reading["affected_routes"].split() or row["routes"].split(" | "))
    feeds=sorted({FEEDS[r] for r in routes})
    markers=reading["interior_markers"].split()
    scope=None
    if geometry and geometry["anchor_suffix_pairs"]:
        scope=(set(reading["upstream_stations"].split()), set(reading["downstream_stations"].split()),
               set(geometry["anchor_suffix_pairs"].split()), markers)
    wanted=frozenset(markers) if reading["action"]=="local" else frozenset()
    captures, signatures, edits = [], [], []
    before_matches, left_matches, all_trains = set(), set(), set()
    comparable, opportunities, seen_edits = set(), 0, set()
    for feed_id in feeds:
        last=None
        for offset in range(-30,31):
            clock=minute+timedelta(minutes=offset)
            name=minute_members.get((feed_id,clock.strftime("%Y%m%dT%H%M")))
            if not name:
                last=None
                continue
            raw=archive.read(name)
            capture=member_time(name)
            produced,fresh,trains=examine(raw,capture,routes,scope)
            sha=hashlib.sha256(raw).hexdigest()
            captures.append(dict(event_id=event,offset=offset,feed=feed_id,member=name,
                                 download_utc=capture.isoformat(),producer_utc=produced.isoformat() if produced else "",
                                 member_sha256=sha,fresh=int(fresh),eligible_trains=len(trains)))
            if not fresh:
                last=None
                continue
            for key, stops in sorted(trains.items()):
                all_trains.add(key)
                if stops==wanted and capture<minute:
                    before_matches.add(key)
                    if offset==-30:
                        left_matches.add(key)
                signatures.append(dict(event_id=event,offset=offset,feed=feed_id,route=key[0],
                                       trip_id=key[1],start_date=key[2],start_time=key[3],
                                       download_utc=capture.isoformat(),member_sha256=sha,
                                       present_markers=" ".join(s for s in markers if s in stops)))
            if last and 0<(capture-last[0]).total_seconds()<=90:
                prev_time,prev_hash,prior=last
                for key in sorted(trains.keys() & prior.keys()):
                    comparable.add(key)
                    opportunities+=1
                    old,new=prior[key],trains[key]
                    compatible=(new>old if reading["action"]=="local" else new<old)
                    signature=key,old,new
                    if compatible and signature not in seen_edits:
                        seen_edits.add(signature)
                        side=("before" if capture<minute else "after" if prev_time>=minute+timedelta(minutes=1)
                              else "overlap")
                        edits.append(dict(event_id=event,feed=feed_id,route=key[0],trip_id=key[1],
                                          start_date=key[2],start_time=key[3],prior_utc=prev_time.isoformat(),
                                          revised_utc=capture.isoformat(),prior_sha256=prev_hash,revised_sha256=sha,
                                          old_markers=" ".join(s for s in markers if s in old),
                                          new_markers=" ".join(s for s in markers if s in new),relative=side))
            last=(capture,sha,trains)
    edits.sort(key=lambda r:(r["revised_utc"],r["prior_utc"],r["trip_id"]))
    result=dict(event_id=event,reading=reading["reading"],action=reading["action"],target_hour=row["target_hour"],
                revision_utc=row["revision_utc"],routes=" ".join(sorted(routes)),feed_minutes_requested=61*len(feeds),
                feed_minutes_found=len(captures),fresh_feed_minutes=sum(c["fresh"] for c in captures),
                minutes_with_eligible_trains=len({c["offset"] for c in captures if c["eligible_trains"]}),
                scoped_trains=len(all_trains),compared_trains=len(comparable),consecutive_train_pairs=opportunities,
                complete_pattern_before=len(before_matches),complete_pattern_at_left=len(left_matches),
                compatible_edits=len(edits),trains_with_edit=len({(e["route"],e["trip_id"],e["start_date"],e["start_time"]) for e in edits}),
                earliest_edit=edits[0]["relative"] if edits else ("unobserved" if scope else "unscoped"),
                first_edit_prior_utc=edits[0]["prior_utc"] if edits else "",
                first_edit_revised_utc=edits[0]["revised_utc"] if edits else "")
    return result, captures, signatures, edits


def run(cache,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=read_csv("sample.csv")
    readings={r["event_id"]:r for r in read_csv("readings.csv")}
    geometry={r["event_id"]:r for r in read_csv("geometry.csv")}
    days=defaultdict(list)
    for row in rows:
        days[datetime.fromisoformat(row["revision_utc"]).astimezone(NY).date().isoformat()].append(row)
    results, captures, states, edits, receipts = [], [], [], [], []
    for day, events in sorted(days.items()):
        with zipfile.ZipFile(cache/(day+".zip")) as archive:
            source=json.loads(archive.read("source.json"))
            receipts.append(dict(date=day,**source,url="https://subwaydata.nyc/data/"+source["name"]))
            index={(name.split("_")[1],name.split("_")[2][:13]):name
                   for name in archive.namelist() if name.endswith(".gtfsrt")}
            for row in events:
                event=row["event_id"]
                case,c,s,e=replay_case(row,readings[event],geometry.get(event),archive,index)
                results.append(case)
                captures.extend(c)
                states.extend(s)
                edits.extend(e)
    write_rows(out/"timing.csv",results)
    write_rows(out/"captures.csv.gz",captures)
    write_rows(out/"signatures.csv.gz",states)
    write_rows(out/"edits.csv",edits,["event_id","feed","route","trip_id","start_date","start_time","prior_utc",
                                      "revised_utc","prior_sha256","revised_sha256","old_markers","new_markers","relative"])
    write_rows(out/"archive_sources.csv",receipts)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("minute_directory",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.minute_directory,args.output)
