"""Summarize the synthetic pilot and compare measurement diagnostics to one archived capture."""
import csv
import gzip
import hashlib
import io
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ARCHIVE_SHA = "4366a6f34f582231ac977cbc91d76cce64c33f0c65c64c8af334742eff7fe076"


def ratio(n, d):
    return n / d if d else None


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def diagnostics(c):
    return dict(section_minutes=c["total"], valid_section_minutes=c["valid"],
                coverage=ratio(c["valid"], c["total"]), mean_speed_kmh=ratio(c["speed_sum"], c["valid"]),
                share_valid_minutes_at_or_below_50=ratio(c["low"], c["valid"]),
                complete_low_spells=c["spells"], mean_complete_spell_minutes=ratio(c["spell_minutes"], c["spells"]),
                observed_section_onsets=c["observed_onsets"])


def field_data(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Dutch development archive SHA-256 mismatch")
    with zipfile.ZipFile(str(path)) as z:
        summary = json.loads(z.read("summary.json"))
        c = Counter(total=summary["possible_section_minutes"], observed_onsets=summary["observed_onsets"])
        series = defaultdict(dict)
        data = io.StringIO(gzip.decompress(z.read("section_minutes.csv.gz")).decode())
        for row in csv.DictReader(data):
            speed = float(row["speed_kmh"])
            stamp = datetime.strptime(row["minute_utc"][:16], "%Y-%m-%dT%H:%M")
            minute = stamp.toordinal()*1440 + stamp.hour*60 + stamp.minute
            series[row["section"]][minute] = speed
            c["speed_sum"] += speed
            c["valid"] += 1
            c["low"] += speed <= 50
        for readings in series.values():
            for start, v in readings.items():
                if v > 50 or readings.get(start-1, -1) <= 50:
                    continue
                end = start+1
                while end in readings and readings[end] <= 50:
                    end += 1
                if end-start >= 3 and readings.get(end, -1) > 50:
                    c["spells"] += 1
                    c["spell_minutes"] += end-start
        if c["valid"] != summary["valid_section_minutes"]:
            raise ValueError("Field coverage differs from archived summary")
    return diagnostics(c)


def count_warning(c, code):
    c["warnings"] += 1
    if code > 0:
        if not 15 <= code <= 45:
            raise ValueError("Hit outside the scoring window")
        c["hits"] += 1
        c["lead"] += code
    elif code == 0:
        c["false"] += 1
    elif code == -1:
        c["unverified"] += 1
    else:
        raise ValueError("Invalid warning outcome")


def paired(c):
    n = c["n"]
    diff = ratio(c["delta"], n)
    if n < 2:
        return dict(bulletins=n, gain_per_1000=None if diff is None else 1000*diff, lower95=None, upper95=None)
    se = math.sqrt(max(0, c["discordant"] - n*diff**2)/(n-1)/n)
    return dict(bulletins=n, gain_per_1000=1000*diff, lower95=1000*(diff-1.96*se), upper95=1000*(diff+1.96*se))


def report(source, archive, n_expected, mode):
    folder = source.parent
    c = Counter()
    scores = {k: Counter() for k in ("named", "upstream", "both", "selector")}
    strata = defaultdict(Counter)
    regimes = defaultdict(Counter)
    regime_policies = defaultdict(Counter)
    regime_effects = defaultdict(Counter)
    offset = 10000 if mode == "sensitivity" else 0
    with source.open() as f:
        for i, row in enumerate(csv.DictReader(f)):
            if int(row["episode"]) != offset+i:
                raise ValueError("Duplicate, missing or unordered episode")
            regime = int(row["regime"])
            if regime != (i%4 if mode=="sensitivity" else 0):
                raise ValueError("Regime assignment differs from design")
            reg = regimes[regime]
            reg["total"] += 700
            reg["episodes"] += 1
            c["episodes"] += 1
            c["total"] += 5*140
            for col in ("physical_onsets", "observed_onsets", "valid", "low", "spells", "spell_minutes"):
                c[col] += int(row[col])
                reg[col] += int(row[col])
            c["speed_sum"] += float(row["speed_sum"])
            reg["speed_sum"] += float(row["speed_sum"])
            named, up = int(row["named"]), int(row["upstream"])
            if not int(row["bulletin"]):
                if (named, up) != (-2, -2):
                    raise ValueError("Action without a bulletin")
                c["silent_with_onset"] += int(row["physical_onsets"]) > 0
                continue
            c["bulletins"] += 1
            c["bulletin_without_physical_onset"] += int(row["physical_onsets"]) == 0
            selected = up if int(row["choose_up"]) else named
            for key, outcomes in (("named",(named,)), ("upstream",(up,)), ("both",(named,up)), ("selector",(selected,))):
                for code in outcomes:
                    count_warning(scores[key], code)
                    count_warning(regime_policies[regime,key], code)
            delta = int(selected>0)-int(named>0)
            effect = regime_effects[regime]
            effect["n"] += 1
            effect["delta"] += delta
            effect["discordant"] += abs(delta)
            delay = int(row["delay"])
            wave = float(row["backward_wave_kmh"])
            delay_band = "0-9" if delay < 10 else "10-19" if delay < 20 else "20-35"
            wave_band = "12-<17" if wave < 17 else "17-22"
            for key in [("all","all"), (delay_band,wave_band)]:
                group = strata[key]
                group["n"] += 1
                group["delta"] += delta
                group["discordant"] += abs(delta)
    if c["episodes"] != n_expected:
        raise ValueError("Incomplete episode set")
    results = []
    for name, s in scores.items():
        if s["warnings"] != c["bulletins"]*(2 if name=="both" else 1):
            raise ValueError("Warning workload mismatch")
        results.append(dict(policy=name, warnings=s["warnings"], hits=s["hits"], verified_false=s["false"],
                            unverified=s["unverified"], false_per_hit=ratio(s["false"],s["hits"]),
                            unverified_share=ratio(s["unverified"],s["warnings"]), mean_lead_minutes=ratio(s["lead"],s["hits"])))
    table(folder/"policies.csv", results)
    table(folder/"regime_results.csv", [
        dict(regime=r, incident_duration="3-21" if r & 1 else "5-75", bulletin_delay="0-10" if r & 2 else "0-35",
             episodes=regimes[r]["episodes"], named_hits=regime_policies[r,"named"]["hits"],
             upstream_hits=regime_policies[r,"upstream"]["hits"], selector_hits=regime_policies[r,"selector"]["hits"],
             **paired(regime_effects[r]), **diagnostics(regimes[r])) for r in sorted(regimes)])
    table(folder/"paired_effects.csv", [dict(delay_minutes=k[0], backward_wave_kmh=k[1], **paired(v))
                                         for k,v in sorted(strata.items())])
    table(folder/"diagnostics.csv", [dict(source="synthetic", **diagnostics(c)),
                                     dict(source="Dutch Dec 2", **field_data(archive))])
    summary = dict(episodes=c["episodes"], bulletins=c["bulletins"], physical_section_onsets=c["physical_onsets"],
                   no_bulletin_with_physical_onset=c["silent_with_onset"],
                   bulletin_without_physical_onset=c["bulletin_without_physical_onset"],
                   selector_minus_named=paired(strata[("all","all")]), policies=results)
    (folder/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
