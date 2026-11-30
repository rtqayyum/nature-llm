"""Build the July map and the August municipal load panel. Requires the two files in sources.json."""
import argparse
import hashlib
import json
import re
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
SLOTS = 31 * 96
DIRECTION = re.compile(r"\b([NSEO])\s*-\s*([NSEO])\b")
CARDINAL = {"N": (0, 1), "S": (0, -1), "E": (1, 0), "O": (-1, 0)}
ALIASES = {"HERMANOS GARCIA NOBLEJAS": "INSTITUCION LIBRE ENSENANZA"}
ABBREVIATIONS = {"DR": "DOCTOR", "DRA": "DOCTORA", "GRAL": "GENERAL", "GRL": "GENERAL",
                 "HNOS": "HERMANOS", "FCO": "FRANCISCO", "STA": "SANTA", "STO": "SANTO",
                 "PL": "PLAZA", "GTA": "GLORIETA", "CTRA": "CARRETERA"}
STOP = {"DE", "DEL", "LA", "LAS", "LOS", "EL", "AV", "AVD", "AVDA", "AVENIDA",
        "PASEO", "PSO", "PO", "P", "CALLE", "CL", "C"}


def clean_text(value):
    line = str(value).upper().replace("Pº", " PASEO ").replace("P°", " PASEO ")
    line = line.replace("º", "O").replace("ª", "A")
    line = re.sub(r"Ø\s*\d+", " ", line)
    return "".join(ch for ch in unicodedata.normalize("NFKD", line) if not unicodedata.combining(ch))


def key(text):
    tokens = [ABBREVIATIONS.get(word, word) for word in re.findall(r"[A-Z]+|\d+", text)]
    return " ".join(word for word in tokens if word not in STOP)


def name_info(raw):
    text = re.sub(r"^(?:\s*\([^)]*\)\s*)+", "", clean_text(raw)).strip()
    primary = re.split(r"\s+-\s+|\(", text, maxsplit=1)[0]
    direction = DIRECTION.search(primary)
    street = primary[:direction.start()] if direction else primary
    street = re.sub(r"\s+(?:N[Oº]?\s*)?\d+\s*[A-Z]?\s*$", "", street)
    street = key(street)
    if direction and direction[1] != direction[2]:
        dx, dy = CARDINAL[direction[2]]
    else:
        dx, dy = 0, 0
    return ALIASES.get(street, street), dx, dy, " " + key(text) + " "


def separated(points, minimum=75):
    accepted = []
    for i in range(len(points)):
        if not accepted or np.min(np.sum((points[accepted] - points[i]) ** 2, axis=1)) >= minimum**2:
            accepted.append(i)
    return accepted


def spread(points):
    chosen = [int(np.argmin(((points - points.mean(axis=0)) ** 2).sum(axis=1)))]
    d = cdist(points, points)
    while len(chosen) < min(4, len(points)):
        chosen.append(int(np.argmax(d[:, chosen].min(axis=1))))
    return chosen


def inventory(path):
    sites = pd.read_csv(path, sep=";").query("tipo_elem == 'URB'").dropna(subset=["nombre", "utm_x", "utm_y"])
    sites = sites.rename(columns={"utm_x": "x", "utm_y": "y", "nombre": "name", "distrito": "district"})
    sites = sites.sort_values("id").drop_duplicates("id").reset_index(drop=True)
    sites[["street", "dx", "dy", "description"]] = pd.DataFrame(
        [name_info(raw) for raw in sites.name], index=sites.index)
    groups = {}
    for street, group in sites.groupby("street"):
        if not street or not re.search(r"[A-Z]{2}", street) or street in {"AFOROS", "MICRO", "TACTICO"}:
            continue
        group = group.iloc[separated(group[["x", "y"]].to_numpy())]
        if len(group) >= 4:
            groups[street] = group
    selected = sorted(groups, key=lambda street: (-len(groups[street]), street))[:48]
    assert len(selected) == 48
    selected.sort(key=lambda s: hashlib.sha256(("madrid-roads-v1|" + s).encode()).digest())
    held = sites.street.isin(selected)
    targets = []
    for j, street in enumerate(selected):
        group = groups[street]
        points = group.iloc[spread(group[["x", "y"]].to_numpy())].copy()
        points["split"] = "fit" if j < 24 else "cal" if j < 32 else "test"
        targets.append(points)
    distance, _ = cKDTree(sites.loc[held, ["x", "y"]]).query(sites[["x", "y"]])
    forbidden = set(selected) | {k for k, v in ALIASES.items() if v in selected}
    cross = sites.description.map(lambda text: any(" " + street + " " in text for street in forbidden))
    donors = sites[~held & ~cross & (distance > 150)].copy()
    donors = donors.iloc[separated(donors[["x", "y"]].to_numpy())].assign(split="donor")
    fields = ["id", "street", "split", "x", "y", "dx", "dy", "district", "name"]
    combined = pd.concat([*targets, donors]).sort_values("id")[fields].reset_index(drop=True)
    summary = {"urban_mapped_sites": len(sites), "eligible_named_families": len(groups),
               "designated_families": len(selected), "all_sites_on_designated_roads": int(held.sum()),
               "donor_candidates": len(donors), "target_sites": len(combined) - len(donors),
               "minimum_donor_to_any_designated_site_m": round(float(cKDTree(sites.loc[held, ["x", "y"]])
                    .query(donors[["x", "y"]])[0].min()), 3)}
    return combined, summary


def panel(sites, archive):
    ids = pd.Index(sites.id)
    low = np.full(len(ids) * SLOTS, 101, np.int16)
    high = np.full_like(low, -1)
    totals = {"archive_rows": 0, "retained_valid_raw_readings": 0}
    fields = ["id", "fecha", "tipo_elem", "carga", "error", "periodo_integracion"]
    with zipfile.ZipFile(archive) as z, z.open(z.namelist()[0]) as handle:
        for chunk in pd.read_csv(handle, sep=";", usecols=fields, chunksize=400_000):
            totals["archive_rows"] += len(chunk)
            chunk = chunk[(chunk.tipo_elem == "URB") & (chunk.error == "N") & chunk.id.isin(ids)]
            load = pd.to_numeric(chunk.carga, errors="coerce").to_numpy(dtype=float)
            stamp = pd.to_datetime(chunk.fecha, format="%Y-%m-%d %H:%M:%S")
            sec = (stamp - pd.Timestamp("2024-08-01")).dt.total_seconds().to_numpy()
            size = pd.to_numeric(chunk.periodo_integracion, errors="coerce").to_numpy()
            good = (size > 0) & (load >= 0) & (load <= 100) & (sec >= 0) & (sec < SLOTS*900) & (sec % 900 == 0)
            if not np.equal(load[good], np.rint(load[good])).all():
                raise ValueError("Non-integer municipal load detected")
            cells = ids.get_indexer(chunk.id[good]) * SLOTS + (sec[good] // 900).astype(int)
            np.minimum.at(low, cells, load[good].astype(np.int16))
            np.maximum.at(high, cells, load[good].astype(np.int16))
            totals["retained_valid_raw_readings"] += int(good.sum())
    out = np.where(low == high, low, np.nan).reshape(len(ids), SLOTS).astype(np.float32)
    totals["conflicting_site_quarters"] = int(((high >= 0) & (low != high)).sum())
    totals["valid_site_quarters"] = int(np.isfinite(out).sum())
    return out, totals


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    args = cli.parse_args()
    sources = json.loads((HERE / "sources.json").read_text())
    for name in ["sites-2024-07.csv", "records-2024-08.zip"]:
        if hashlib.sha256((args.cache / name).read_bytes()).hexdigest() != sources[name]["sha256"]:
            raise ValueError(f"Source changed: {name}")
    sites, summary = inventory(args.cache / "sites-2024-07.csv")
    sites.to_csv(HERE / "inventory.csv", index=False)
    print(summary, flush=True)
    load, counts = panel(sites, args.cache / "records-2024-08.zip")
    np.savez_compressed(args.cache / "panel.npz", ids=sites.id.to_numpy(), load=load)
    (HERE / "map_and_source_counts.json").write_text(json.dumps({**summary, **counts}, indent=2) + "\n")


if __name__ == "__main__":
    main()
