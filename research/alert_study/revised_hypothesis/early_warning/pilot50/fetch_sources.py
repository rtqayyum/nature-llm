"""Fetch the pinned public inputs for this pilot into a local cache."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

from select_sample import HERE, STUDY


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(item):
    path, row = item
    if path.is_file() and digest(path) == row["sha256"]:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with urllib.request.urlopen(row["url"], timeout=180) as src, temporary.open("wb") as out:
            shutil.copyfileobj(src, out)
        if digest(temporary) != row["sha256"]:
            raise ValueError(f"Public source has changed: {path.name}")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("group", choices=("forecast", "geometry", "trains", "trace"))
    a = p.parse_args()
    if a.group == "trains":
        with (HERE/"archive_sources.csv").open() as stream:
            files = {r["name"]:r for r in csv.DictReader(stream)}
    elif a.group == "trace":
        files = json.loads((HERE/"trace/sources.json").read_text())
    else:
        manifest = {**json.loads((STUDY/"winter_spring/sources.json").read_text()),
                    **json.loads((STUDY/"may_validation/panel/sources.json").read_text())}
        names = (["stations", *[f"versions-2026-{m:02}.json" for m in range(1,6)]] if a.group == "forecast"
                 else ["20260225205519.zip", "20260227082256.zip", "may-base.zip"])
        files = {name:manifest[name] for name in names}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for _ in pool.map(fetch, ((a.cache/n, row) for n,row in files.items())):
            pass
