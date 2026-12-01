"""Rebuild the main comparisons from archived inputs in a clean temporary checkout."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent


def verify(full):
    with tempfile.TemporaryDirectory(prefix="motorway_s3_replay_") as tmp:
        root=Path(tmp)
        family=root/"research"/"sensor_forecasting"
        shutil.copytree(HERE.parent,family,ignore=shutil.ignore_patterns("*.pdf","*.png","*.zip","__pycache__"))
        work=family/HERE.name
        earlier=family/"local_warning_models"
        cache=root/"prior_panels"
        cache.mkdir()
        for folder in (earlier/"observations",earlier/"timing"/"observations"):
            for file in folder.glob("road_panel_*.npz"):
                shutil.copy2(file,cache/file.name)
        receipt=json.loads((work/"reproduction.json").read_text())
        if full:
            shutil.rmtree(work/"forecasts")
            (work/"forecast_lock.json").unlink()
        outputs=[p for p in receipt if not p.startswith("forecasts/") and p!="forecast_lock.json"]
        for file in outputs:
            (work/file).unlink(missing_ok=True)
        env={**os.environ,"OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"1"}
        if full:
            subprocess.run([sys.executable,str(work/"forecast.py")],env=env,check=True)
        subprocess.run([sys.executable,str(work/"evaluate.py"),str(cache)],env=env,check=True,stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable,str(work/"semantic_audit.py")],env=env,check=True,stdout=subprocess.DEVNULL)
        for name,expected in receipt.items():
            if hashlib.sha256((work/name).read_bytes()).hexdigest()!=expected:
                raise ValueError("Replay mismatch for "+name)
        print(f"Verified {len(receipt)} forecast, scoring and semantic result files in a fresh directory.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full",action="store_true",help="Reconstruct all forecast arrays and decisions before scoring.")
    verify(p.parse_args().full)
