"""Restore the archived observations and replay both studies from the repository."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
FOLLOW=HERE.parent/"more_warnings"
PRIOR=HERE.parent/"external_warning"


def restore(cache,full):
    cache.mkdir(parents=True,exist_ok=True)
    for folder in (HERE/"observations",HERE/"timing"/"observations"):
        for file in folder.glob("road_panel_*.npz"):
            shutil.copy2(file,cache/file.name)
    if full:
        for file in (FOLLOW/"observations").glob("road_panel_*.npz"):
            shutil.copy2(file,cache/file.name)
        shutil.copy2(PRIOR/"observations"/"road_panel_slough_area.npz",cache)
        models=cache/"warning_models"
        models.mkdir(exist_ok=True)
        file=HERE/"reproduction"/"pressure.joblib"
        expected=json.loads((FOLLOW/"development_lock.json").read_text())["models"]["pressure"]
        assert hashlib.sha256(file.read_bytes()).hexdigest()==expected
        shutil.copy2(file,models/file.name)


def run(cache,full):
    restore(cache,full)
    jobs=[("experiment_new.py","develop"),("experiment_new.py","freeze"),("timing_policy.py",)] if full else []
    jobs.extend([("evaluate_new.py",),("timing_evaluate.py",)])
    for name,*stage in jobs:
        subprocess.run([sys.executable,str(HERE/name),*stage,str(cache)],check=True,
                       env={**os.environ,"OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"1"})
    expected=json.loads((HERE/"reproduction"/"checksums.json").read_text())
    for name,sha in expected.items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=sha:
            raise ValueError("Reproduction mismatch: "+name)
    print("Reproduced archived study outputs:",len(expected),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    cli.add_argument("--full",action="store_true",help="Rebuild fitted local predictors and scores before replay.")
    a=cli.parse_args()
    run(a.cache.resolve(),a.full)
