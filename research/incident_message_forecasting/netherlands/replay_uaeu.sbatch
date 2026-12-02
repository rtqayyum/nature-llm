#!/bin/bash
#SBATCH --job-name=dutch-replay
#SBATCH --partition=longq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
set -euo pipefail

root="${DUTCH_WORK_DIR:-$HOME/nature-llm/work/dutch_replay}"
mkdir -p "$root"
run=$(mktemp -d "$root/job-${SLURM_JOB_ID:-local}-XXXXXX")
cd "$run"
echo "Result directory: $run"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONNOUSERSITE=1
# Batch shells can resolve python3 to a different interpreter than the login shell.
echo "Default python3: $(command -v python3 || true) $(python3 -V 2>&1 || true)"
venv_ready=false
for candidate in python3.10 python3.11 python3.12 python3; do
    if command -v "$candidate" >/dev/null 2>&1 &&
       "$candidate" -c 'import ensurepip, ssl, sys, venv; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 12))' 2>/dev/null &&
       "$candidate" -m venv --clear "$run/venv"; then
        venv_ready=true
        break
    fi
done
if [[ "$venv_ready" == false ]]; then
    if [[ "$(uname -sm)" != "Linux x86_64" ]]; then
        echo "No usable Python 3.10–3.12 on PATH; bundled Python requires Linux x86_64." >&2
        exit 1
    fi
    echo "Installing a verified standalone Python 3.11.14 in $run"
    release=https://github.com/astral-sh/python-build-standalone/releases/download/20251014
    archive=cpython-3.11.14%2B20251014-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz
    curl -fsSL --retry 3 --max-time 300 "$release/$archive" -o cpython.tar.gz
    echo "91ab434738647ab45d630aaa02e3808bb516239beeb52f7799c12a12d1557a38  cpython.tar.gz" | sha256sum --check
    tar -xzf cpython.tar.gz
    "$run/python/bin/python3.11" -m venv --clear "$run/venv"
fi
py="$run/venv/bin/python"
"$py" -c 'import sys; print("Replay interpreter:", sys.executable, sys.version, flush=True)'
"$py" -m pip install --only-binary=:all: --disable-pip-version-check numpy==1.26.4 scipy==1.13.1 pandas==2.2.3 scikit-learn==1.5.2 lxml==5.3.2

# Use the project's existing verified GitHub inventory reader; no Git installation required.
repo=rtqayyum/nature-llm
bootstrap_revision=04df35fa9aefa39241e46f48aaba2503a08175e1
curl -fsSL --retry 3 --max-time 120 "https://raw.githubusercontent.com/$repo/$bootstrap_revision/scripts/bootstrap_hpc.py" -o bootstrap_hpc.py
"$py" - <<'PY'
import json
from pathlib import Path
from urllib.request import urlopen
from bootstrap_hpc import REPOSITORY, blob_sha, resolve_source, safe_path

commit, inventory = resolve_source(REPOSITORY)
prefix = "research/incident_message_forecasting/netherlands/"
scripts = {"network.py", "extract.py", "score.py", "checks.py", "audit_sources.py", "cohort.py", "learning.py"}
selected = []
for item in inventory:
    if not item["path"].startswith(prefix):
        continue
    name = item["path"][len(prefix):]
    parts = name.split("/")
    archive = len(parts) == 3 and parts[0] == "evidence" and parts[1].isdigit() and parts[2] == "Dutch_Motorway_Evidence.zip"
    if archive or name in scripts:
        selected.append((name, item))
if not scripts.issubset(name for name, _ in selected):
    raise RuntimeError("GitHub revision is missing required replay code")
if not any(name.startswith("evidence/") for name, _ in selected):
    raise RuntimeError("No committed capture archives in the GitHub revision")

Path("inputs.json").write_text(json.dumps({"commit": commit, "files": [item for _, item in selected]}, indent=2))
for name, item in selected:
    url = f"https://raw.githubusercontent.com/{REPOSITORY}/{commit}/{item['path']}"
    with urlopen(url, timeout=120) as response:
        data = response.read(item["size"] + 1)
    if len(data) != item["size"] or blob_sha(data) != item["sha"]:
        raise RuntimeError(f"Downloaded bytes differ from the GitHub inventory for {name}")
    target = safe_path(Path("snapshot"), name)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
print(f"Verified {len(selected) - len(scripts)} archive(s) at {commit}", flush=True)
PY
"$py" snapshot/cohort.py snapshot/evidence/*/Dutch_Motorway_Evidence.zip --output pooled
"$py" snapshot/learning.py pooled
cat pooled/days.csv pooled/learning_gate.json
echo
echo "Results: $run/pooled"
