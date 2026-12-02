#!/bin/bash
#SBATCH --job-name=dutch-replay
#SBATCH --partition=longq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
set -euo pipefail

if type module >/dev/null 2>&1; then
    module load python/3.10.20
    python_lib="$(dirname "$(dirname "$(readlink -f "$(command -v python3)")")")/lib"
    if [[ -f "$python_lib/libpython3.10.so.1.0" ]]; then
        export LD_LIBRARY_PATH="$python_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
fi
python3 -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12), "Use Python 3.10 to 3.12"'
root="${DUTCH_WORK_DIR:-$HOME/nature-llm/work/dutch_replay}"
mkdir -p "$root"
run=$(mktemp -d "$root/job-${SLURM_JOB_ID:-local}-XXXXXX")
cd "$run"
echo "Result directory: $run"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONNOUSERSITE=1
python3 -m venv venv
py="$run/venv/bin/python"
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
