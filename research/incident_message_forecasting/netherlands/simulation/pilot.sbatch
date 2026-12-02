#!/bin/bash
#SBATCH --job-name=nl-sim-pilot
#SBATCH --partition=longq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=01:00:00
set -euo pipefail
rev=${1:?Supply the immutable nature-llm source commit}
[[ "$rev" =~ ^[a-f0-9]{40}$ ]] || { echo "Expected a full GitHub commit SHA" >&2; exit 2; }
mode=${2:-pilot}
case "$mode" in
    pilot) episodes=10000 ;;
    sensitivity) episodes=1000000 ;;
    *) echo "Use pilot or sensitivity" >&2; exit 2 ;;
esac
root="${DUTCH_SIM_WORK:-$HOME/nature-llm/work/dutch_simulation}"
mkdir -p "$root"
run=$(mktemp -d "$root/$mode-${SLURM_JOB_ID:-local}-XXXXXX")
cd "$run"
echo "Results directory: $run"
base="https://raw.githubusercontent.com/rtqayyum/nature-llm/$rev/research/incident_message_forecasting/netherlands"
for file in corridor.cpp report.py DESIGN.md; do
    curl -fsSL --retry 3 --max-time 120 "$base/simulation/$file" -o "$file"
done
curl -fsSL --retry 3 --max-time 180 "$base/evidence/46893871410/Dutch_Motorway_Evidence.zip" -o dutch.zip
compiler=${CXX:-g++}
if ! command -v "$compiler" >/dev/null; then
    compiler=c++
fi
"$compiler" -std=c++11 -O3 -fopenmp corridor.cpp -o corridor
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OMP_DYNAMIC=FALSE
# The report and timing wrapper use only the Python standard library.
py=""
for executable in python3 python3.10 python3.11 python3.12; do
    if command -v "$executable" >/dev/null && "$executable" -c 'import sys; sys.exit(sys.version_info < (3,5))'; then
        py=$executable
        break
    fi
done
[[ -n "$py" ]] || { echo "A Python 3.5+ interpreter is required for reporting." >&2; exit 1; }
echo "$rev" > source_commit.txt
"$compiler" --version > compiler.txt
"$py" - "$episodes" "$mode" <<'PY'
import json, os, resource, subprocess, sys, time
t = time.monotonic()
subprocess.check_call(["./corridor", sys.argv[1], "episodes.csv", sys.argv[2]])
r = resource.getrusage(resource.RUSAGE_CHILDREN)
cpu = r.ru_utime + r.ru_stime
with open("timing.json","w") as f:
    json.dump({"simulation_seconds":time.monotonic()-t,"simulation_cpu_seconds":cpu,
               "cpu_hours_per_1000_episodes":cpu*1000/3600/int(sys.argv[1]),
               "threads":int(os.environ["OMP_NUM_THREADS"])},f,indent=2)
PY
"$py" report.py episodes.csv dutch.zip "$episodes" "$mode"
gzip -n episodes.csv
cat timing.json
echo
echo "Results: $run"
