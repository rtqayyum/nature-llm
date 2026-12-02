#!/bin/bash
#SBATCH --partition=longq
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
root=$1; step=$2
cd "$root"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ "$step" == setup ]]; then
    # Pin a job-local interpreter to avoid differences between login and batch shells.
    if [[ ! -x runtime/bin/python3.11 ]]; then
        stage=$(mktemp -d "$root/runtime-XXXXXX")
        file=cpython-3.11.14%2B20251014-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz
        curl -fsSL --retry 3 --max-time 300 "https://github.com/astral-sh/python-build-standalone/releases/download/20251014/$file" -o "$stage/runtime.tgz"
        (cd "$stage" && echo '91ab434738647ab45d630aaa02e3808bb516239beeb52f7799c12a12d1557a38  runtime.tgz' | sha256sum -c - && tar -xzf runtime.tgz)
        mv "$stage/python" runtime
    fi
    runtime/bin/python3.11 -m pip install --disable-pip-version-check --only-binary=:all: numpy==1.26.4 scipy==1.13.1 lxml==5.3.2 eclipse-sumo==1.25.0
    runtime/bin/sumo --version
    runtime/bin/netconvert --version
    exit 0
fi
export PATH="$root/runtime/bin:$PATH"
if [[ "$step" == capture ]]; then
    day=$3; closing=$(($4+6*3600)); remain=$((closing-$(date +%s)))
    if (( remain<90*60 )); then echo "Queue delay left fewer than 90 minutes in the designated window for $day";exit 1;fi
    polls=$((remain/60))
    python3.11 src/collect.py "$root/session-$day-${SLURM_JOB_ID}" --polls "$polls"
elif [[ "$step" == analyze ]]; then
    python3.11 src/campaign.py "$root" "$root/results" --workers "${SLURM_CPUS_PER_TASK:-4}"
else
    echo "Unknown job step: $step" >&2;exit 2
fi
