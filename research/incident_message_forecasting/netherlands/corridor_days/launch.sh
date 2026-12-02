#!/bin/bash
# Submit four measured rush-hour captures and a data-dependent SUMO campaign.
set -euo pipefail
revision=${1:?Pass the pinned GitHub revision}
[[ "$revision" =~ ^[a-f0-9]{40}$ ]] || exit 2
root="${CORRIDOR_WORK:-$HOME/nature-llm/work/corridor_days}/$revision"
mkdir -p "$root"
exec 9>"$root/submission.lock"
flock -x 9
cd "$root"
url="https://raw.githubusercontent.com/rtqayyum/nature-llm/$revision/research/incident_message_forecasting/netherlands/corridor_days"
if [[ ! -d src ]]; then
    stage=$(mktemp -d "$root/source-XXXXXX")
    for f in collect.py sources.py traffic.py dynamic.py campaign.py worker.sbatch design.md; do
        curl -fsSL --retry 3 --max-time 120 "$url/$f" -o "$stage/$f"
    done
    mv "$stage" src
fi
if [[ ! -f dates.txt ]]; then
    # Four distinct weekdays. Use absolute epochs for date selection, Slurm relative delay for cluster portability.
    python3 - > dates.tmp <<'PY'
from datetime import datetime, timezone, timedelta
now=datetime.now(timezone.utc)
next_start=now.replace(hour=5,minute=0,second=0,microsecond=0)
if next_start<now+timedelta(minutes=10):next_start+=timedelta(days=1)
days=0
while days<4:
    if next_start.weekday()<5:
        print(next_start.strftime("%Y-%m-%d"),int(next_start.timestamp()))
        days+=1
    next_start+=timedelta(days=1)
PY
    mv dates.tmp dates.txt
fi
submit() {
    local label=$1; shift
    if [[ -s "$root/$label.job" ]]; then
        local prior state
        prior=$(cat "$root/$label.job")
        state=$(sacct -X -n -P -j "$prior" -o State 2>/dev/null | head -n1 || true)
        case "$state" in
            FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*|BOOT_FAIL*|PREEMPTED*)
                if [[ "$label" == capture-* && $(date -u +%F) > "${label#capture-}" ]]; then echo "$prior"; return; fi
                cp "$root/$label.job" "$root/$label.$prior.previous";;
            *) echo "$prior"; return;;
        esac
    fi
    local id
    id=$(sbatch --parsable "$@"); id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]]
    printf '%s\n' "$id" > "$root/$label.job"
    echo "$id"
}
setup=$(submit setup --job-name=nl-setup --cpus-per-task=2 --mem=6G --time=00:50:00 --output="$root/setup-%j.out" src/worker.sbatch "$root" setup)
ids=()
while read -r day epoch; do
    delta=$((epoch-$(date +%s))); ((delta>0)) || delta=0
    id=$(submit "capture-$day" --job-name=nl-observe --begin="now+$delta" --dependency="afterok:$setup" --kill-on-invalid-dep=yes --cpus-per-task=2 --mem=6G --time=06:40:00 --output="$root/capture-$day-%j.out" src/worker.sbatch "$root" capture "$day" "$epoch")
    ids+=("$id");echo "Capture $day 05:00 UTC (09:00 Dubai), job $id"
done < dates.txt
deps=$(IFS=:; echo "${ids[*]}")
analysis=$(submit analysis --job-name=nl-calibrate --dependency="afterany:$deps,afterok:$setup" --kill-on-invalid-dep=yes --cpus-per-task=20 --mem=36G --time=22:00:00 --output="$root/analysis-%j.out" src/worker.sbatch "$root" analyze)
echo "Setup $setup. SUMO calibration and gated transfer job $analysis."
echo "Results directory: $root"
