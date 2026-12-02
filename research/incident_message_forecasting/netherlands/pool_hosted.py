"""Pool successful, bounded Dutch campaign archives on a read-only GitHub runner."""
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent

def main():
    output = Path(os.environ["RUNNER_TEMP"]) / "dutch-campaign"
    output.mkdir()
    repo = os.environ["GITHUB_REPOSITORY"]
    result = subprocess.run(
        ["gh", "run", "list", "-R", repo, "--branch", "main", "--workflow",
         "dutch-motorway-capture.yml", "--limit", "80", "--json",
         "databaseId,createdAt,conclusion"], check=True, text=True, capture_output=True)
    runs = [r for r in json.loads(result.stdout) if r["conclusion"] == "success"
            and "2026-12-02" <= r["createdAt"][:10] <= "2026-12-16"]
    archives = []
    for r in sorted(runs, key=lambda x: x["createdAt"]):
        run_id = str(int(r["databaseId"]))
        target = output / run_id
        subprocess.run(["gh", "run", "download", run_id, "-R", repo, "-n",
                        "dutch-motorway-evidence-" + run_id, "-D", str(target)], check=True)
        archives.append(str(target / "Dutch_Motorway_Evidence.zip"))
    if not archives:
        raise RuntimeError("No completed capture artifacts for the configured dates")
    pooled = output / "pooled"
    subprocess.run([sys.executable, str(HERE / "cohort.py"), *archives,
                    "--output", str(pooled)], check=True)
    subprocess.run([sys.executable, str(HERE / "learning.py"), str(pooled)], check=True)
    with zipfile.ZipFile("Dutch_Campaign_Tables.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(pooled.rglob("*")):
            if path.is_file() and path.suffix in {".csv", ".json"}:
                z.write(path, arcname=str(path.relative_to(pooled)))
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
        f.write("Completed Dutch capture archives: " + str(len(archives)) + "\n\n")
        f.write((pooled / "learning_gate.json").read_text())

if __name__ == "__main__":
    main()
