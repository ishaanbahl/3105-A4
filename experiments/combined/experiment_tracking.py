"""Local experiment history; never used by the submitted model."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
FIELDS = (
    "run_id", "recorded_utc", "experiment", "configuration", "imported",
    "in_accuracy", "out_accuracy", "assignment_score", "fpr", "fnr", "tau",
    "selected_fpr_budget", "training_seconds", "wall_seconds", "sweep_seconds",
    "seed", "git_commit", "source_file", "history_file",
)


def _git(*args):
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), *args], text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def record_run(experiment, payload, output, *, source_file=None, imported=False):
    """Write a new immutable JSON and rebuild the derived CSV index.

    Backfills record capture time, not an invented original execution time.
    Raw payloads retain all candidates, settings, fingerprints and cache events.
    """
    output = Path(output)
    history = output / "history"
    history.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:8]
    source = Path(source_file) if source_file else None
    content_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    if imported:
        # Idempotent backfill: rerunning it does not duplicate identical results.
        for path in history.glob("*.json"):
            previous = json.loads(path.read_text())
            if previous["experiment"] == experiment and previous["content_sha256"] == content_hash:
                return path
    document = {
        "run_id": run_id, "recorded_utc": now.isoformat(),
        "experiment": experiment, "imported": imported,
        "execution_time_known": not imported,
        "content_sha256": content_hash,
        "source_file": str(source.relative_to(ROOT)) if source and source.is_relative_to(ROOT) else str(source or ""),
        "provenance": None if imported else {
            "git_commit": _git("rev-parse", "HEAD"),
            "git_status": _git("status", "--porcelain"),
            "a4codes_sha256": hashlib.sha256((ROOT / "A4codes.py").read_bytes()).hexdigest(),
            "runner_sha256": hashlib.sha256(Path(sys.argv[0]).read_bytes()).hexdigest()
            if Path(sys.argv[0]).is_file() else None,
            "command": sys.argv, "python": platform.python_version(),
        },
        "payload": payload,
    }
    path = history / f"{run_id}.json"
    with path.open("x") as stream:
        json.dump(document, stream, indent=2, default=str)
        stream.write("\n")
    rebuild_index(output)
    return path


def rebuild_index(output):
    """The JSON history is authoritative; the CSV is a regenerable convenience."""
    output = Path(output)
    temporary = output / "experiment_ledger.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for path in sorted((output / "history").glob("*.json")):
            doc = json.loads(path.read_text())
            payload = doc["payload"]
            if isinstance(payload, list):
                rows, metadata = payload, {}
            else:
                rows, metadata = payload.get("rows", [payload]), payload
            for result in rows:
                row = {key: result.get(key, "") for key in FIELDS}
                aliases = {
                    "in_accuracy": ("in_acc", "eval_in"),
                    "out_accuracy": ("out_acc", "eval_out"),
                    "assignment_score": ("score", "eval_score"),
                    "configuration": ("candidate", "strategy"),
                    "fpr": ("eval_fpr",), "fnr": ("eval_fnr",),
                    "selected_fpr_budget": ("selected_max_fpr", "max_fpr"),
                }
                for target, alternatives in aliases.items():
                    if row[target] == "":
                        row[target] = next(
                            (result[key] for key in alternatives if key in result), ""
                        )
                row.update(
                    run_id=doc["run_id"], recorded_utc=doc["recorded_utc"],
                    experiment=doc["experiment"], imported=doc["imported"],
                    seed=metadata.get("seed", result.get("seed", "")),
                    git_commit=(doc.get("provenance") or {}).get("git_commit", ""),
                    source_file=doc["source_file"], history_file=str(path.relative_to(output)),
                    training_seconds=result.get(
                        "training_seconds", result.get("train_seconds", result.get("required_fit_seconds", ""))
                    ),
                    wall_seconds=result.get("total_seconds", metadata.get("wall_seconds", "")),
                )
                writer.writerow(row)
    temporary.replace(output / "experiment_ledger.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--import-existing", action="store_true")
    args = parser.parse_args()
    output = ROOT / "results" / "combined"
    if args.import_existing:
        for source in sorted((ROOT / "results").rglob("*")):
            if not source.is_file() or source.suffix not in (".json", ".csv", ".md", ".txt"):
                continue
            if "history" in source.parts or ".cache" in source.parts or source.name == "experiment_ledger.csv":
                continue
            if source.suffix == ".csv" and source.with_suffix(".json").exists():
                continue  # preserve the richer JSON, not its duplicate CSV export
            if source.suffix == ".json":
                payload = json.loads(source.read_text())
            elif source.suffix == ".csv":
                with source.open(newline="") as stream:
                    payload = {"rows": list(csv.DictReader(stream))}
            else:
                payload = {"format": source.suffix[1:], "raw_text": source.read_text()}
            name = str(source.relative_to(ROOT / "results"))
            record_run(name, payload, output, source_file=source, imported=True)
    rebuild_index(output)


if __name__ == "__main__":
    main()
