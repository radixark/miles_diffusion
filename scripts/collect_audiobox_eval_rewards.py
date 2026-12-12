"""Extract the AudioBox test-reward curve from a run's MILES_METRICS_JSONL.

    python3 scripts/collect_audiobox_eval_rewards.py <run-dir>/metrics.jsonl

Writes `<run-dir>/eval_rewards.jsonl` (one row per eval step) and `<run-dir>/eval_rewards.csv`.
"""

import csv
import json
import sys
from pathlib import Path

_FIELDS = ("step", "reward")


def collect(metrics_path: Path) -> list[dict]:
    rows = []
    with metrics_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            metrics = json.loads(line)
            if metrics.get("step_key") != "eval/step" or "eval/step" not in metrics:
                continue
            rows.append({"step": metrics["eval/step"], "reward": metrics.get("eval/audiobox_val")})
    return sorted(rows, key=lambda row: row["step"])


def main() -> None:
    metrics_path = Path(sys.argv[1])
    rows = collect(metrics_path)
    out_dir = metrics_path.parent
    with (out_dir / "eval_rewards.jsonl").open("w") as f:
        f.writelines(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    with (out_dir / "eval_rewards.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} eval steps -> {out_dir}/eval_rewards.{{jsonl,csv}}")
    for row in rows:
        print(" ".join(f"{field}={row[field]}" for field in _FIELDS if row[field] is not None))


if __name__ == "__main__":
    main()
