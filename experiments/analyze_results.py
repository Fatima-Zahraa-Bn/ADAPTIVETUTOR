"""Regenerate the report/charts of a run and print the summary table.

    python experiments/analyze_results.py                 # latest run in results/
    python experiments/analyze_results.py results/<run_id>
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adaptive_tutor.evaluation.reporting import load_run, summary_table, write_report  # noqa: E402
from config.settings import RESULTS_DIR  # noqa: E402


def main() -> int:
    if len(sys.argv) > 1:
        run_dir = Path(sys.argv[1])
    else:
        runs = sorted(p for p in RESULTS_DIR.iterdir() if p.is_dir())
        if not runs:
            print("No runs in results/. Run experiments/run_experiments.py first.")
            return 1
        run_dir = runs[-1]
    report = write_report(run_dir)
    meta, metrics, _ = load_run(run_dir)
    print(meta["disclaimer"])
    print(summary_table(metrics).to_string(index=False))
    print(f"\nReport: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
