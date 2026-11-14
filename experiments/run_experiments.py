"""Run the A/B/C comparison on the synthetic scenarios.

Examples
--------
Pipeline check without any LLM (always works, NOT evidence about LLM quality):
    python experiments/run_experiments.py --provider mock --split test

Live comparison with a local Ollama model:
    ollama pull llama3.2:3b
    python experiments/run_experiments.py --provider ollama --model llama3.2:3b --split test --repeats 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adaptive_tutor.evaluation.runner import ExperimentConfig, ExperimentRunner, ProviderUnavailableError  # noqa: E402
from adaptive_tutor.logging_utils import configure_logging  # noqa: E402
from config.settings import get_settings  # noqa: E402


def main() -> int:
    s = get_settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--systems", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    p.add_argument("--provider", choices=["mock", "ollama"], default=s.llm.provider)
    p.add_argument("--model", default=s.llm.model)
    p.add_argument("--base-url", default=s.llm.base_url)
    p.add_argument("--temperature", type=float, default=s.llm.temperature)
    p.add_argument("--seed", type=int, default=s.llm.seed)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--tracker", choices=["bkt", "rule_based"], default=s.knowledge_tracker)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--scenarios", nargs="*", default=None, help="restrict to these scenario ids")
    a = p.parse_args()
    configure_logging("WARNING")
    cfg = ExperimentConfig(split=a.split, systems=a.systems, provider=a.provider,
                           model="mock-1" if a.provider == "mock" else a.model, base_url=a.base_url,
                           temperature=a.temperature, seed=a.seed, repeats=a.repeats, tracker=a.tracker,
                           timeout_seconds=a.timeout, scenario_ids=a.scenarios)
    try:
        out = ExperimentRunner(cfg).run()
    except ProviderUnavailableError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Results written to {out}")
    print((out / "report.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
