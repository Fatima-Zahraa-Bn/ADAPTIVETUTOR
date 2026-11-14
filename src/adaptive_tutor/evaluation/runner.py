"""Experiment runner: run systems A/B/C over a scenario split and store everything."""

from __future__ import annotations

import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from adaptive_tutor.domain.graph import PraxeologicalGraph
from adaptive_tutor.evaluation.baselines import CoupledSystem, LLMLearnerSystem, LLMOnlySystem, TutoringSystem
from adaptive_tutor.learner.bkt import BKTParams
from adaptive_tutor.evaluation.metrics import compute_all, simulate_knowledge_tracking
from adaptive_tutor.llm.prompts import PROMPT_VERSION
from adaptive_tutor.llm.provider import LLMProvider, MockProvider, create_provider
from config.settings import DOMAIN_DIR, EVALUATION_DIR, RESULTS_DIR, Settings, get_settings

logger = logging.getLogger(__name__)


class ProviderUnavailableError(RuntimeError):
    pass


class ExperimentConfig(BaseModel):
    split: str = "test"
    systems: list[str] = ["A", "B", "C"]
    provider: str = "mock"
    model: str = "mock-1"
    base_url: str = "http://localhost:11434"
    temperature: float = 0.1
    seed: int = 42
    max_tokens: int = 400
    timeout_seconds: float = 120.0
    repeats: int = 1
    tracker: str = "bkt"
    scenario_ids: list[str] | None = None


def load_scenarios(split: str) -> list[dict]:
    name = {"dev": "development_scenarios.json", "test": "test_scenarios.json"}[split]
    return json.loads((EVALUATION_DIR / name).read_text(encoding="utf-8"))["scenarios"]


class ExperimentRunner:
    def __init__(self, config: ExperimentConfig, provider: LLMProvider | None = None,
                 graph: PraxeologicalGraph | None = None, results_dir: Path | None = None) -> None:
        self.config = config
        base = get_settings()
        llm = base.llm.model_copy(update={"provider": config.provider, "model": config.model, "base_url": config.base_url,
                                          "temperature": config.temperature, "seed": config.seed,
                                          "max_tokens": config.max_tokens, "timeout_seconds": config.timeout_seconds})
        self.settings = Settings(llm=llm, knowledge_tracker=config.tracker, database_path=base.database_path)  # type: ignore[arg-type]
        self.provider = provider or create_provider(config.provider, config.model, config.base_url, config.timeout_seconds)
        self.graph = graph or PraxeologicalGraph.from_directory(DOMAIN_DIR)
        self.results_dir = results_dir or RESULTS_DIR

    def _systems(self) -> list[TutoringSystem]:
        table = {"A": LLMOnlySystem, "B": LLMLearnerSystem}
        out: list[TutoringSystem] = []
        for s in self.config.systems:
            if s == "C":
                out.append(CoupledSystem(self.provider, self.graph, self.settings, tracker=self.config.tracker))
            else:
                out.append(table[s](self.provider, self.graph, self.settings))
        return out

    def run(self) -> Path:
        if not isinstance(self.provider, MockProvider) and not self.provider.is_available():
            raise ProviderUnavailableError(
                f"LLM provider '{self.config.provider}' with model '{self.config.model}' is not available at "
                f"{self.config.base_url}. Start Ollama and pull the model (e.g. `ollama pull {self.config.model}`), "
                "or run with --provider mock for a pipeline-only check.")
        scenarios = load_scenarios(self.config.split)
        if self.config.scenario_ids:
            scenarios = [s for s in scenarios if s["scenario_id"] in self.config.scenario_ids]
        by_id = {s["scenario_id"]: s for s in scenarios}
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{self.config.provider}_{self.config.split}"
        out_dir = self.results_dir / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "run_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config": self.config.model_dump(),
            "provider": self.provider.name, "model": self.provider.model,
            "prompt_version": PROMPT_VERSION,
            "python": platform.python_version(),
            "n_scenarios": len(scenarios),
            "is_mock": isinstance(self.provider, MockProvider),
            "disclaimer": ("MOCK PROVIDER: systems A/B return a fixed placeholder hint and C uses deterministic templates; "
                           "these numbers validate the pipeline and are NOT evidence about LLM tutoring quality.")
            if isinstance(self.provider, MockProvider) else
            "Synthetic scenarios test engineering behaviour and response quality; they do not measure learning gains.",
        }
        (out_dir / "config.json").write_text(json.dumps(meta, indent=2))
        outputs: list[dict[str, Any]] = []
        with (out_dir / "raw_outputs.jsonl").open("w", encoding="utf-8") as fh:
            for system in self._systems():
                for repeat in range(self.config.repeats):
                    for sc in scenarios:
                        o = system.run(sc, repeat=repeat).model_dump()
                        o["scenario_category"] = sc["category"]
                        outputs.append(o)
                        fh.write(json.dumps(o) + "\n")
                logger.info("system_done", extra={"system": system.name})
        metrics = {s: compute_all([o for o in outputs if o["system"] == s], by_id) for s in self.config.systems}
        metrics["_knowledge_tracking_simulation"] = {
            "matched_simulator": simulate_knowledge_tracking(seed=self.config.seed),
            "mismatched_simulator": simulate_knowledge_tracking(
                seed=self.config.seed + 1,
                true_params=BKTParams(p_init=0.5, p_transit=0.05, p_slip=0.2, p_guess=0.3)),
        }
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        from adaptive_tutor.evaluation.reporting import write_report

        write_report(out_dir)
        return out_dir
