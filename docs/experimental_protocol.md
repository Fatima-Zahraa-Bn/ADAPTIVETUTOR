# Experimental protocol

1. **Environment.** Python 3.11+, `pip install -r requirements.txt && pip install -e .`. Record the commit hash.
2. **Model.** `ollama pull <model>` (default `llama3.2:3b`); keep Ollama's version (`ollama --version`).
3. **Scenarios.** `python experiments/build_scenarios.py` (deterministic). Use `--split dev` while developing; run `--split test` only for reporting.
4. **Run.** `python experiments/run_experiments.py --provider ollama --model <model> --split test --repeats 3`. The runner first checks that the model is available and aborts with instructions otherwise (no silent fallback, no fabricated outcomes).
5. **Initialisation.** For every scenario and system, a fresh in-memory database and an equivalent synthetic learner (same profile and history) are created.
6. **Stored per response:** system, scenario id, repeat, message, action, detected misconception, correctness judgement, reveal flag, math errors, structured-output validity, fallback use, failure, per-stage latency, decision rationale and rule trace (C), raw model text (A/B).
7. **Stored per run (`config.json`):** run id, UTC timestamp, provider, model, prompt version, temperature, seed, max tokens, repeats, tracker, Python version, number of scenarios, mock flag and disclaimer.
8. **Metrics and charts:** `metrics.json`, `summary.csv`, `report.md`, `comparison.html`, `latency.html`; regenerate with `python experiments/analyze_results.py results/<run_id>`.
9. **Settings.** Temperature 0.1, seed 42 (Ollama `options.seed`), JSON mode, identical across systems. With repeats > 1, report the spread across repeats.
10. **Reporting rules.** Report every run that was executed; keep mock runs labelled as pipeline checks; state the model and version with every number; never call scenario scores learning gains.

## Pipeline check without an LLM

`python experiments/run_experiments.py --provider mock --split test` - verifies that every component, metric and report works. With the mock provider, A/B produce a fixed placeholder and C uses its templates, so the numbers are not evidence about tutoring quality.
