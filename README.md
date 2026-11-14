# AdaptiveTutor

**Adaptive LLM-based tutoring through learner modeling and praxeological knowledge representation** - a research-oriented, modular and reproducible prototype (Python 3.11+, open-source tools only, no paid API, no GPU required).

> Research question: *How can an LLM-based tutoring agent dynamically adapt its pedagogical interventions by coupling an evolving learner model with an explicit praxeological representation of domain knowledge?*

AdaptiveTutor is **not** a generic chatbot. Mathematical verification, knowledge estimation, pedagogical decision-making and language generation are separate, typed, independently testable components. The LLM only *phrases* an intervention that deterministic components have already chosen, and its output is validated before it reaches the student.

Initial domain: first-degree linear equations in one unknown, from `x + 5 = 12` to `4(x + 2) = 20` (plus a few "variables on both sides" extensions). The domain is data-driven (`data/domain/*.json`) and can be replaced without changing the architecture.

---

## Architecture

```
Student interface -> Interaction manager (TutorAgent) -> Response analyzer
                          |                                  |  (SymPy verification + bug library,
                    Learner model (BKT / rule-based)         |   optional LLM restatement, re-verified)
                          |                         Praxeological graph (NetworkX)
                          +---------------+------------------+
                                          |
                                Pedagogical policy (rules, rationale, trace)
                                          |
                                LLM generator (Ollama | mock)  <- prompt = instructions + exercise + message
                                          |                       + domain subgraph + learner summary + action
                                Response validator (schema, action, answer leak, contradictions, math claims)
                                          |                 \-> deterministic template fallback
                                Feedback + persisted state update (SQLite, idempotent events)
```

| Module | Package | Role |
|---|---|---|
| A - Praxeological domain model | `src/adaptive_tutor/domain` | Typed ATD graph `[T / tau / theta / Theta]` + concepts + misconceptions, integrity validation, query API, per-exercise subgraph retrieval |
| B - Dynamic learner model | `src/adaptive_tutor/learner` | Rule-based scores and Bayesian Knowledge Tracing, misconception lifecycle, SQLite persistence, history, reset, idempotency |
| C - Response analysis | `src/adaptive_tutor/analysis` | Safe parser, SymPy verification, canonical solver, bug-library misconception diagnosis, Pydantic `AnalysisResult` |
| D - Pedagogical policy | `src/adaptive_tutor/pedagogy` | 8 (+1) explicit actions, interpretable decision list with reason, target concept, support level and rule trace |
| E - LLM integration | `src/adaptive_tutor/llm` | Provider abstraction (Ollama default, offline mock), prompt builder, structured JSON output, validator, fallback templates |
| Pipeline | `src/adaptive_tutor/tutoring` | `TutorAgent.process_interaction(student_id, exercise_id, student_message) -> dict` |
| Evaluation | `src/adaptive_tutor/evaluation` | Systems A/B/C, metrics, runner, reports and charts |
| UI | `app/` | Streamlit: tutoring, learner dashboard, knowledge-graph explorer, research dashboard |

Guide en français (PDF) : [docs/guide_fr/AdaptiveTutor_Guide_FR.pdf](docs/guide_fr/AdaptiveTutor_Guide_FR.pdf)

Details: [docs/architecture.md](docs/architecture.md) · [docs/mathematical_models.md](docs/mathematical_models.md) · [docs/methodology.md](docs/methodology.md) · [docs/experimental_protocol.md](docs/experimental_protocol.md) · [docs/limitations.md](docs/limitations.md) · [docs/research_report.md](docs/research_report.md)

## Mathematics in one paragraph

Student input is parsed by a bounded recursive-descent parser (no `eval`, no `sympify` on raw text) into an AST that keeps bracket structure, then converted to exact SymPy expressions. A step is **valid** iff the new linear equation has the same solution set as the current one; it is **progress** if fewer canonical solution steps remain. Invalid steps are matched against a **bug library** of buggy transformations (each tied to a misconception) applied to every state of the canonical solution path. Knowledge is tracked per concept with **BKT**: `P(L|correct) = P(L)(1-S) / [P(L)(1-S) + (1-P(L))G]`, `P(L|wrong) = P(L)S / [P(L)S + (1-P(L))(1-G)]`, `P(L_next) = P(L|obs) + (1-P(L|obs))T`, with fixed, **uncalibrated** prototype parameters.

## Setup

Linux / macOS:

```bash
git clone https://github.com/Fatima-Zahraa-Bn/ADAPTIVETUTOR.git adaptive-tutor && cd adaptive-tutor
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env
```

Windows PowerShell:

```powershell
git clone https://github.com/Fatima-Zahraa-Bn/ADAPTIVETUTOR.git adaptive-tutor; cd adaptive-tutor
py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt; pip install -e .
Copy-Item .env.example .env
```

### Local LLM (optional but needed for live experiments)

```bash
# install Ollama from https://ollama.com, then:
ollama pull llama3.2:3b
ollama serve            # if not already running as a service
```

Configuration (`.env`):

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` or `mock` (offline deterministic templates; not an LLM) |
| `LLM_MODEL` | `llama3.2:3b` | any Ollama model tag |
| `LLM_BASE_URL` | `http://localhost:11434` | Ollama server |
| `LLM_TEMPERATURE` / `LLM_SEED` | `0.1` / `42` | low temperature, seeded |
| `KNOWLEDGE_TRACKER` | `bkt` | `bkt` or `rule_based` |
| `DATABASE_PATH` | `data/adaptive_tutor.db` | SQLite file |

If Ollama is not reachable the app keeps working: every response falls back to the deterministic templates, and the UI says so.

## Run, test, experiment

```bash
streamlit run app/main.py                                    # the app
pytest                                                       # 135 tests (live Ollama test skipped)
ADAPTIVE_TUTOR_LIVE_TESTS=1 pytest -m live                   # optional live test
python experiments/build_scenarios.py                        # regenerate the scenario files
python experiments/run_experiments.py --provider mock --split test       # pipeline check, no LLM
python experiments/run_experiments.py --provider ollama --model llama3.2:3b --split test --repeats 3
python experiments/analyze_results.py                        # re-create report/charts of the latest run
```

Each run writes `results/<run_id>/` with `config.json` (model, prompt version, settings, timestamp), `raw_outputs.jsonl`, `metrics.json`, `summary.csv`, `report.md`, `comparison.html`, `latency.html`.

## Metrics

Mathematical correctness of tutor messages, misconception detection (precision/recall/F1 per class, macro and micro), pedagogical action accuracy (exact and "acceptable set"), correctness-judgement accuracy, answer-reveal violations, misconception targeting, personalization sensitivity on paired scenarios, knowledge-tracking checks (bounds, idempotency, synthetic-state estimation error), latency (mean/median/p95, broken down into retrieval, verification, learner update, policy, generation) and reliability (valid structured output, fallback rate, invalid-math rate, failures). See [docs/methodology.md](docs/methodology.md).

## Actual results so far

**No live-LLM experiment has been run yet**: the build environment had no Ollama server and no way to download a model. The only results available are a **mock pipeline check** ([docs/results_mock_pipeline_check.md](docs/results_mock_pipeline_check.md)): with the mock provider, systems A and B return a fixed placeholder hint, so their scores say nothing about LLMs, and system C's 100 % acceptable-action and F1 = 1.0 on the test split measure *fidelity of the implementation to the hand-written labels*, which were written by the same designers as the policy. These numbers must not be read as evidence for H1-H4.

One result does not depend on an LLM: on simulated learners, BKT tracked the hidden knowledge state more closely than the rule-based scores (MAE 0.115 vs 0.241 with a simulator matching BKT's assumptions, 0.177 vs 0.244 with mismatched parameters). The first comparison favours BKT by construction.

To obtain real A/B/C numbers, run the Ollama command above; the runner refuses to start if the model is unreachable instead of silently falling back.

## Acceptance criteria status

| Criterion | Status |
|---|---|
| App starts; synthetic student created; exercise selected | Done (checked headless with Playwright) |
| Response analysis and independent math verification | Done, tested |
| Learner state updates only after valid assessment events | Done, tested |
| Domain graph retrieves relevant justified knowledge | Done, tested |
| Policy returns action with rationale; LLM feedback validated | Done; validated with mock + fallback; **live Ollama generation not exercised in this environment** |
| Interactions persist; progress visualized | Done |
| Three baselines and runnable scenarios | Done (79 scenarios: 21 dev, 58 test) |
| Metrics export; tests pass; methodology documented | Done |
| Demo works without paid services | Done |

## Limitations and extensions

Synthetic scenarios test engineering behaviour, not learning gains; BKT parameters are not fitted; the policy thresholds are heuristics; the answer/math validator is heuristic; labels were written by the designers. See [docs/limitations.md](docs/limitations.md). Possible extensions (Deep Knowledge Tracing, RL policies, GNNs with a specific hypothesis, RAG over validated resources, real learner studies) are discussed in the research report.

## License

MIT - see [LICENSE](LICENSE).
