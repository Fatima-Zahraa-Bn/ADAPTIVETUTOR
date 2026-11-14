# Architecture

## Design principles

1. **Separation of concerns** - mathematical verification (`analysis`), knowledge estimation (`learner`), pedagogical decision (`pedagogy`) and language generation (`llm`) are different packages with typed (Pydantic) contracts.
2. **The LLM never decides alone** - it cannot modify mastery, graph data or the policy, and cannot override the verifier. It receives the selected action and must perform exactly that action; its output is validated and replaced by a deterministic template on any failure.
3. **Replaceability** - the domain is JSON data; trackers share the `KnowledgeTracker` protocol; providers share the `LLMProvider` protocol; the policy takes a `PolicyContext` and returns an `ActionDecision`.
4. **Interpretability** - each decision carries `reason`, `target_concept`, `support_level`, `target_misconception` and a `rule_trace`.
5. **Safety** - student text is untrusted: bounded custom parser, no `eval`/`sympify` of raw text, size and depth limits.

## Data flow of one interaction (`TutorAgent.process_interaction`)

| Step | Component | Output |
|---|---|---|
| 0 | idempotency check on `interaction_id` | stored result returned if the id was already processed |
| 1 | retrieval: `PraxeologicalGraph.get_task`, `get_subgraph`, `SessionStore`, `LearnerRepository.get_state` | exercise, relevant subgraph, current equation, learner state |
| 2 | `ResponseAnalyzer.analyze(current_equation, message, original)` | `AnalysisResult` (type, correctness, misconceptions, concepts, evidence, confidence) |
| 3 | `LearnerRepository.apply_assessment` - only if `analysis.is_assessment_event` | updated mastery, misconception lifecycle, history rows; event id = `<interaction_id>:assessment` |
| 4 | `PedagogicalPolicy.decide(PolicyContext)` | `ActionDecision` |
| 5 | `TutorGenerator.generate(GenerationContext)` | prompt -> provider -> `ResponseValidator` -> message or fallback |
| 6 | persistence | `interactions` row (full JSON result), session state, timings |

## Package map

```
config/settings.py              environment configuration (.env), paths
config/prompts/                 tutor.txt (system C), analyzer.txt (restatement), baseline.txt (A/B)
src/adaptive_tutor/
  domain/models.py              NodeType, EdgeType, EDGE_SCHEMA (edge semantics), Task, Misconception, RemediationPlan, DomainSubgraph
  domain/repository.py          JSON loading into typed objects
  domain/graph.py               NetworkX MultiDiGraph + query API
  domain/validation.py          integrity checks at startup (types, completeness, DAG, maths of every task)
  analysis/math_verifier.py     safe parser, AST, linear terms, SymPy solution sets, canonical solver
  analysis/misconception_detector.py   bug library and diagnosis
  analysis/response_analyzer.py hybrid analysis -> AnalysisResult
  learner/models.py             LearnerState, MisconceptionRecord, KnowledgeTracker protocol
  learner/rule_based.py         heuristic tracker
  learner/bkt.py                Bayesian Knowledge Tracing
  learner/repository.py         persistence, assessment events, misconception lifecycle, history, reset, diagnostic init
  pedagogy/actions.py           PedagogicalAction, ActionDecision
  pedagogy/policy.py            PedagogicalPolicy (decision list), PolicyThresholds
  llm/provider.py               LLMProvider protocol, MockProvider, errors, factory
  llm/ollama_client.py          Ollama /api/chat client (stdlib only)
  llm/prompts.py                prompt builders, GenerationContext
  llm/validator.py              output schema and content validation, math-claim checker
  llm/generator.py              TutorGenerator, deterministic fallback templates
  tutoring/session.py           per (student, exercise) session state
  tutoring/agent.py             TutorAgent: the full pipeline
  evaluation/baselines.py       systems A, B, C
  evaluation/metrics.py         metrics + knowledge-tracking simulation
  evaluation/runner.py          experiment runner
  evaluation/reporting.py       tables, Plotly charts, Markdown report
  storage/schema.py, database.py  SQLite schema and wrapper
  logging_utils.py              JSON-lines structured logging
app/                            Streamlit UI (main + 4 pages + components)
experiments/                    build_scenarios.py, run_experiments.py, analyze_results.py
tests/                          pytest suite (mock LLM; live test optional)
```

## Persistence (SQLite)

`students`, `learner_states` (full JSON state), `interactions` (full result JSON per turn), `mastery_history`, `misconceptions`, `assessment_events` (primary key = event id -> idempotency) and the extension table `tutoring_sessions` (current equation, recent actions, consecutive errors, help requests).

## Interfaces

```python
class TutorAgent:
    def process_interaction(self, student_id: str, exercise_id: str, student_message: str,
                            interaction_id: str | None = None) -> dict: ...

class KnowledgeTracker(Protocol):
    name: str
    def initial(self, concept_id: str) -> float: ...
    def update(self, concept_id: str, prior: float, correct: bool) -> float: ...

class LLMProvider(Protocol):
    name: str; model: str
    def generate(self, request: LLMRequest) -> LLMResponse: ...
    def is_available(self) -> bool: ...
```
