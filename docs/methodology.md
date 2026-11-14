# Methodology

## Hypotheses (claims to test, not conclusions)

* **H1** Explicit coupling improves pedagogical relevance versus LLM-only.
* **H2** Coupling produces more appropriate differentiation across learner states.
* **H3** Explicit knowledge and deterministic verification reduce mathematical errors.
* **H4** Explicit learner modelling improves consistency of estimated state tracking.

## Compared systems

| System | Information and control |
|---|---|
| A - LLM only | exercise, student message, short conversation history; strong baseline prompt (`config/prompts/baseline.txt`); the LLM diagnoses, decides and phrases |
| B - LLM + learner | A + explicit learner-state summary built from the same synthetic profile C uses; no graph, no verifier, no policy |
| C - fully coupled | verifier + bug library + BKT learner model + praxeological subgraph + rule policy; LLM phrases the chosen action; validator + fallback |

Same provider, model, temperature (0.1), seed (42) and token limit for all systems. To make outputs scorable with the same metrics, A and B receive the output *vocabulary* (action names and misconception ids, without definitions) and must answer in JSON (`message`, `action`, `detected_misconception`, `student_is_correct`, `reveals_final_answer`). This is a documented design choice: it gives A/B a label set but none of the domain knowledge (definitions, justifications, remediation) that C uses.

## Synthetic dataset

79 hand-written scenarios (`experiments/build_scenarios.py` -> `data/evaluation/`): 21 development and 58 test, kept separate. Coverage: correct steps and final answers (including alternative valid paths such as dividing by the bracket factor first), all 11 misconceptions, partially correct steps, ambiguous and unsupported input, help requests (hint / explanation / example, English and French), repeated errors, repeated misconceptions, repeated help, strategy statements, and **7 personalization groups** where the exercise and message are identical but the learner profile or history differs.

Labels per scenario: expected correctness, expected misconception, expected action plus an *acceptable* set, expected properties (`mathematically_correct`, `reveals_final_answer`, `targets_misconception`). Labels were written manually; they were not produced by running the system, and no LLM is used as ground truth.

**Important caveat.** The expected actions follow the intended pedagogical design, which is the same design the policy implements. For System C, action accuracy therefore measures *implementation fidelity*, not pedagogical optimality; for A/B it measures agreement with that design. Independent expert labelling is future work.

**Development-set use.** The dev split revealed one policy flaw (S002/S006/S016): an error lowered both the target concept and its prerequisite, which then counted as a "weak prerequisite" and triggered an unwanted prerequisite review. The same flaw also appeared on test scenarios in that first run (both splits were run together during development). The fix (prerequisites implicated by the same response are excluded) is a general rule, not a per-scenario adjustment, and no label was changed, but the test split can no longer be considered completely untouched; a fresh, independently written test split is recommended before reporting final results.

## Metrics

| Metric | Definition |
|---|---|
| Mathematical correctness | responses without detected math errors / evaluated responses (heuristic checker, see mathematical_models.md §6) |
| Misconception detection | precision, recall, F1 per class; macro-F1 over classes with support; micro P/R/F1 |
| Action accuracy | `acceptable`: action in the acceptable set; `exact`: equals the expected action |
| Correctness judgement | agreement with the correct/incorrect label |
| Answer-reveal rate | responses stating the exercise solution where not allowed |
| Misconception targeting | the targeted/detected misconception equals the expected one |
| Personalization sensitivity | over pairs in the same group whose expected actions differ: fraction where the system's actions differ (`differentiation_rate`) and where both are acceptable (`appropriate_differentiation_rate`) - interventions, not wording |
| Knowledge tracking | bounds, idempotency of replayed interactions, and estimation error on simulated learners |
| Latency | mean, median, p95 of total and per stage (retrieval, verification, learner update, policy, generation) |
| Reliability | valid structured output, fallback rate, invalid-math rate, application failures |

## Knowledge-tracking simulation (H4)

200 simulated learners x 20 opportunities; each has a hidden known/unknown state evolving with learning probability T and producing correct answers with probability 1-S (known) or G (unknown). Trackers see only outcomes. We report MAE between the estimate and the true state, and the Brier score of next-answer predictions, under a simulator matching BKT's default parameters and a mismatched one (`P(L0)=0.5, T=0.05, S=0.2, G=0.3`).

Synthetic scenarios test engineering behaviour and response quality; they do **not** establish learning gains, which require studies with real learners.
