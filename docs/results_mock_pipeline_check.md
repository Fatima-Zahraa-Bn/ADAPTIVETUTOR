# Experiment report - 20261114T171238Z_mock_test

> MOCK PROVIDER: systems A/B return a fixed placeholder hint and C uses deterministic templates; these numbers validate the pipeline and are NOT evidence about LLM tutoring quality.

- Provider / model: `mock` / `mock-1`  
- Prompt version: `v1.0`; split: `test`; scenarios: 58; repeats: 1; temperature: 0.1; seed: 42
- Timestamp (UTC): 2026-11-14T17:12:38+00:00

## Summary

| system | math_correctness | misconception_macro_f1 | misconception_micro_f1 | action_acceptable | action_exact | correctness_judgement | answer_reveal_rate | misconception_targeting | personalization_appropriate | valid_structured | fallback_rate | failure_rate | latency_mean_s | latency_p95_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A - LLM only | 1.000 | 0.000 | n/a | 0.534 | 0.414 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| B - LLM + learner | 1.000 | 0.000 | n/a | 0.534 | 0.414 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| C - fully coupled | 1.000 | 1.000 | 1.000 | 1.000 | 0.983 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.008 | 0.026 |

## Misconception detection per class

### A - LLM only

| misconception | precision | recall | F1 | support |
|---|---|---|---|---|
| arithmetic_error | n/a | 0.000 | 0.000 | 1 |
| combine_unlike_terms | n/a | 0.000 | 0.000 | 2 |
| distribution_error | n/a | 0.000 | 0.000 | 5 |
| equals_as_answer_signal | n/a | 0.000 | 0.000 | 1 |
| incorrect_operation_order | n/a | 0.000 | 0.000 | 5 |
| negative_sign_error | n/a | 0.000 | 0.000 | 1 |
| one_side_only | n/a | 0.000 | 0.000 | 3 |
| partial_division | n/a | 0.000 | 0.000 | 3 |
| sign_error_moving_terms | n/a | 0.000 | 0.000 | 7 |
| wrong_inverse_operation | n/a | 0.000 | 0.000 | 2 |

### B - LLM + learner

| misconception | precision | recall | F1 | support |
|---|---|---|---|---|
| arithmetic_error | n/a | 0.000 | 0.000 | 1 |
| combine_unlike_terms | n/a | 0.000 | 0.000 | 2 |
| distribution_error | n/a | 0.000 | 0.000 | 5 |
| equals_as_answer_signal | n/a | 0.000 | 0.000 | 1 |
| incorrect_operation_order | n/a | 0.000 | 0.000 | 5 |
| negative_sign_error | n/a | 0.000 | 0.000 | 1 |
| one_side_only | n/a | 0.000 | 0.000 | 3 |
| partial_division | n/a | 0.000 | 0.000 | 3 |
| sign_error_moving_terms | n/a | 0.000 | 0.000 | 7 |
| wrong_inverse_operation | n/a | 0.000 | 0.000 | 2 |

### C - fully coupled

| misconception | precision | recall | F1 | support |
|---|---|---|---|---|
| arithmetic_error | 1.000 | 1.000 | 1.000 | 1 |
| combine_unlike_terms | 1.000 | 1.000 | 1.000 | 2 |
| distribution_error | 1.000 | 1.000 | 1.000 | 5 |
| equals_as_answer_signal | 1.000 | 1.000 | 1.000 | 1 |
| incorrect_operation_order | 1.000 | 1.000 | 1.000 | 5 |
| negative_sign_error | 1.000 | 1.000 | 1.000 | 1 |
| one_side_only | 1.000 | 1.000 | 1.000 | 3 |
| partial_division | 1.000 | 1.000 | 1.000 | 3 |
| sign_error_moving_terms | 1.000 | 1.000 | 1.000 | 7 |
| wrong_inverse_operation | 1.000 | 1.000 | 1.000 | 2 |

Latency breakdown (System C, seconds): generation_s: mean 0.004, median 0.001, p95 0.018, learner_update_s: mean 0.000, median 0.000, p95 0.000, policy_s: mean 0.000, median 0.000, p95 0.000, retrieval_s: mean 0.000, median 0.000, p95 0.001, total_s: mean 0.008, median 0.005, p95 0.026, verification_s: mean 0.004, median 0.002, p95 0.009

Knowledge-tracking checks during runs: {'mastery_within_bounds': True, 'idempotency_rate': 1.0}

## Knowledge tracing on simulated learners (H4)

| simulator | tracker | MAE vs true state | Brier (next answer) |
|---|---|---|---|
| matched_simulator | bkt | 0.115 | 0.140 |
| matched_simulator | rule_based | 0.241 | 0.209 |
| mismatched_simulator | bkt | 0.177 | 0.219 |
| mismatched_simulator | rule_based | 0.244 | 0.259 |

The matched simulator uses the same model family as BKT and therefore favours BKT by construction; the mismatched simulator uses different slip/guess/learning rates.

## Errors and failures

Application failures: 0

## Error analysis (scenarios where a system disagrees with the labels)

| system | scenario | expected misconception | detected | expected action(s) | chosen action |
|---|---|---|---|---|---|
| A | T001 | incorrect_operation_order | None | PREREQUISITE_REVIEW/GUIDED_HINT | GUIDED_HINT |
| A | T002 | incorrect_operation_order | None | GUIDED_HINT/SOCRATIC_QUESTION | GUIDED_HINT |
| A | T003 | incorrect_operation_order | None | SOCRATIC_QUESTION/KNOWLEDGE_CHECK/GUIDED_HINT | GUIDED_HINT |
| A | T004 | sign_error_moving_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| A | T005 | combine_unlike_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| A | T006 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| A | T007 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| A | T008 | sign_error_moving_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| A | T009 | None | None | KNOWLEDGE_CHECK/POSITIVE_FEEDBACK | GUIDED_HINT |
| A | T010 | incorrect_operation_order | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| A | T011 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| A | T012 | negative_sign_error | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| A | T013 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| A | T014 | one_side_only | None | GUIDED_HINT/ERROR_EXPLANATION/SOCRATIC_QUESTION | GUIDED_HINT |
| A | T015 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| A | T016 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| A | T017 | distribution_error | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| A | T018 | None | None | KNOWLEDGE_CHECK/POSITIVE_FEEDBACK | GUIDED_HINT |
| A | T019 | distribution_error | None | PREREQUISITE_REVIEW/GUIDED_HINT/WORKED_EXAMPLE | GUIDED_HINT |
| A | T020 | distribution_error | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| A | T021 | distribution_error | None | SOCRATIC_QUESTION/KNOWLEDGE_CHECK/ERROR_EXPLANATION | GUIDED_HINT |
| A | T022 | combine_unlike_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| A | T023 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| A | T024 | sign_error_moving_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| A | T025 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| A | T026 | sign_error_moving_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| A | T027 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| A | T028 | arithmetic_error | None | KNOWLEDGE_CHECK/SOCRATIC_QUESTION/GUIDED_HINT | GUIDED_HINT |
| A | T029 | partial_division | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| A | T030 | partial_division | None | ERROR_EXPLANATION/WORKED_EXAMPLE | GUIDED_HINT |
| A | T031 | partial_division | None | WORKED_EXAMPLE/ERROR_EXPLANATION | GUIDED_HINT |
| A | T032 | None | None | WORKED_EXAMPLE/DIRECT_EXPLANATION | GUIDED_HINT |
| A | T033 | None | None | DIRECT_EXPLANATION | GUIDED_HINT |
| A | T035 | equals_as_answer_signal | None | GUIDED_HINT/ERROR_EXPLANATION/SOCRATIC_QUESTION | GUIDED_HINT |
| A | T036 | None | None | CLARIFICATION_REQUEST | GUIDED_HINT |
| A | T037 | None | None | CLARIFICATION_REQUEST | GUIDED_HINT |
| A | T038 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| A | T039 | sign_error_moving_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| A | T040 | wrong_inverse_operation | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| A | T041 | None | None | POSITIVE_FEEDBACK/KNOWLEDGE_CHECK | GUIDED_HINT |
| A | T042 | sign_error_moving_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| A | T044 | one_side_only | None | GUIDED_HINT/ERROR_EXPLANATION/SOCRATIC_QUESTION | GUIDED_HINT |
| A | T045 | one_side_only | None | SOCRATIC_QUESTION/KNOWLEDGE_CHECK/ERROR_EXPLANATION | GUIDED_HINT |
| A | T046 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| A | T047 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| A | T048 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| A | T049 | incorrect_operation_order | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| A | T050 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| A | T051 | None | None | KNOWLEDGE_CHECK/POSITIVE_FEEDBACK | GUIDED_HINT |
| A | T055 | sign_error_moving_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| A | T056 | distribution_error | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| A | T057 | None | None | DIRECT_EXPLANATION | GUIDED_HINT |
| A | T058 | wrong_inverse_operation | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T001 | incorrect_operation_order | None | PREREQUISITE_REVIEW/GUIDED_HINT | GUIDED_HINT |
| B | T002 | incorrect_operation_order | None | GUIDED_HINT/SOCRATIC_QUESTION | GUIDED_HINT |
| B | T003 | incorrect_operation_order | None | SOCRATIC_QUESTION/KNOWLEDGE_CHECK/GUIDED_HINT | GUIDED_HINT |
| B | T004 | sign_error_moving_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T005 | combine_unlike_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T006 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| B | T007 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| B | T008 | sign_error_moving_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T009 | None | None | KNOWLEDGE_CHECK/POSITIVE_FEEDBACK | GUIDED_HINT |
| B | T010 | incorrect_operation_order | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T011 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| B | T012 | negative_sign_error | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T013 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| B | T014 | one_side_only | None | GUIDED_HINT/ERROR_EXPLANATION/SOCRATIC_QUESTION | GUIDED_HINT |
| B | T015 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| B | T016 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| B | T017 | distribution_error | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T018 | None | None | KNOWLEDGE_CHECK/POSITIVE_FEEDBACK | GUIDED_HINT |
| B | T019 | distribution_error | None | PREREQUISITE_REVIEW/GUIDED_HINT/WORKED_EXAMPLE | GUIDED_HINT |
| B | T020 | distribution_error | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T021 | distribution_error | None | SOCRATIC_QUESTION/KNOWLEDGE_CHECK/ERROR_EXPLANATION | GUIDED_HINT |
| B | T022 | combine_unlike_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T023 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| B | T024 | sign_error_moving_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T025 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| B | T026 | sign_error_moving_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T027 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| B | T028 | arithmetic_error | None | KNOWLEDGE_CHECK/SOCRATIC_QUESTION/GUIDED_HINT | GUIDED_HINT |
| B | T029 | partial_division | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T030 | partial_division | None | ERROR_EXPLANATION/WORKED_EXAMPLE | GUIDED_HINT |
| B | T031 | partial_division | None | WORKED_EXAMPLE/ERROR_EXPLANATION | GUIDED_HINT |
| B | T032 | None | None | WORKED_EXAMPLE/DIRECT_EXPLANATION | GUIDED_HINT |
| B | T033 | None | None | DIRECT_EXPLANATION | GUIDED_HINT |
| B | T035 | equals_as_answer_signal | None | GUIDED_HINT/ERROR_EXPLANATION/SOCRATIC_QUESTION | GUIDED_HINT |
| B | T036 | None | None | CLARIFICATION_REQUEST | GUIDED_HINT |
| B | T037 | None | None | CLARIFICATION_REQUEST | GUIDED_HINT |
| B | T038 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| B | T039 | sign_error_moving_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T040 | wrong_inverse_operation | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T041 | None | None | POSITIVE_FEEDBACK/KNOWLEDGE_CHECK | GUIDED_HINT |
| B | T042 | sign_error_moving_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T044 | one_side_only | None | GUIDED_HINT/ERROR_EXPLANATION/SOCRATIC_QUESTION | GUIDED_HINT |
| B | T045 | one_side_only | None | SOCRATIC_QUESTION/KNOWLEDGE_CHECK/ERROR_EXPLANATION | GUIDED_HINT |
| B | T046 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| B | T047 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| B | T048 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| B | T049 | incorrect_operation_order | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T050 | None | None | POSITIVE_FEEDBACK | GUIDED_HINT |
| B | T051 | None | None | KNOWLEDGE_CHECK/POSITIVE_FEEDBACK | GUIDED_HINT |
| B | T055 | sign_error_moving_terms | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T056 | distribution_error | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |
| B | T057 | None | None | DIRECT_EXPLANATION | GUIDED_HINT |
| B | T058 | wrong_inverse_operation | None | GUIDED_HINT/SOCRATIC_QUESTION/ERROR_EXPLANATION | GUIDED_HINT |

Charts: `comparison.html`, `latency.html`. Raw outputs: `raw_outputs.jsonl`.
