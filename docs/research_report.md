# AdaptiveTutor: Coupling a Learner Model and a Praxeological Knowledge Graph with an LLM for Adaptive Tutoring of Linear Equations

*Research prototype report. Status markers: **[implemented]**, **[tested]** (automated tests), **[proposed]** (not done), **[empirical]** (measured result).*

## Abstract

We present AdaptiveTutor, an open-source prototype in which a large language model (LLM) phrases tutoring interventions selected by explicit components: a safe symbolic verifier with a bug library of misconceptions, a Bayesian Knowledge Tracing (BKT) learner model, a knowledge graph structured by the Anthropological Theory of the Didactic (ATD), and an interpretable rule-based pedagogical policy. Generated messages are validated (schema, action, answer leakage, contradictions, mathematical claims) and replaced by deterministic templates on failure. We define three systems (LLM only, LLM + learner state, fully coupled), 79 hand-labelled synthetic scenarios and a set of metrics. In this build, only a mock pipeline check and a knowledge-tracing simulation could be run: the pipeline works end to end with no failures, and on simulated learners BKT estimated the hidden state more accurately than a rule-based score (MAE 0.115 vs 0.241; 0.177 vs 0.244 with a mismatched simulator). The comparison of A/B/C with a real LLM (H1-H3) is fully scripted but not yet executed.

## 1. Introduction

LLMs produce fluent explanations but can be mathematically wrong, reveal answers, ignore the learner's history, and make pedagogical choices that are hard to inspect. Intelligent tutoring systems (ITS), conversely, rely on explicit domain, learner and pedagogical models. AdaptiveTutor explores a hybrid: keep diagnosis, knowledge estimation and decisions explicit and testable, and use the LLM only for language.

## 2. Research problem

How can an LLM-based tutoring agent dynamically adapt its pedagogical interventions by coupling an evolving learner model with an explicit praxeological representation of domain knowledge? We operationalise this as hypotheses H1-H4 (see methodology).

## 3. Related concepts

* **ATD praxeologies** (Chevallard, 1999): `[T / tau / theta / Theta]` - task types, techniques, technologies (justifying discourse), theories.
* **Knowledge tracing**: BKT (Corbett & Anderson, 1995); extensions such as Deep Knowledge Tracing (Piech et al., 2015) are future work.
* **Bug libraries / buggy rules** for diagnosing procedural errors (Brown & Burton, 1978; Sleeman, 1984); known algebra misconceptions such as sign errors when "moving" terms, incomplete distribution, combining unlike terms, and the operational view of the equals sign (Kieran, 1981).
* **ITS architecture**: domain, learner, pedagogical and interface models (Woolf, 2009).
* **Retrieval for LLMs**: our graph retrieval provides a structured, exercise-specific context; it is not claimed to be a full RAG system.

## 4. Methodology

Three systems (A, B, C) share the same LLM and generation settings; only C has the verifier, learner model, graph and policy. Evaluation uses 79 synthetic scenarios (21 dev / 58 test) with manual labels, and metrics for mathematical correctness, misconception detection, action accuracy, correctness judgement, answer leakage, targeting, personalization sensitivity, knowledge tracking, latency and reliability (details in `methodology.md`). **[implemented]**

## 5. Architecture

See `architecture.md`. Key properties: typed contracts, deterministic verification before any generation, learner updates only on verified assessment events with idempotent event ids, decisions with explicit reason and rule trace, LLM output validated and replaced by templates on failure. **[implemented, tested: 135 automated tests]**

## 6. Experimental setup

* Knowledge base: 17 tasks, 11 techniques, 7 technologies, 2 theories, 11 concepts, 11 misconceptions; integrity validated at start-up. **[tested]**
* Learner model: BKT with fixed prototype parameters; rule-based alternative. **[tested]**
* LLM: Ollama (default `llama3.2:3b`, temperature 0.1, seed 42, JSON mode). **[implemented; not run in this environment]**
* Protocol: `experimental_protocol.md`.

## 7. Results

### 7.1 Pipeline check with the mock provider (not evidence about LLMs)

Test split, 58 scenarios, 1 repeat. In this mode A and B return a fixed placeholder hint and C uses deterministic templates.

| System | Math correctness | Misconception micro-F1 | Action acceptable | Action exact | Correctness judgement | Answer reveals | Personalization (appropriate) | Failures |
|---|---|---|---|---|---|---|---|---|
| A (mock placeholder) | 1.00 | n/a (no detections) | 0.53 | 0.41 | 0.00 | 0.00 | 0.00 | 0 |
| B (mock placeholder) | 1.00 | n/a | 0.53 | 0.41 | 0.00 | 0.00 | 0.00 | 0 |
| C | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 0.00 | 1.00 | 0 |

Interpretation: the pipeline, metrics and reports work; System C reproduces the hand-written labels (one exact-action disagreement, T028, where it chose an acceptable alternative). Because the labels follow the same design as the policy, this is a **fidelity** result, not evidence for H1-H3. The A/B rows only show what a non-adaptive placeholder scores. Mean end-to-end latency of C without an LLM was below 10 ms per turn (p95 about 25 ms on the build machine). Replaying the same interaction id never changed the learner state (idempotency rate 1.0), and all mastery values stayed in [0, 1]. **[empirical, engineering only]**

### 7.2 Knowledge tracing on simulated learners (H4, partial)

200 simulated learners x 20 opportunities, seed 42/43:

| Simulator | Tracker | MAE vs true state | Brier (next answer) |
|---|---|---|---|
| matched to BKT defaults | BKT | 0.115 | 0.140 |
| matched to BKT defaults | rule-based | 0.241 | 0.209 |
| mismatched (P(L0)=.5, T=.05, S=.2, G=.3) | BKT | 0.177 | 0.219 |
| mismatched | rule-based | 0.244 | 0.259 |

BKT is favoured by construction in the matched case; it remains better under the mismatched simulator, which is weak but genuine support for H4 *on simulated data*. **[empirical, simulation]**

### 7.3 Live LLM comparison (H1-H3)

Not yet run. Command: `python experiments/run_experiments.py --provider ollama --model llama3.2:3b --split test --repeats 3`. **[proposed]**

## 8. Discussion

The coupled design makes each pedagogical decision inspectable (reason + rule trace) and guarantees properties that do not depend on the LLM: wrong steps are never praised, the final answer is not revealed before the student finds it, learner state changes only on verified evidence, and every message passes validation or is replaced by a safe template. What the coupled design costs is coverage: errors outside the bug library are only "incorrect, unexplained", and natural-language understanding relies on patterns. Whether an LLM phrasing the selected action produces *better* tutoring than an LLM deciding on its own is exactly what the pending live experiment and, ultimately, studies with learners must establish.

## 9. Limitations

See `limitations.md`: no live-LLM results; labels share the policy's design; uncalibrated BKT; heuristic thresholds, validator and intent detection; synthetic data only; narrow domain.

## 10. Future work

* Run the Ollama experiment with several models and repeats; add independent teacher labels and inter-rater agreement. **[proposed]**
* Fit BKT parameters on real logs; compare with Deep Knowledge Tracing (recurrent/transformer) once data exists. **[proposed]**
* Reinforcement learning for the policy, with the current rules as a safe baseline. **[proposed]**
* Graph neural networks (GCN/GAT) only for a specific hypothesis (e.g. predicting misconception transfer between concepts). **[proposed]**
* Retrieval-augmented generation over validated educational resources. **[proposed]**
* Real learner evaluation: pre/post tests, learning gains, satisfaction, cognitive load, with ethics approval and privacy safeguards. **[proposed]**

## 11. Conclusion

AdaptiveTutor provides a working, tested and documented research pipeline in which the LLM is constrained by explicit learner, domain and pedagogical models. Its engineering properties are verified; its pedagogical value relative to LLM-only tutoring is the open empirical question the included experiment framework is designed to answer.

## References

* Brown, J. S., & Burton, R. R. (1978). Diagnostic models for procedural bugs in basic mathematical skills. *Cognitive Science*, 2(2), 155-192.
* Chevallard, Y. (1999). L'analyse des pratiques enseignantes en théorie anthropologique du didactique. *Recherches en Didactique des Mathématiques*, 19(2), 221-266.
* Corbett, A. T., & Anderson, J. R. (1995). Knowledge tracing: Modeling the acquisition of procedural knowledge. *User Modeling and User-Adapted Interaction*, 4, 253-278.
* Kieran, C. (1981). Concepts associated with the equality symbol. *Educational Studies in Mathematics*, 12, 317-326.
* Piech, C., et al. (2015). Deep knowledge tracing. *Advances in Neural Information Processing Systems*, 28.
* Sleeman, D. (1984). An attempt to understand students' understanding of basic algebra. *Cognitive Science*, 8(4), 387-412.
* Woolf, B. P. (2009). *Building Intelligent Interactive Tutors*. Morgan Kaufmann.
