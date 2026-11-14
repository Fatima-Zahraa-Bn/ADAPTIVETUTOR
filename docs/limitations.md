# Limitations

**Implemented vs tested vs proposed.** Everything listed in the README's acceptance table is implemented and covered by automated tests, *except* live generation with a real Ollama model, which is implemented (client, prompts, validation) but was not exercised in the build environment (no Ollama server, no model download possible). No empirical study has been run.

1. **No live-LLM results yet.** All reported numbers come from the mock provider (pipeline check) and from the knowledge-tracing simulation. H1-H3 remain untested until the Ollama experiment is run.
2. **Labels share the policy's design.** Expected actions were written by the designers following the same pedagogical rules the policy implements; C's action accuracy is a fidelity measure. Independent teacher labelling and inter-rater agreement are needed.
3. **Uncalibrated estimates.** BKT parameters are literature-typical guesses; mastery values are model estimates, not probabilities validated on data. Rule-based values are heuristic scores. Analysis confidences are fixed heuristics.
4. **Heuristic policy.** Thresholds (0.30/0.60/0.85) and escalation rules are initial heuristics, not optimised.
5. **Bug-library coverage.** Only the 11 encoded misconceptions can be diagnosed; unseen errors are reported as "incorrect, no known pattern". Solution-value matching can mislabel an unrelated error that happens to give the same value.
6. **Natural-language understanding is shallow.** Intents are recognised with English/French keyword patterns; the optional LLM restatement is re-verified but adds latency and may miss intent.
7. **Validator is heuristic.** It cannot judge every mathematical claim in free text; free-standing illustrative equations are not checked; answer-leak detection relies on patterns.
8. **Synthetic data.** Scenarios test engineering behaviour; they cannot show learning gains, motivation or cognitive-load effects.
9. **Narrow domain.** Linear equations in one unknown named `x`; no inequalities, systems or word problems (the architecture is domain-agnostic, the verifier is not).
10. **Single-user prototype.** No authentication; SQLite; Streamlit UI not hardened for deployment.
11. **Mock baselines.** In mock mode A and B are placeholders; any comparison in that mode is meaningless by design.
