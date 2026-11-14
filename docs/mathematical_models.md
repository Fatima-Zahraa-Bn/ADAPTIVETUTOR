# Mathematical and computational models

## 1. Praxeology (Anthropological Theory of the Didactic)

Chevallard's praxeology `[T / tau / theta / Theta]` describes mathematical knowledge as a *praxis* block (a type of task T and a technique tau that accomplishes it) and a *logos* block (a technology theta - a discourse that explains and justifies the technique - and a theory Theta that justifies the technology). Example used throughout: T = "solve ax + b = c", tau = "subtract b from both sides, then divide by a", theta = "additive and multiplicative properties of equality; undo operations in reverse order", Theta = "elementary algebra / field axioms".

### Graph schema and edge semantics

| Edge | Source -> target | Meaning |
|---|---|---|
| `SOLVED_BY` | TASK_TYPE -> TECHNIQUE | the task can be accomplished with the technique (praxis) |
| `JUSTIFIED_BY` | TECHNIQUE -> TECHNOLOGY | the technology explains/validates the technique (logos) |
| `GROUNDED_IN` | TECHNOLOGY -> THEORY | the technology is justified within the theory |
| `REQUIRES` | TASK_TYPE or TECHNIQUE -> CONCEPT | performing it mobilises (and assesses) the concept |
| `DEPENDS_ON` | CONCEPT -> CONCEPT | prerequisite relation (must be acyclic) |
| `CONTRADICTS` | MISCONCEPTION -> TECHNOLOGY or CONCEPT | the misconception violates that property |
| `ASSOCIATED_WITH_ERROR` | CONCEPT or TECHNIQUE -> MISCONCEPTION | learners working on it are prone to that misconception |

Knowledge base: 17 tasks, 11 techniques, 7 technologies, 2 theories, 11 concepts, 11 misconceptions (59 nodes, 178 edges). At start-up `validate_graph` checks edge typing, that every task has a technique, every technique a justification, every technology a theory, that prerequisites form a DAG, that remediation references exist, and - using the verifier - that every task's stated solution is correct, every listed correct step is equivalent and every listed incorrect step is not (and is diagnosed with the labelled misconception).

**Subgraph retrieval** (`get_subgraph(task)`): task -> techniques -> technologies -> theories; required concepts (directly and through techniques) and their direct prerequisites; misconceptions linked to those techniques/concepts. Only this slice (about 15-25 nodes) is given to the LLM. This is structured retrieval, not a full RAG system.

## 2. Mathematical verification

* **Safe parsing.** Grammar `expr := term (('+'|'-') term)*`, `term := unary (('*'|'/'|implicit) unary)*`, `unary := ('+'|'-') unary | power`, `power := atom ('^' unary)?`, `atom := NUMBER | x | '(' expr ')'`. Limits: 160 characters, depth 25, 9 digits per number. Only `x` is accepted as unknown.
* **Linear form.** The AST is expanded into additive terms (`coef*x` or constants) with exact `Fraction`s; products of two x-expressions, division by x and powers of x raise `UnsupportedExpressionError`. Every equation is equivalent to `A x = B`.
* **Solution set.** Unique (`A != 0`, `x = B/A`), none (`A = 0, B != 0`) or all (`A = B = 0`). The SymPy solution of the converted AST is computed and cross-checked with the exact linear form.
* **Equivalence.** Two equations are equivalent iff their solution sets are equal; for linear equations this is exactly "the transformation preserved equality".
* **Canonical solver.** Ordered rules: distribute brackets (or divide by the bracket factor - alternative); combine like terms; collect x-terms from the right side; remove the constant term; remove the coefficient (divide, multiply by denominator, or negate). `remaining_cost(eq)` counts the steps still needed (pure arithmetic tidying of a constant side costs 0). A valid step is *progress* if `remaining_cost` decreases; a valid step without progress is *partially correct*.

## 3. Misconception diagnosis (bug library)

For the current equation and every state on its canonical path, buggy rules generate wrong results (e.g. partial division `ax + c = r -> x + c = r/a`; incorrect order `x = r/a - c`; sign error `x + c = r -> x = r + c`; distribution error `a(x + b) -> ax + b`; wrong inverse `ax = r -> x = r - a`; inverted quotient `x = a/r`; dropped minus sign; combining unlike terms; one-side-only operations). Buggy results with the true solution are discarded. A student equation is matched (1) structurally (same merged coefficients, confidence 0.9) or (2) by solution (confidence 0.75), which also catches students who jump straight to the value a buggy path produces. Otherwise, if its left side has the shape of a valid next step with a different number, it is an `arithmetic_error` (0.6). Strategy statements ("I divide by 3 first") are compared with the canonical next operation. Confidence values are fixed heuristic scores, not calibrated probabilities.

## 4. Learner modelling

### A. Rule-based heuristic scores
`s <- clamp(s + 0.10)` on a correct assessment, `s <- clamp(s - 0.15)` on an error, `clamp` to [0, 1]. These are scores, not probabilities.

### B. Bayesian Knowledge Tracing (Corbett & Anderson, 1995)
Hidden binary state per concept; parameters prior `P(L0)`, learning `T`, slip `S`, guess `G`.

```
P(L|correct) = P(L)(1-S) / [P(L)(1-S) + (1-P(L))G]
P(L|wrong)   = P(L)S / [P(L)S + (1-P(L))(1-G)]
P(L_next)    = P(L|obs) + (1-P(L|obs))T
P(correct)   = P(L)(1-S) + (1-P(L))G
```

Prototype parameters (fixed a priori, **not fitted**): default `P(L0)=0.3, T=0.1, S=0.1, G=0.2`; `integer_arithmetic` `0.6/0.15/0.1/0.2`; `equality_preservation` and `inverse_operations` `0.4/0.12/0.1/0.2`; `transformation_order` `0.25/0.1/0.1/0.2`; `distributive_property` `0.25/0.1/0.1/0.15`. Constraints `S < 0.5`, `G < 0.5` keep the model identifiable (a "knowing" student is more likely to answer correctly). Fitting would require real response logs (EM / grid search, e.g. pyBKT).

**When is BKT updated?** Only on *assessment events*: a verified step, final answer or strategy statement with correctness correct/incorrect/partially correct and confidence >= 0.6. Help requests, ambiguous and unsupported messages never update mastery. Each event has a unique id (`<interaction_id>:assessment`), stored as a primary key: replays are ignored.

**Evidence.** The analyzer emits `(concept, correct)` pairs: for a correct step, the concepts of the techniques carried out (plus `transformation_order` when a constant is removed before a coefficient); for a diagnosed error, the misconception's associated concepts.

### Misconception lifecycle
Detection -> `active` (occurrences + 1, consecutive_correct = 0). Each later assessment with only correct evidence on the misconception's concepts increments `consecutive_correct`; at 2 -> `possibly_resolved`, at 4 -> `resolved`; any incorrect evidence resets the counter; re-detection -> `active`. One correct response is never enough.

## 5. Pedagogical policy

Decision list (first matching rule wins), thresholds configurable in `PolicyThresholds`:

1. ambiguous / unsupported -> `CLARIFICATION_REQUEST`;
2. correct final answer -> `POSITIVE_FEEDBACK` (the only case where the answer may be stated);
3. correct step -> `KNOWLEDGE_CHECK` if target mastery >= 0.85 (and not just used), else `POSITIVE_FEEDBACK`;
4. help request -> `WORKED_EXAMPLE` (asked for an example, or >= 2 help requests in a row), `DIRECT_EXPLANATION` (asked "why/explain"), else base mapping;
5. partially correct -> `SOCRATIC_QUESTION` (or `GUIDED_HINT` if mastery < 0.3);
6. incorrect -> `WORKED_EXAMPLE` if this is the 3rd consecutive error; `ERROR_EXPLANATION` if the misconception has occurred >= 2 times; `PREREQUISITE_REVIEW` for a high-severity misconception with a weak prerequisite; else base mapping;
7. base mapping on the target concept's mastery `m` (after the update): `m < 0.30` -> `PREREQUISITE_REVIEW` if a prerequisite not implicated by this response has mastery < 0.30, otherwise high-support `GUIDED_HINT`; `m < 0.60` -> `GUIDED_HINT`; `m < 0.85` -> `SOCRATIC_QUESTION`; else `KNOWLEDGE_CHECK` (errors) / `SOCRATIC_QUESTION` (help);
8. anti-repetition: the same scaffold twice in a row escalates (`GUIDED_HINT -> WORKED_EXAMPLE`, `SOCRATIC_QUESTION -> GUIDED_HINT`, `PREREQUISITE_REVIEW -> DIRECT_EXPLANATION`, `ERROR_EXPLANATION -> WORKED_EXAMPLE`); `hint_level` (1-3) makes repeated hints more explicit.

Target concept = the misconception's associated concept with the lowest mastery, else the detected/required concept with the lowest mastery. Support level: high if mastery < 0.3, >= 2 consecutive errors or a high-support action; medium if < 0.6; low otherwise.

## 6. Output validation

Pydantic schema; action must equal the policy's action; length <= 900 characters; no statement of the exercise solution unless allowed; no praise of an incorrect answer / rejection of a correct one; math claims: false numeric identities, or x-equations that follow an equation of the exercise without being equivalent to it, or that reproduce a buggy step of the bug library, are errors. Any violation -> deterministic template (whose own validity is unit-tested).
