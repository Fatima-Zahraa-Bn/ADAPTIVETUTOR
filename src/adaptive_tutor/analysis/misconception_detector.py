"""Bug-library misconception detection.

Approach (classic "buggy rules" diagnosis, cf. Brown & Burton 1978; Sleeman 1984):
for the current equation and every state on its canonical solution path we apply
a library of *buggy transformations*, each tied to a misconception id from the
domain model. A student's (non-equivalent) equation is matched against these
buggy results:

1. **structural match** - the student's equation has the same term structure
   as a buggy result (strongest evidence, confidence 0.9);
2. **solution match** - the student's equation has the same unique solution as
   a buggy result, e.g. a student who jumps directly to the final value that the
   buggy path would produce (confidence 0.75).

Buggy results whose solution coincides with the true solution are discarded
(they are not diagnostic). If nothing matches but the student's left side has
the form of a correct next step with a wrong number, we report an
``arithmetic_error`` (confidence 0.6). Confidence values are fixed heuristic
scores, not calibrated probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from adaptive_tutor.analysis.math_verifier import (
    BinOp,
    Equation,
    Node,
    Term,
    _constant_value,
    canonical_path,
    merge_like,
    next_steps,
    to_terms,
)

ONE = Fraction(1)


@dataclass(frozen=True)
class BuggyCandidate:
    misconception_id: str
    equation: Equation
    source_state: str
    description: str


@dataclass(frozen=True)
class MisconceptionMatch:
    misconception_id: str
    confidence: float
    match_kind: str  # "structural" | "solution" | "arithmetic"
    buggy_equation: str
    reasoning: str


def _eq(lhs: list[Term], rhs: list[Term]) -> Equation:
    return Equation.from_terms(lhs, rhs)


def _const(v: Fraction) -> list[Term]:
    return [Term(v, False)]


def _bugs_for_state(state: Equation) -> list[BuggyCandidate]:
    """Apply every buggy rule that is applicable to ``state``."""
    s = state.oriented()
    out: list[BuggyCandidate] = []
    lt, rt = s.lhs_terms, s.rhs_terms
    lx = [t for t in lt if t.var]
    lc = [t for t in lt if not t.var]
    rx = [t for t in rt if t.var]
    rc = [t for t in rt if not t.var]
    rhs_val = sum((t.coef for t in rc), Fraction(0))

    def add(mid: str, eq: Equation, desc: str) -> None:
        out.append(BuggyCandidate(mid, eq, s.text, desc))

    # AST-level bugs (bracket structure) -------------------------------------
    if s.has_brackets() and isinstance(s.lhs, BinOp) and s.lhs.op == "*":
        factor = _constant_value(to_terms(s.lhs.left))
        inner: Node = s.lhs.right
        if factor is None:
            factor, inner = _constant_value(to_terms(s.lhs.right)), s.lhs.left
        if factor not in (None, 0):
            inner_terms = to_terms(inner)
            first, rest = inner_terms[0], inner_terms[1:]
            add("distribution_error", _eq([first.scaled(factor)] + rest, rt), "multiplied only the first term in the brackets")
            add("one_side_only", _eq(inner_terms, rt), "removed the factor on the left side only")
            if rhs_val:
                add("partial_division", _eq(inner_terms, _const(rhs_val * factor)), "multiplied instead of dividing")

    # sign error when "moving" a term ---------------------------------------
    if lx:
        for t in lc:
            add("sign_error_moving_terms", _eq(lx, rt + [t]), f"moved {t.coef} without changing its sign")
    for t in rx:
        add("sign_error_moving_terms", _eq(lt + [t], [u for u in rt if u is not t] or _const(Fraction(0))), "moved the x-term without changing its sign")

    # operation applied to one side only ------------------------------------
    if lx:
        for t in lc:
            add("one_side_only", _eq(lx, rt), "removed the constant only on the left side")
    if len(lx) == 1 and not lc and lx[0].coef not in (0, 1, -1):
        add("one_side_only", _eq([Term(ONE, True)], rt), "removed the coefficient only on the left side")

    if len(lx) == 1 and len(lc) == 1 and not rx:
        a, c = lx[0].coef, lc[0].coef
        if a not in (0, 1, -1):
            # partial division: divide x-term (and right side) but not the constant
            add("partial_division", _eq([Term(ONE, True), Term(c, False)], _const(rhs_val / a)), "divided only part of the left side")
            add("partial_division", _eq([Term(ONE, True), Term(c, False)], rt), "divided only the x-term")
            # incorrect operation order: undo the coefficient first, then subtract the undivided constant
            add("incorrect_operation_order", _eq([Term(ONE, True)], _const(rhs_val / a - c)), "undid the coefficient before the constant")
            # combine unlike terms
            add("combine_unlike_terms", _eq([Term(a + c, True)], rt), "added the coefficient and the constant")

    if len(lx) >= 2 and lc:
        total = sum((t.coef for t in lx), Fraction(0)) + sum((t.coef for t in lc), Fraction(0))
        add("combine_unlike_terms", _eq([Term(total, True)], rt), "merged variable and constant terms")

    if len(lx) == 1 and not lc and not rx:
        a = lx[0].coef
        if a.denominator == 1 and a not in (0, 1, -1):
            add("wrong_inverse_operation", _eq([Term(ONE, True)], _const(rhs_val - a)), "subtracted the coefficient instead of dividing")
            if rhs_val != 0:
                add("reciprocal_error", _eq([Term(ONE, True)], _const(a / rhs_val)), "divided the coefficient by the right side")
        if a.numerator == 1 and a.denominator > 1:
            add("wrong_inverse_operation", _eq([Term(ONE, True)], _const(rhs_val * a)), "divided instead of multiplying")
        if a < 0:
            add("negative_sign_error", _eq([Term(ONE, True)], _const(rhs_val / abs(a))), "ignored the negative sign")

    return out


def build_bug_library(equation: Equation) -> list[BuggyCandidate]:
    """Buggy results for the equation and every state on its canonical path."""
    states = [equation] + [step.result for step in canonical_path(equation)]
    # also include alternative valid states (e.g. divide-factor-first path)
    for alt in next_steps(equation)[1:]:
        states.append(alt.result)
    true_sol = equation.solution_set()
    seen: set[tuple[str, str]] = set()
    library: list[BuggyCandidate] = []
    for state in states:
        for cand in _bugs_for_state(state):
            sol = cand.equation.solution_set()
            if sol.kind != "unique" or sol.same_as(true_sol):
                continue  # non-diagnostic
            key = (cand.misconception_id, cand.equation.text)
            if key not in seen:
                seen.add(key)
                library.append(cand)
    return library


def _structural_key(eq: Equation) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
    def side(terms: list[Term]) -> tuple[Fraction, Fraction]:
        merged = merge_like(terms)
        a = sum((t.coef for t in merged if t.var), Fraction(0))
        b = sum((t.coef for t in merged if not t.var), Fraction(0))
        return a, b

    o = eq.oriented()
    return side(o.lhs_terms), side(o.rhs_terms)


def detect_misconception(previous: Equation, student: Equation) -> MisconceptionMatch | None:
    """Diagnose a non-equivalent student equation. Returns None if unexplained."""
    library = build_bug_library(previous)
    student_key = _structural_key(student)
    for cand in library:
        if _structural_key(cand.equation) == student_key:
            return MisconceptionMatch(cand.misconception_id, 0.9, "structural", cand.equation.text,
                                      f"Student step matches buggy rule: {cand.description} (from {cand.source_state}).")
    student_sol = student.solution_set()
    if student_sol.kind == "unique":
        for cand in library:
            if cand.equation.solution_set().same_as(student_sol):
                return MisconceptionMatch(cand.misconception_id, 0.75, "solution", cand.equation.text,
                                          f"Student value matches the result of: {cand.description} (from {cand.source_state}).")
    # arithmetic slip: same left-hand form as a correct next state, wrong number
    states = [previous] + [s.result for s in canonical_path(previous)]
    for state in states:
        for step in next_steps(state):
            if _structural_key(step.result)[0] == student_key[0] and not step.result.is_equivalent_to(student):
                return MisconceptionMatch("arithmetic_error", 0.6, "arithmetic", step.result.text,
                                          f"Same form as the valid step '{step.result.text}' but a computation differs.")
    return None
