"""Validation of LLM outputs before anything reaches the student.

Checks (each failure is a named violation; any violation triggers the
deterministic fallback):

* ``malformed_json`` / ``schema`` - JSON parse + Pydantic schema;
* ``action_mismatch`` - the output must perform the policy's action;
* ``length`` - non-empty and at most MAX_MESSAGE_CHARS characters;
* ``reveals_answer`` - states the exercise's solution when not allowed;
* ``contradiction`` - praises an incorrect step or rejects a correct one;
* ``invalid_math`` - a false numeric identity, or an equation in x presented
  right after an equation of the exercise that is not equivalent to it.

The math check is a heuristic: equations in x are *anchored* when they are
equivalent to the exercise, its current state, the analogous example or a
mini-example supplied by the tutor; a non-anchored equation is only flagged when
it directly follows an anchored one (i.e. it looks like an invalid step of the
exercise) or when it structurally reproduces a buggy step of the exercise from
the bug library. Other free-standing illustrative equations are not judged.
"""

from __future__ import annotations

import json
import re
from fractions import Fraction

from pydantic import BaseModel, Field, ValidationError

from adaptive_tutor.analysis.math_verifier import (
    Equation,
    ParseError,
    UnsupportedExpressionError,
    evaluate_numeric,
    parse_equation,
)
from adaptive_tutor.analysis.misconception_detector import detect_misconception
from adaptive_tutor.analysis.response_analyzer import Correctness, extract_equation_texts
from adaptive_tutor.pedagogy.actions import ActionDecision, PedagogicalAction

MAX_MESSAGE_CHARS = 900

_PRAISE_RE = re.compile(r"\b(well done|great job|good job|perfect|exactly right|that'?s (correct|right)|you(?:'re| are) (correct|right)|bravo)\b", re.I)
_REJECT_RE = re.compile(r"\b(incorrect|that'?s wrong|is wrong|not correct|a mistake|an error)\b", re.I)


class TutorOutput(BaseModel):
    message: str = Field(..., min_length=1)
    action: str
    target_concept: str | None = None
    reveals_final_answer: bool = False


class BaselineOutput(BaseModel):
    message: str = Field(..., min_length=1)
    action: str
    detected_misconception: str | None = None
    student_is_correct: bool | None = None
    reveals_final_answer: bool = False


class ValidationOutcome(BaseModel):
    valid: bool
    message: str | None = None
    violations: list[str] = Field(default_factory=list)
    math_errors: list[str] = Field(default_factory=list)
    reveals_answer: bool = False


def parse_json_object(text: str) -> dict:
    """Parse a JSON object, tolerating surrounding prose or code fences."""
    text = text.strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise json.JSONDecodeError("not an object", text, 0)
    return obj


def _safe_parse(eq_text: str) -> Equation | None:
    try:
        return parse_equation(eq_text)
    except (ParseError, UnsupportedExpressionError, ZeroDivisionError):
        return None


def check_math_claims(message: str, anchors: list[Equation], quoted: list[Equation] | None = None) -> list[str]:
    errors: list[str] = []
    quoted = quoted or []
    prev_anchored = False
    for chain in extract_equation_texts(message):
        parts = [p.strip() for p in chain.split("=")]
        if len(parts) < 2 or any(not p for p in parts):
            continue
        has_x = "x" in chain
        if not has_x:
            try:
                values = [evaluate_numeric(p) for p in parts]
            except (ParseError, UnsupportedExpressionError, ZeroDivisionError):
                continue
            if any(v != values[0] for v in values[1:]):
                errors.append(f"false arithmetic: {chain}")
            continue
        for a, b in zip(parts, parts[1:]):
            eq = _safe_parse(f"{a} = {b}")
            if eq is None:
                continue
            anchored = any(eq.is_equivalent_to(an) for an in anchors)
            is_quote = any(eq.is_equivalent_to(q) for q in quoted)
            if not anchored and not is_quote and eq.solution_set().kind != "all":
                if prev_anchored:
                    errors.append(f"equation not equivalent to the exercise: {a} = {b}")
                elif any((m := detect_misconception(an, eq)) is not None and m.match_kind == "structural" for an in anchors):
                    errors.append(f"equation reproduces a known erroneous step: {a} = {b}")
            prev_anchored = anchored
    return errors


def reveals_solution(message: str, solution: Fraction | None, allowed_values: set[Fraction] | None = None) -> bool:
    if solution is None:
        return False
    for chain in extract_equation_texts(message):
        parts = [p.strip() for p in chain.split("=")]
        for a, b in zip(parts, parts[1:]):
            eq = _safe_parse(f"{a} = {b}")
            if eq is not None and eq.is_solved_form():
                sol = eq.solution_set()
                if sol.value == solution and solution not in (allowed_values or set()):
                    return True
    m = re.search(r"\b(?:answer|solution|x)\s+(?:is|equals)\s+(-?\d+(?:/\d+)?)", message, re.I)
    return bool(m and Fraction(m.group(1)) == solution)


class ResponseValidator:
    def validate_tutor_output(
        self,
        raw_text: str,
        decision: ActionDecision,
        correctness: Correctness,
        anchors: list[Equation],
        solution: Fraction | None,
        quoted: list[Equation] | None = None,
    ) -> ValidationOutcome:
        violations: list[str] = []
        try:
            out = TutorOutput.model_validate(parse_json_object(raw_text))
        except json.JSONDecodeError:
            return ValidationOutcome(valid=False, violations=["malformed_json"])
        except ValidationError as exc:
            return ValidationOutcome(valid=False, violations=[f"schema: {exc.errors()[0]['msg']}"])
        message = out.message.strip()
        if out.action != decision.action.value:
            violations.append(f"action_mismatch: {out.action} != {decision.action.value}")
        violations += self.content_violations(message, decision, correctness)
        reveal = reveals_solution(message, solution) or out.reveals_final_answer
        if reveal and not decision.reveal_answer_allowed:
            violations.append("reveals_answer")
        math_errors = check_math_claims(message, anchors, quoted)
        if math_errors:
            violations.append("invalid_math")
        return ValidationOutcome(valid=not violations, message=message, violations=violations,
                                 math_errors=math_errors, reveals_answer=reveal)

    @staticmethod
    def content_violations(message: str, decision: ActionDecision | None, correctness: Correctness | None) -> list[str]:
        v: list[str] = []
        if not message or len(message) > MAX_MESSAGE_CHARS:
            v.append("length")
        if correctness == Correctness.INCORRECT and _PRAISE_RE.search(message):
            v.append("contradiction: praises an incorrect response")
        if correctness == Correctness.CORRECT and _REJECT_RE.search(message) and not re.search(r"\bnot (an? )?(error|mistake)", message, re.I):
            v.append("contradiction: rejects a correct response")
        if decision is not None and decision.action == PedagogicalAction.POSITIVE_FEEDBACK and correctness == Correctness.INCORRECT:
            v.append("contradiction: positive feedback on an incorrect response")
        return v
