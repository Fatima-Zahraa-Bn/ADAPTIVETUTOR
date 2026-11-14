"""Hybrid response analysis: deterministic verification first, LLM interpretation second.

Pipeline for one student message
--------------------------------
1. Normalise the (untrusted) text and classify intent with deterministic rules:
   help request, strategy statement ("I divide by 3 first"), mathematical step /
   final answer (an equation or a bare value), or nothing recognisable.
2. Verify any equation with :mod:`math_verifier` (SymPy, exact arithmetic) against
   the *current* equation of the exercise: equivalent -> valid; otherwise run the
   bug library (:mod:`misconception_detector`).
3. Only if step 1 yields nothing usable, optionally ask the LLM to *restate* the
   message (e.g. as an equation). The restatement is validated by Pydantic and
   then verified deterministically; the LLM never decides correctness and its
   output can never modify learner state unless it passes this check.

Output is an :class:`AnalysisResult` (Pydantic). ``confidence`` is an
uncalibrated heuristic score.
"""

from __future__ import annotations

import json
import logging
import re
from enum import Enum
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field, ValidationError

from adaptive_tutor.analysis.math_verifier import (
    Equation,
    ParseError,
    Term,
    UnsupportedExpressionError,
    describe_term,
    format_number,
    next_steps,
    normalize_math_text,
    parse_equation,
    remaining_cost,
)
from adaptive_tutor.analysis.misconception_detector import detect_misconception

if TYPE_CHECKING:  # pragma: no cover
    from adaptive_tutor.llm.provider import LLMProvider

logger = logging.getLogger(__name__)

MAX_MESSAGE_LENGTH = 500


class ResponseType(str, Enum):
    MATHEMATICAL_STEP = "mathematical_step"
    FINAL_ANSWER = "final_answer"
    STRATEGY_STATEMENT = "strategy_statement"
    HELP_REQUEST = "help_request"
    AMBIGUOUS = "ambiguous"
    UNSUPPORTED = "unsupported"


class Correctness(str, Enum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    PARTIALLY_CORRECT = "partially_correct"
    AMBIGUOUS = "ambiguous"
    HELP_SEEKING = "help_seeking"


class ConceptEvidence(BaseModel):
    """One observation for knowledge tracing: concept answered correctly or not."""

    concept_id: str
    correct: bool


class AnalysisResult(BaseModel):
    response_type: ResponseType
    correctness: Correctness
    is_correct: bool | None = Field(None, description="None when not assessable (help/ambiguous)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Uncalibrated heuristic score")
    detected_concepts: list[str] = Field(default_factory=list)
    misconceptions: list[str] = Field(default_factory=list)
    reasoning: str
    requires_clarification: bool = False
    student_equation: str | None = None
    resulting_equation: str | None = Field(None, description="New current equation if the step was valid")
    is_final: bool = False
    help_request_type: Literal["hint", "explanation", "example"] | None = None
    evidence: list[ConceptEvidence] = Field(default_factory=list)
    source: Literal["deterministic", "hybrid"] = "deterministic"
    expected_next_step: str | None = None

    @property
    def is_assessment_event(self) -> bool:
        """Only clear, verified judgements count as assessment opportunities."""
        return (
            self.correctness in (Correctness.CORRECT, Correctness.INCORRECT, Correctness.PARTIALLY_CORRECT)
            and self.confidence >= 0.6
            and bool(self.evidence)
        )


class LLMInterpretation(BaseModel):
    """Schema the LLM must follow when asked to restate an unclear message."""

    intent: Literal["equation", "help_request", "strategy", "unclear"]
    equation: str | None = Field(None, max_length=80)


# ----------------------------------------------------------- text heuristics
_HELP_PATTERNS = {
    "example": [r"\bexample\b", r"\bshow me\b", r"\bexemple\b", r"\bmontre"],
    "explanation": [r"\bexplain\b", r"\bwhy\b", r"\bexplique", r"\bpourquoi\b", r"\bi don'?t understand\b", r"\bje (ne )?comprends pas\b"],
    "hint": [r"\bhelp\b", r"\bhint\b", r"\bstuck\b", r"\bdon'?t know\b", r"\bno idea\b", r"\bhow do i\b", r"\bwhat do i do\b",
             r"\baide\b", r"\bindice\b", r"\bje (ne )?sais pas\b", r"\bbloqu", r"\bcomment\b", r"\bwhat next\b"],
}

_NUM = r"(-?\d+(?:[.,/]\d+)?)"
_STRATEGY_PATTERNS: list[tuple[str, str]] = [
    ("subtract", rf"\b(?:subtract|take away|minus|remove|soustrai\w*|enl[eè]ve\w*|retire\w*)\s+{_NUM}"),
    ("add", rf"\b(?:add|plus|ajoute\w*|additionne\w*)\s+{_NUM}"),
    ("divide", rf"\b(?:divide|divid\w*|divise\w*)\s+(?:\w+\s+){{0,3}}?(?:by|par)\s+{_NUM}"),
    ("multiply", rf"\b(?:multiply|times|multipli\w*)\s+(?:\w+\s+){{0,3}}?(?:by|par)\s+{_NUM}"),
    ("distribute", r"\b(?:distribute|expand|d[ée]velopp\w*|distribu\w*)\b"),
]
_FIRST_RE = re.compile(r"\b(first|d'abord|en premier|start by|commence)\b")
_OTHER_VAR_RE = re.compile(r"(?:\d\s*[a-wyz](?![a-z]))|(?:(?<![a-z])[a-wyz]\s*=)")
_FINAL_WORD_RES = [
    re.compile(rf"\bx\s*(?:is|equals|vaut|est|égal(?:e)? à|=)\s*{_NUM}\s*$"),
    re.compile(rf"\b(?:answer|solution|r[ée]ponse)\s*(?:is|est|:|=)?\s*(?:x\s*=\s*)?{_NUM}\b"),
]
_BARE_NUMBER_RE = re.compile(rf"^\s*{_NUM}\s*$")


def _clean_number(s: str) -> str:
    return s.replace(",", ".")


def _extract_equation_texts(text: str) -> list[str]:
    """Return candidate equation strings (with '=') found in the message."""
    t = normalize_math_text(text.lower())
    t = re.sub(r"(?<![a-z])[a-z]{2,}(?![a-z])|(?<![a-z])[a-wyz](?![a-z])", " | ", t)
    segments = re.findall(r"[0-9x.\s+\-*/()=^]+", t)
    out = []
    for seg in segments:
        seg = " ".join(seg.split()).strip(" .")
        if "=" in seg and re.search(r"[0-9x]", seg):
            out.append(seg)
    return out


extract_equation_texts = _extract_equation_texts


def _detect_help(text: str) -> Literal["hint", "explanation", "example"] | None:
    lowered = text.lower()
    for kind in ("example", "explanation", "hint"):
        if any(re.search(p, lowered) for p in _HELP_PATTERNS[kind]):
            return kind  # type: ignore[return-value]
    if lowered.strip().endswith("?") and not re.search(r"\d", lowered):
        return "hint"
    return None


def _detect_strategy(text: str) -> tuple[str, Fraction | None] | None:
    lowered = normalize_math_text(text.lower())
    for op, pattern in _STRATEGY_PATTERNS:
        m = re.search(pattern, lowered)
        if m:
            value = None
            if m.groups():
                try:
                    value = Fraction(_clean_number(m.group(1)))
                except (ValueError, ZeroDivisionError):
                    return None
            return op, value
    return None


class ResponseAnalyzer:
    """Analyse a student message relative to the current equation of an exercise.

    ``technique_concepts`` and ``misconception_concepts`` come from the domain
    model, which keeps the analyzer independent of the graph implementation.
    """

    def __init__(
        self,
        technique_concepts: dict[str, list[str]],
        misconception_concepts: dict[str, list[str]],
        llm: "LLMProvider | None" = None,
        analyzer_prompt: str | None = None,
    ) -> None:
        self.technique_concepts = technique_concepts
        self.misconception_concepts = misconception_concepts
        self.llm = llm
        self.analyzer_prompt = analyzer_prompt

    # ------------------------------------------------------------------ API
    def analyze(self, current_equation: str, student_message: str, original_equation: str | None = None) -> AnalysisResult:
        message = (student_message or "").strip()
        current = parse_equation(current_equation)
        original = parse_equation(original_equation) if original_equation else current
        expected = next_steps(current)
        expected_desc = expected[0].description if expected else None

        if not message:
            return self._ambiguous("Empty message.", expected_desc)
        if len(message) > MAX_MESSAGE_LENGTH:
            return self._ambiguous("Message too long to analyse safely.", expected_desc)

        result = self._analyze_deterministic(current, original, message, expected_desc)
        if result.correctness == Correctness.AMBIGUOUS and result.response_type == ResponseType.AMBIGUOUS and self.llm is not None:
            hybrid = self._llm_interpretation(current, original, message, expected_desc)
            if hybrid is not None:
                return hybrid
        return result

    # ---------------------------------------------------------- deterministic
    def _analyze_deterministic(self, current: Equation, original: Equation, message: str, expected_desc: str | None) -> AnalysisResult:
        lowered = normalize_math_text(message.lower())
        if _OTHER_VAR_RE.search(lowered):
            return AnalysisResult(
                response_type=ResponseType.UNSUPPORTED, correctness=Correctness.AMBIGUOUS, confidence=0.8,
                reasoning="The message uses a variable other than x; only one-unknown equations in x are supported.",
                requires_clarification=True, expected_next_step=expected_desc,
            )

        eq_texts = _extract_equation_texts(message)
        strategy = _detect_strategy(message)

        if eq_texts:
            chain = eq_texts[-1]
            parts = chain.split("=")
            if len(parts) > 2:
                return self._chained_equals(current, chain, expected_desc)
            try:
                student_eq = parse_equation(chain)
            except UnsupportedExpressionError as exc:
                return AnalysisResult(
                    response_type=ResponseType.UNSUPPORTED, correctness=Correctness.AMBIGUOUS, confidence=0.8,
                    reasoning=f"Outside the supported scope: {exc}.", requires_clarification=True,
                    student_equation=chain, expected_next_step=expected_desc,
                )
            except ParseError as exc:
                return self._ambiguous(f"Could not read the equation '{chain}': {exc}.", expected_desc)
            if not any(t.var for t in student_eq.lhs_terms + student_eq.rhs_terms):
                return self._ambiguous(f"'{chain}' does not contain x; is it a calculation or your next equation?", expected_desc)
            result = self._verify_step(current, original, student_eq, expected_desc)
            if strategy is not None and result.correctness == Correctness.INCORRECT:
                strat = self._evaluate_strategy(current, *strategy, first=False)
                if strat.is_correct:
                    result = result.model_copy(update={
                        "correctness": Correctness.PARTIALLY_CORRECT,
                        "reasoning": f"Correct plan ({strat.reasoning}) but the written equation is wrong: {result.reasoning}",
                        "evidence": strat.evidence + result.evidence,
                    })
            return result

        final_value = self._extract_final_value(lowered)
        if final_value is not None:
            student_eq = Equation.from_terms([Term(Fraction(1), True)], [Term(final_value, False)])
            return self._verify_step(current, original, student_eq, expected_desc)

        help_kind = _detect_help(message)
        if strategy is not None and not (help_kind in ("explanation", "example") and "?" in message):
            return self._evaluate_strategy(current, *strategy, first=bool(_FIRST_RE.search(lowered)))

        if help_kind is not None:
            return AnalysisResult(
                response_type=ResponseType.HELP_REQUEST, correctness=Correctness.HELP_SEEKING, confidence=0.85,
                reasoning=f"Student asks for help ({help_kind}).", help_request_type=help_kind,
                detected_concepts=self._concepts_for_next(current), expected_next_step=expected_desc,
            )
        return self._ambiguous("No equation, value, strategy or help request recognised.", expected_desc)

    def _extract_final_value(self, lowered: str) -> Fraction | None:
        for regex in _FINAL_WORD_RES:
            m = regex.search(lowered)
            if m:
                return Fraction(_clean_number(m.group(1)))
        m = _BARE_NUMBER_RE.match(lowered)
        if m:
            try:
                return Fraction(_clean_number(m.group(1)))
            except (ValueError, ZeroDivisionError):
                return None
        return None

    def _verify_step(self, current: Equation, original: Equation, student: Equation, expected_desc: str | None) -> AnalysisResult:
        student = student.oriented()
        is_final = student.is_solved_form()
        rtype = ResponseType.FINAL_ANSWER if is_final else ResponseType.MATHEMATICAL_STEP
        if student.is_equivalent_to(current):
            before, after = remaining_cost(current), remaining_cost(student)
            concepts = self._concepts_for_progress(current, student)
            if is_final or after < before:
                return AnalysisResult(
                    response_type=rtype, correctness=Correctness.CORRECT, is_correct=True, confidence=0.95,
                    detected_concepts=concepts, reasoning=f"'{student.text}' is equivalent to '{current.text}' and progresses toward isolating x.",
                    student_equation=student.text, resulting_equation=student.text, is_final=is_final,
                    evidence=[ConceptEvidence(concept_id=c, correct=True) for c in concepts], expected_next_step=expected_desc,
                )
            return AnalysisResult(
                response_type=rtype, correctness=Correctness.PARTIALLY_CORRECT, is_correct=True, confidence=0.8,
                detected_concepts=["equality_preservation"],
                reasoning=f"'{student.text}' is a valid (equivalent) transformation but does not bring x closer to being isolated.",
                student_equation=student.text, resulting_equation=student.text,
                evidence=[ConceptEvidence(concept_id="equality_preservation", correct=True)], expected_next_step=expected_desc,
            )
        match = detect_misconception(current, student)
        if match is None and not original.is_equivalent_to(current):
            match = detect_misconception(original, student)
        if match is not None:
            concepts = self.misconception_concepts.get(match.misconception_id, [])
            return AnalysisResult(
                response_type=rtype, correctness=Correctness.INCORRECT, is_correct=False, confidence=match.confidence,
                detected_concepts=concepts, misconceptions=[match.misconception_id], reasoning=match.reasoning,
                student_equation=student.text, evidence=[ConceptEvidence(concept_id=c, correct=False) for c in concepts],
                expected_next_step=expected_desc,
            )
        concepts = self._concepts_for_next(current)
        return AnalysisResult(
            response_type=rtype, correctness=Correctness.INCORRECT, is_correct=False, confidence=0.7,
            detected_concepts=concepts, reasoning=f"'{student.text}' is not equivalent to '{current.text}' (different solution set); no known misconception pattern matched.",
            student_equation=student.text, evidence=[ConceptEvidence(concept_id=c, correct=False) for c in concepts[:1]],
            expected_next_step=expected_desc,
        )

    def _evaluate_strategy(self, current: Equation, op: str, value: Fraction | None, first: bool) -> AnalysisResult:
        options = next_steps(current)
        expected_desc = options[0].description if options else None
        if not options:
            return self._ambiguous("The equation is already solved; nothing left to transform.", expected_desc)
        canonical = options[0]
        lx = [t for t in current.oriented().lhs_terms if t.var]
        lc = [t for t in current.oriented().lhs_terms if not t.var]

        def matches(step_op: str, operand: Fraction | None) -> bool:
            if op == "distribute":
                return step_op in ("distribute",)
            if step_op in ("subtract", "add", "collect") and op in ("subtract", "add"):
                return operand is not None and value is not None and abs(operand) == abs(value) and op == step_op
            if step_op == "collect" and op in ("subtract", "add") and value is not None and operand is not None:
                return abs(operand) == abs(value)
            if step_op in ("divide", "divide_factor") and op == "divide":
                return operand is not None and value is not None and abs(operand) == abs(value)
            if step_op == "multiply" and op == "multiply":
                return operand == value
            if step_op == "negate" and op in ("multiply", "divide"):
                return value is not None and abs(value) == 1
            return False

        concepts = self.technique_concepts.get(canonical.technique_id, [])
        if matches(canonical.operation, canonical.operand):
            return AnalysisResult(
                response_type=ResponseType.STRATEGY_STATEMENT, correctness=Correctness.CORRECT, is_correct=True, confidence=0.75,
                detected_concepts=concepts, reasoning=f"Planned operation matches the next step: {canonical.description}.",
                evidence=[ConceptEvidence(concept_id=c, correct=True) for c in concepts], expected_next_step=expected_desc,
            )
        # dividing by the coefficient while a constant term remains: valid only if every term is divided
        if op == "divide" and lx and lc and value is not None and abs(value) == abs(lx[0].coef) and abs(value) != 1:
            mid = "incorrect_operation_order"
            mc = self.misconception_concepts.get(mid, [])
            term = describe_term(lc[0])
            return AnalysisResult(
                response_type=ResponseType.STRATEGY_STATEMENT, correctness=Correctness.INCORRECT, is_correct=False, confidence=0.75 if first else 0.65,
                detected_concepts=mc, misconceptions=[mid],
                reasoning=f"Plans to divide by {format_number(abs(value))} before removing the constant {term}; the standard order undoes the last operation (the {term}) first, and dividing first would require dividing every term.",
                evidence=[ConceptEvidence(concept_id=c, correct=False) for c in mc], expected_next_step=expected_desc,
            )
        if op in ("add", "subtract") and lc and value is not None and abs(value) == abs(lc[0].coef):
            mid = "sign_error_moving_terms"
            mc = self.misconception_concepts.get(mid, [])
            return AnalysisResult(
                response_type=ResponseType.STRATEGY_STATEMENT, correctness=Correctness.INCORRECT, is_correct=False, confidence=0.7,
                detected_concepts=mc, misconceptions=[mid], reasoning=f"Plans to {op} {format_number(abs(value))}, which would not cancel the term {describe_term(lc[0])}.",
                evidence=[ConceptEvidence(concept_id=c, correct=False) for c in mc], expected_next_step=expected_desc,
            )
        if lx and not lc and value is not None and abs(value) == abs(lx[0].coef) and op in ("subtract", "add"):
            mid = "wrong_inverse_operation"
            mc = self.misconception_concepts.get(mid, [])
            return AnalysisResult(
                response_type=ResponseType.STRATEGY_STATEMENT, correctness=Correctness.INCORRECT, is_correct=False, confidence=0.7,
                detected_concepts=mc, misconceptions=[mid], reasoning=f"Plans to {op} the coefficient {format_number(abs(value))}; a coefficient is removed by division.",
                evidence=[ConceptEvidence(concept_id=c, correct=False) for c in mc], expected_next_step=expected_desc,
            )
        if lx and not lc and op == "divide" and lx[0].coef.numerator == 1 and lx[0].coef.denominator > 1:
            mid = "wrong_inverse_operation"
            mc = self.misconception_concepts.get(mid, [])
            return AnalysisResult(
                response_type=ResponseType.STRATEGY_STATEMENT, correctness=Correctness.INCORRECT, is_correct=False, confidence=0.7,
                detected_concepts=mc, misconceptions=[mid], reasoning="Plans to divide although x is already divided; the inverse is multiplication.",
                evidence=[ConceptEvidence(concept_id=c, correct=False) for c in mc], expected_next_step=expected_desc,
            )
        # some other valid alternative (e.g. divide factor first)
        for alt in options[1:]:
            if matches(alt.operation, alt.operand):
                alt_concepts = self.technique_concepts.get(alt.technique_id, [])
                return AnalysisResult(
                    response_type=ResponseType.STRATEGY_STATEMENT, correctness=Correctness.CORRECT, is_correct=True, confidence=0.7,
                    detected_concepts=alt_concepts, reasoning=f"Valid alternative plan: {alt.description}.",
                    evidence=[ConceptEvidence(concept_id=c, correct=True) for c in alt_concepts], expected_next_step=expected_desc,
                )
        return AnalysisResult(
            response_type=ResponseType.STRATEGY_STATEMENT, correctness=Correctness.INCORRECT, is_correct=False, confidence=0.6,
            detected_concepts=concepts, reasoning=f"The planned operation does not help isolate x here (expected: {canonical.description}).",
            evidence=[ConceptEvidence(concept_id=c, correct=False) for c in concepts[:1]], expected_next_step=expected_desc,
        )

    def _chained_equals(self, current: Equation, chain: str, expected_desc: str | None) -> AnalysisResult:
        mid = "equals_as_answer_signal"
        mc = self.misconception_concepts.get(mid, [])
        return AnalysisResult(
            response_type=ResponseType.MATHEMATICAL_STEP, correctness=Correctness.INCORRECT, is_correct=False, confidence=0.7,
            detected_concepts=mc, misconceptions=[mid],
            reasoning=f"'{chain}' chains several '=' signs; not every part is equal, so '=' is being used as 'the result is'.",
            student_equation=chain, evidence=[ConceptEvidence(concept_id=c, correct=False) for c in mc], expected_next_step=expected_desc,
        )

    def _concepts_for_next(self, current: Equation) -> list[str]:
        steps = next_steps(current)
        return list(self.technique_concepts.get(steps[0].technique_id, [])) if steps else []

    def _concepts_for_progress(self, current: Equation, student: Equation) -> list[str]:
        """Concepts of the canonical steps the student has (at least) carried out."""
        progressed = max(remaining_cost(current) - remaining_cost(student), 1)
        concepts: list[str] = []
        state = current
        done = 0
        while done < progressed:
            steps = next_steps(state)
            if not steps:
                break
            step = steps[0]
            step_concepts = list(self.technique_concepts.get(step.technique_id, []))
            lx = [t for t in state.oriented().lhs_terms if t.var]
            if step.operation in ("subtract", "add") and lx and lx[0].coef != 1:
                step_concepts.append("transformation_order")  # constant removed before coefficient
            for c in step_concepts:
                if c not in concepts:
                    concepts.append(c)
            done += step.cost
            state = step.result
        return concepts

    @staticmethod
    def _ambiguous(reason: str, expected_desc: str | None) -> AnalysisResult:
        return AnalysisResult(
            response_type=ResponseType.AMBIGUOUS, correctness=Correctness.AMBIGUOUS, confidence=0.5,
            reasoning=reason, requires_clarification=True, expected_next_step=expected_desc,
        )

    # ------------------------------------------------------------------ LLM
    def _llm_interpretation(self, current: Equation, original: Equation, message: str, expected_desc: str | None) -> AnalysisResult | None:
        from adaptive_tutor.llm.provider import LLMError, LLMRequest

        assert self.llm is not None
        system = self.analyzer_prompt or "Restate the student's message. Reply with JSON only."
        user = json.dumps({"current_equation": current.text, "student_message": message[:MAX_MESSAGE_LENGTH]})
        try:
            raw = self.llm.generate(LLMRequest(system=system, user=user, purpose="analysis"))
            interp = LLMInterpretation.model_validate(json.loads(raw.text))
        except (LLMError, ValidationError, json.JSONDecodeError, TypeError) as exc:
            logger.info("llm_interpretation_rejected", extra={"error": str(exc)})
            return None
        if interp.intent == "equation" and interp.equation:
            try:
                eq = parse_equation(interp.equation)
            except (ParseError, UnsupportedExpressionError):
                return None
            result = self._verify_step(current, original, eq, expected_desc)
            return result.model_copy(update={
                "source": "hybrid",
                "confidence": min(result.confidence, 0.6),
                "reasoning": f"[LLM restated the message as '{eq.text}', then verified deterministically] {result.reasoning}",
            })
        if interp.intent == "help_request":
            return AnalysisResult(
                response_type=ResponseType.HELP_REQUEST, correctness=Correctness.HELP_SEEKING, confidence=0.6,
                reasoning="LLM interpreted the message as a help request.", help_request_type="hint", source="hybrid",
                detected_concepts=self._concepts_for_next(current), expected_next_step=expected_desc,
            )
        return None

