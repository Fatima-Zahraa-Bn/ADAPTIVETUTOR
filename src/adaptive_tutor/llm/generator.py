"""Constrained generation: LLM phrasing + validation + deterministic fallback.

The deterministic templates are both (i) the safe fallback when the LLM is
unavailable, times out, returns malformed JSON or breaks a rule, and (ii) the
reference text given to the offline MockProvider.
"""

from __future__ import annotations

import logging
import time
from fractions import Fraction
from typing import Literal

from pydantic import BaseModel, Field

from adaptive_tutor.analysis.math_verifier import Equation, ParseError, UnsupportedExpressionError, parse_equation
from adaptive_tutor.analysis.response_analyzer import Correctness
from adaptive_tutor.llm.prompts import PROMPT_VERSION, GenerationContext, build_tutor_prompt
from adaptive_tutor.llm.provider import LLMError, LLMProvider, LLMRequest
from adaptive_tutor.llm.validator import ResponseValidator
from adaptive_tutor.pedagogy.actions import PedagogicalAction as A

logger = logging.getLogger(__name__)

# Prerequisite mini-exercises (deterministic, independent of the current exercise).
MINI_EXAMPLES: dict[str, tuple[str, list[str]]] = {
    "integer_arithmetic": ("Quick check: what is 20 - 5, and what is 15 / 3?", []),
    "signed_numbers": ("Quick check: what is the opposite of -6, and what is -1 times 4?", []),
    "equality_preservation": ("Quick check: 7 = 7 is true. If you subtract 2 from both sides, is it still true? What if you subtract 2 from one side only?", []),
    "inverse_operations": ("Quick check: which operation undoes 'add 4'? Which operation undoes 'multiply by 4'?", []),
    "addition_subtraction": ("Quick check: in x + 4 = 10, what would you subtract from both sides to leave x alone?", ["x + 4 = 10"]),
    "multiplication_division": ("Quick check: in 5x = 20, what would you divide both sides by to leave x alone?", ["5x = 20"]),
    "variable_isolation": ("Quick check: what does it mean that x is 'isolated'? Which side should contain only x at the end?", []),
    "transformation_order": ("Quick check: to build 2x + 1 from x you multiply by 2 and then add 1. In which order would you undo these two operations?", []),
    "simplification": ("Quick check: can 2x + 3 be written as 5x? Try x = 2 in both expressions.", []),
    "distributive_property": ("Quick check: how do you write 3(x + 1) without brackets? Remember the 3 multiplies both terms.", []),
    "solution_checking": ("Quick check: how could you test whether 2 solves x + 3 = 5?", ["x + 3 = 5"]),
}


class GenerationResult(BaseModel):
    message: str
    source: Literal["llm", "fallback"]
    provider: str
    model: str
    prompt_version: str = PROMPT_VERSION
    violations: list[str] = Field(default_factory=list)
    math_errors: list[str] = Field(default_factory=list)
    error: str | None = None
    latency_s: float = 0.0
    raw_text: str | None = None


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def fallback_message(ctx: GenerationContext) -> str:
    """Deterministic, rule-safe phrasing of the selected action."""
    d, an, ns, rem = ctx.decision, ctx.analysis, ctx.next_step, ctx.remediation
    cur = ctx.current_equation
    undo = ns.undo_phrase if ns else "isolate x"
    concept = ctx.target_concept_name or (d.target_concept or "this idea").replace("_", " ")
    student_eq = an.student_equation

    if d.action == A.CLARIFICATION_REQUEST:
        return ("I am not sure I understood your answer. Could you write your next step as a single equation "
                "(for example '2x = 10') or name the operation you want to apply to both sides?")
    if d.action == A.POSITIVE_FEEDBACK:
        if an.is_final:
            return (f"Correct: {student_eq} solves {ctx.original_equation}. You kept the equation balanced at every step. "
                    f"You can confirm it by substituting the value into {ctx.original_equation}.")
        return (f"Yes, {student_eq} is a valid step: it keeps the equation balanced and brings x closer to being alone. "
                f"What is your next step?")
    if d.action == A.KNOWLEDGE_CHECK:
        if an.correctness == Correctness.CORRECT:
            return (f"Good step. Can you explain why it is allowed to {ns.description if ns else 'do this'} "
                    "on both sides? Which property of equations justifies it?")
        return (f"Let's check your work: substitute your value into {ctx.original_equation}. "
                "Are both sides equal? If not, which step changed the balance?")
    if d.action == A.GUIDED_HINT:
        if d.target_misconception == "incorrect_operation_order" and ns and ns.operation in ("subtract", "add") and ns.term_display:
            coef = _coefficient_text(cur)
            later = f"You will divide by {coef} later. " if coef else ""
            return f"{later}First, what operation would remove {ns.term_display} from both sides?"
        if d.hint_level >= 3 and ns:
            return f"Try this: {ns.description}. Write the new equation you get."
        if d.hint_level == 2 and ns:
            return f"Hint: you can {ns.description}; doing the same to both sides keeps the equation balanced. What equation do you get?"
        if rem and d.target_misconception:
            return f"{rem.prompt_hint} Then think about which operation would {undo}."
        return f"Look at {cur}. Which operation, applied to both sides, would {undo}?"
    if d.action == A.SOCRATIC_QUESTION:
        if an.correctness == Correctness.PARTIALLY_CORRECT and student_eq:
            return (f"{student_eq} is still balanced, but is x any closer to being alone? "
                    f"Which operation would {undo} instead?")
        if rem and d.target_misconception:
            return f"Let's test your idea. {rem.prompt_hint}"
        return f"What do you notice about {cur}? What single operation on both sides would {undo}?"
    if d.action == A.PREREQUISITE_REVIEW:
        mini = ctx.mini_example or "Quick check: can you explain this idea in your own words?"
        desc = ctx.target_concept_description or ""
        return f"Before we continue, let's revisit {concept}. {desc} {mini}".replace("  ", " ")
    if d.action == A.WORKED_EXAMPLE and ctx.analog:
        lines = [f"Let's solve a similar equation together: {ctx.analog.equation}."]
        for i, (desc, step) in enumerate(zip(ctx.analog.step_descriptions, ctx.analog.steps), start=1):
            lines.append(f"Step {i}: {desc}, which gives {step}.")
        lines.append(f"Now use the same steps on {cur}: what is your first step?")
        return " ".join(lines)
    if d.action == A.DIRECT_EXPLANATION or (d.action == A.WORKED_EXAMPLE and not ctx.analog):
        just = ns.justification if ns and ns.justification else "doing the same operation to both sides keeps an equation balanced"
        return (f"Here is the key idea: {just} In {cur}, this means you can {ns.description if ns else 'transform both sides'}, "
                "because applying the same operation to both sides keeps the equation balanced. Try it and write the new equation.")
    if d.action == A.ERROR_EXPLANATION:
        name = rem.misconception_name.lower() if rem else "an invalid transformation"
        strategy = rem.strategy if rem else "Each step must keep both sides equal."
        hint = rem.prompt_hint if rem else f"Which operation would {undo}?"
        intro = f"Look again at your step {student_eq}. " if student_eq else ""
        return f"{intro}This is a common error: {name}. {strategy} {hint}"
    return f"Let's keep going with {cur}. Which operation would {undo}?"


def _coefficient_text(equation: str) -> str | None:
    try:
        eq = parse_equation(equation).oriented()
    except Exception:  # noqa: BLE001
        return None
    xs = [t for t in eq.lhs_terms if t.var]
    if xs and xs[0].coef not in (0, 1):
        c = xs[0].coef
        return str(c.numerator) if c.denominator == 1 else f"{c.numerator}/{c.denominator}"
    return None


class TutorGenerator:
    def __init__(self, provider: LLMProvider | None, validator: ResponseValidator | None = None,
                 temperature: float = 0.1, seed: int | None = 42, max_tokens: int = 400) -> None:
        self.provider = provider
        self.validator = validator or ResponseValidator()
        self.temperature, self.seed, self.max_tokens = temperature, seed, max_tokens

    def _anchors(self, ctx: GenerationContext) -> tuple[list[Equation], list[Equation]]:
        texts = [ctx.original_equation, ctx.current_equation] + ctx.mini_example_equations
        if ctx.analog:
            texts.append(ctx.analog.equation)
        anchors = [parse_equation(t) for t in texts]
        quoted: list[Equation] = []
        if ctx.analysis.student_equation and ctx.analysis.student_equation.count("=") == 1:
            try:
                quoted = [parse_equation(ctx.analysis.student_equation)]
            except (ParseError, UnsupportedExpressionError):
                quoted = []
        return anchors, quoted

    def generate(self, ctx: GenerationContext) -> GenerationResult:
        start = time.perf_counter()
        reference = fallback_message(ctx)
        provider_name = self.provider.name if self.provider else "none"
        model = self.provider.model if self.provider else "none"
        if self.provider is None:
            return GenerationResult(message=reference, source="fallback", provider=provider_name, model=model,
                                    error="no provider configured", latency_s=time.perf_counter() - start)
        system, user = build_tutor_prompt(ctx)
        request = LLMRequest(system=system, user=user, purpose="tutoring", temperature=self.temperature,
                             seed=self.seed, max_tokens=self.max_tokens,
                             mock_reference={"message": reference, "action": ctx.decision.action.value,
                                             "target_concept": ctx.decision.target_concept,
                                             "reveals_final_answer": ctx.decision.reveal_answer_allowed and ctx.analysis.is_final})
        try:
            response = self.provider.generate(request)
        except LLMError as exc:
            logger.warning("llm_generation_failed", extra={"error": str(exc)})
            return GenerationResult(message=reference, source="fallback", provider=provider_name, model=model,
                                    error=f"{type(exc).__name__}: {exc}", latency_s=time.perf_counter() - start)
        anchors, quoted = self._anchors(ctx)
        solution = Fraction(ctx.solution_value) if ctx.solution_value else None
        outcome = self.validator.validate_tutor_output(response.text, ctx.decision, ctx.analysis.correctness,
                                                       anchors, solution, quoted)
        if not outcome.valid or outcome.message is None:
            logger.info("llm_output_rejected", extra={"violations": outcome.violations})
            return GenerationResult(message=reference, source="fallback", provider=provider_name, model=model,
                                    violations=outcome.violations, math_errors=outcome.math_errors,
                                    latency_s=time.perf_counter() - start, raw_text=response.text)
        return GenerationResult(message=outcome.message, source="llm", provider=provider_name, model=model,
                                latency_s=time.perf_counter() - start, raw_text=response.text)
