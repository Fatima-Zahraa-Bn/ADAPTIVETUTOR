"""Rule-based pedagogical policy.

The policy is deliberately a transparent decision list so that every choice can
be explained. The base mastery thresholds come from the specification and are
*initial heuristics*, not empirically optimised values::

    mastery < 0.30 -> PREREQUISITE_REVIEW
    mastery < 0.60 -> GUIDED_HINT
    mastery < 0.85 -> SOCRATIC_QUESTION
    otherwise      -> KNOWLEDGE_CHECK

They are refined by (in priority order): ambiguity, correctness, explicit help
requests, repeated errors, misconception recurrence and severity, prerequisite
weakness, and an anti-repetition rule. PREREQUISITE_REVIEW is only chosen when
a *prerequisite* of the target concept is actually weak; otherwise low mastery
leads to a high-support GUIDED_HINT (this is how the specification's example -
low inverse_operations, incorrect_operation_order -> GUIDED_HINT - is obtained).
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from adaptive_tutor.analysis.response_analyzer import AnalysisResult, Correctness, ResponseType
from adaptive_tutor.learner.models import LearnerState, SupportLevel
from adaptive_tutor.pedagogy.actions import ActionDecision, PedagogicalAction as A


class PolicyThresholds(BaseModel):
    prerequisite_review: float = 0.30
    guided_hint: float = 0.60
    socratic: float = 0.85
    weak_prerequisite: float = 0.30
    worked_example_after_errors: int = 3
    error_explanation_after_occurrences: int = 2
    worked_example_after_help_requests: int = 2


class PolicyContext(BaseModel):
    analysis: AnalysisResult
    learner: LearnerState
    exercise_concepts: list[str]
    prerequisites: dict[str, list[str]] = Field(default_factory=dict)
    misconception_severity: dict[str, str] = Field(default_factory=dict)
    misconception_targets: dict[str, list[str]] = Field(default_factory=dict)
    recent_actions: list[str] = Field(default_factory=list)
    consecutive_errors: int = 0
    help_requests_in_row: int = 0


ESCALATION = {
    A.GUIDED_HINT: A.WORKED_EXAMPLE,
    A.SOCRATIC_QUESTION: A.GUIDED_HINT,
    A.PREREQUISITE_REVIEW: A.DIRECT_EXPLANATION,
    A.ERROR_EXPLANATION: A.WORKED_EXAMPLE,
}


class PedagogicalPolicy:
    def __init__(self, thresholds: PolicyThresholds | None = None) -> None:
        self.t = thresholds or PolicyThresholds()

    # -------------------------------------------------------------- helpers
    def _target_concept(self, ctx: PolicyContext) -> tuple[str | None, str | None]:
        """(target concept, target misconception)."""
        an, learner = ctx.analysis, ctx.learner
        if an.misconceptions:
            mid = an.misconceptions[0]
            candidates = ctx.misconception_targets.get(mid) or an.detected_concepts
            if candidates:
                return min(candidates, key=lambda c: learner.get_mastery(c)), mid
            return None, mid
        pool = an.detected_concepts or ctx.exercise_concepts
        if not pool:
            return None, None
        return min(pool, key=lambda c: learner.get_mastery(c)), None

    def _weak_prerequisite(self, concept: str | None, ctx: PolicyContext) -> str | None:
        if concept is None:
            return None
        # Prerequisites that received evidence from this very response are excluded:
        # one error must not count both against the target concept and as proof
        # that its prerequisite is weak (double counting).
        implicated = {e.concept_id for e in ctx.analysis.evidence}
        prereqs = [p for p in ctx.prerequisites.get(concept, []) if p not in implicated]
        weak = [p for p in prereqs if ctx.learner.get_mastery(p) < self.t.weak_prerequisite]
        return min(weak, key=lambda p: ctx.learner.get_mastery(p)) if weak else None

    def _base_action(self, mastery: float, concept: str | None, ctx: PolicyContext, trace: list[str],
                     high_mastery_action: A) -> tuple[A, str | None]:
        if mastery < self.t.prerequisite_review:
            weak = self._weak_prerequisite(concept, ctx)
            if weak:
                trace.append(f"mastery({concept})={mastery:.2f} < {self.t.prerequisite_review} and prerequisite {weak} is weak -> PREREQUISITE_REVIEW")
                return A.PREREQUISITE_REVIEW, weak
            trace.append(f"mastery({concept})={mastery:.2f} < {self.t.prerequisite_review} but prerequisites are not weak -> high-support GUIDED_HINT")
            return A.GUIDED_HINT, concept
        if mastery < self.t.guided_hint:
            trace.append(f"mastery({concept})={mastery:.2f} < {self.t.guided_hint} -> GUIDED_HINT")
            return A.GUIDED_HINT, concept
        if mastery < self.t.socratic:
            trace.append(f"mastery({concept})={mastery:.2f} < {self.t.socratic} -> SOCRATIC_QUESTION")
            return A.SOCRATIC_QUESTION, concept
        trace.append(f"mastery({concept})={mastery:.2f} >= {self.t.socratic} -> {high_mastery_action.value}")
        return high_mastery_action, concept

    @staticmethod
    def _support(mastery: float, ctx: PolicyContext, action: A) -> SupportLevel:
        if mastery < 0.3 or ctx.consecutive_errors >= 2 or action in (A.WORKED_EXAMPLE, A.PREREQUISITE_REVIEW, A.DIRECT_EXPLANATION):
            return "high"
        if mastery < 0.6:
            return "medium"
        return "low"

    # ----------------------------------------------------------------- main
    def decide(self, ctx: PolicyContext) -> ActionDecision:
        an = ctx.analysis
        trace: list[str] = [f"analysis: {an.response_type.value}/{an.correctness.value}"]
        concept, misconception = self._target_concept(ctx)
        mastery = ctx.learner.get_mastery(concept) if concept else 0.5
        reveal = False
        action: A
        target = concept

        if an.correctness == Correctness.AMBIGUOUS:
            action = A.CLARIFICATION_REQUEST
            reason = "The response could not be interpreted reliably, so the tutor asks for clarification instead of guessing."
            trace.append("ambiguous/unsupported -> CLARIFICATION_REQUEST")
        elif an.correctness == Correctness.CORRECT:
            if an.is_final:
                action, reveal = A.POSITIVE_FEEDBACK, True
                reason = "The student found the solution; confirm it and name the technique used."
                trace.append("correct final answer -> POSITIVE_FEEDBACK")
            elif mastery >= self.t.socratic and A.KNOWLEDGE_CHECK.value not in ctx.recent_actions[-2:]:
                action = A.KNOWLEDGE_CHECK
                reason = f"Correct step and high estimated mastery ({mastery:.2f}); probe the justification."
                trace.append(f"correct step, mastery {mastery:.2f} >= {self.t.socratic} -> KNOWLEDGE_CHECK")
            else:
                action = A.POSITIVE_FEEDBACK
                reason = "Correct step; reinforce it and prompt the next step."
                trace.append("correct step -> POSITIVE_FEEDBACK")
        elif an.correctness == Correctness.HELP_SEEKING:
            if an.help_request_type == "example" or ctx.help_requests_in_row >= self.t.worked_example_after_help_requests:
                action = A.WORKED_EXAMPLE
                reason = "The student explicitly asked for an example." if an.help_request_type == "example" else \
                    f"Repeated help requests ({ctx.help_requests_in_row + 1}); show an analogous worked example."
                trace.append(f"help request ({an.help_request_type}, in a row={ctx.help_requests_in_row}) -> WORKED_EXAMPLE")
            elif an.help_request_type == "explanation":
                action = A.DIRECT_EXPLANATION
                reason = "The student explicitly asked for an explanation."
                trace.append("help request (explanation) -> DIRECT_EXPLANATION")
            else:
                action, target = self._base_action(mastery, concept, ctx, trace, A.SOCRATIC_QUESTION)
                reason = f"Help request; support adapted to estimated mastery of {concept} ({mastery:.2f})."
        elif an.correctness == Correctness.PARTIALLY_CORRECT:
            action = A.SOCRATIC_QUESTION if mastery >= self.t.prerequisite_review else A.GUIDED_HINT
            reason = "The step is partly right; ask a question that makes the student notice what is missing."
            trace.append(f"partially correct, mastery {mastery:.2f} -> {action.value}")
        else:  # incorrect
            occurrences = ctx.learner.misconceptions[misconception].occurrences if misconception and misconception in ctx.learner.misconceptions else 0
            severity = ctx.misconception_severity.get(misconception or "", "medium")
            errors = ctx.consecutive_errors + 1
            if errors >= self.t.worked_example_after_errors:
                action = A.WORKED_EXAMPLE
                reason = f"{errors} consecutive errors; switch to a worked example on an analogous equation."
                trace.append(f"consecutive errors {errors} >= {self.t.worked_example_after_errors} -> WORKED_EXAMPLE")
            elif misconception and occurrences >= self.t.error_explanation_after_occurrences:
                action = A.ERROR_EXPLANATION
                reason = f"Misconception '{misconception}' observed {occurrences} times; name it and explain the violated property."
                trace.append(f"misconception recurrence {occurrences} >= {self.t.error_explanation_after_occurrences} -> ERROR_EXPLANATION")
            elif misconception and severity == "high" and mastery < self.t.prerequisite_review and self._weak_prerequisite(concept, ctx):
                weak = self._weak_prerequisite(concept, ctx)
                action, target = A.PREREQUISITE_REVIEW, weak
                reason = f"High-severity misconception with weak prerequisite {weak}."
                trace.append(f"severity high, prerequisite {weak} weak -> PREREQUISITE_REVIEW")
            else:
                action, target = self._base_action(mastery, concept, ctx, trace, A.KNOWLEDGE_CHECK)
                if misconception:
                    reason = f"Incorrect response showing '{misconception}'; mastery of {concept} is {mastery:.2f}, so the intervention is {action.value}."
                else:
                    reason = f"Incorrect response; mastery of {concept} is {mastery:.2f}, so the intervention is {action.value}."

        # anti-repetition: the same scaffold twice in a row has not worked
        hint_level = 1 + sum(1 for a in ctx.recent_actions[-3:] if a == action.value)
        if action in ESCALATION and ctx.recent_actions[-2:] == [action.value, action.value]:
            new_action = ESCALATION[action]
            trace.append(f"anti-repetition: {action.value} used twice in a row -> {new_action.value}")
            reason += f" (Escalated from {action.value} to avoid a repetitive hint.)"
            action = new_action
            hint_level = 3
        support = self._support(ctx.learner.get_mastery(target) if target else mastery, ctx, action)
        return ActionDecision(
            action=action, reason=reason, target_concept=target, support_level=support,
            target_misconception=misconception, reveal_answer_allowed=reveal,
            hint_level=min(hint_level, 3), rule_trace=trace,
        )
