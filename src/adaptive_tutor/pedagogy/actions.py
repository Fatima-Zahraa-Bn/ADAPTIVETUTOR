"""Explicit, interpretable pedagogical actions and the decision contract."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from adaptive_tutor.learner.models import SupportLevel


class PedagogicalAction(str, Enum):
    DIRECT_EXPLANATION = "DIRECT_EXPLANATION"
    GUIDED_HINT = "GUIDED_HINT"
    SOCRATIC_QUESTION = "SOCRATIC_QUESTION"
    PREREQUISITE_REVIEW = "PREREQUISITE_REVIEW"
    WORKED_EXAMPLE = "WORKED_EXAMPLE"
    POSITIVE_FEEDBACK = "POSITIVE_FEEDBACK"
    ERROR_EXPLANATION = "ERROR_EXPLANATION"
    KNOWLEDGE_CHECK = "KNOWLEDGE_CHECK"
    # Extension: the specification requires asking for clarification on
    # ambiguous input; a dedicated action keeps that decision explicit.
    CLARIFICATION_REQUEST = "CLARIFICATION_REQUEST"


ACTION_DESCRIPTIONS: dict[PedagogicalAction, str] = {
    PedagogicalAction.DIRECT_EXPLANATION: "Explain the relevant property and why the next step is valid.",
    PedagogicalAction.GUIDED_HINT: "Give a targeted hint toward the next step without revealing the answer.",
    PedagogicalAction.SOCRATIC_QUESTION: "Ask a question that makes the student find the issue or next step.",
    PedagogicalAction.PREREQUISITE_REVIEW: "Briefly review a weak prerequisite concept with a mini exercise.",
    PedagogicalAction.WORKED_EXAMPLE: "Solve an analogous (different) equation step by step, then return.",
    PedagogicalAction.POSITIVE_FEEDBACK: "Confirm the correct step, name what was done, prompt the next step.",
    PedagogicalAction.ERROR_EXPLANATION: "Name the specific error and the property it violates.",
    PedagogicalAction.KNOWLEDGE_CHECK: "Ask the student to justify or verify (e.g. by substitution).",
    PedagogicalAction.CLARIFICATION_REQUEST: "Ask the student to restate the step as an equation or operation.",
}


class ActionDecision(BaseModel):
    """Every decision carries its rationale (interpretability requirement)."""

    action: PedagogicalAction
    reason: str
    target_concept: str | None
    support_level: SupportLevel
    target_misconception: str | None = None
    reveal_answer_allowed: bool = False
    hint_level: int = Field(1, ge=1, le=3, description="Escalates when similar help was already given")
    rule_trace: list[str] = Field(default_factory=list)
