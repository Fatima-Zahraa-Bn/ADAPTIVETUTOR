"""Approach A: rule-based heuristic mastery scores.

score <- clamp(score + increment)  on a correct assessment
score <- clamp(score - decrement)  on an incorrect assessment

Values are heuristic *scores* in [0, 1], not probabilities. The asymmetric step
(errors weigh more) is a design choice, not an empirical finding.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


class RuleBasedParams(BaseModel):
    initial: float = Field(0.5, ge=0, le=1)
    increment: float = Field(0.10, gt=0, le=1)
    decrement: float = Field(0.15, gt=0, le=1)


class RuleBasedTracker:
    name = "rule_based"

    def __init__(self, params: RuleBasedParams | None = None) -> None:
        self.params = params or RuleBasedParams()

    def initial(self, concept_id: str) -> float:
        return self.params.initial

    def update(self, concept_id: str, prior: float, correct: bool) -> float:
        delta = self.params.increment if correct else -self.params.decrement
        return clamp(prior + delta)
