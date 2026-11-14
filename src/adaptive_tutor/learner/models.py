"""Learner-state data contracts and the tracker interface.

Mastery values are *estimates* produced by either a heuristic tracker (scores)
or BKT with fixed, uncalibrated prototype parameters. Neither should be read as
an empirically calibrated probability of knowing a concept.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Protocol

from pydantic import BaseModel, Field

SupportLevel = Literal["low", "medium", "high"]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MisconceptionStatus(str, Enum):
    ACTIVE = "active"
    POSSIBLY_RESOLVED = "possibly_resolved"
    RESOLVED = "resolved"


class MisconceptionRecord(BaseModel):
    misconception_id: str
    occurrences: int = 0
    last_detected_at: str | None = None
    last_detected_interaction: int | None = None
    status: MisconceptionStatus = MisconceptionStatus.ACTIVE
    consecutive_correct: int = Field(0, description="Correct assessments on associated concepts since last detection")


class MisconceptionResolutionRule(BaseModel):
    """One correct response is never enough to resolve a misconception."""

    possibly_resolved_after: int = Field(2, ge=2)
    resolved_after: int = Field(4, ge=3)


class LearnerState(BaseModel):
    student_id: str
    mastery: dict[str, float] = Field(default_factory=dict)
    misconceptions: dict[str, MisconceptionRecord] = Field(default_factory=dict)
    interaction_count: int = 0
    assessment_count: int = 0
    support_level: SupportLevel = "medium"
    tracker: Literal["bkt", "rule_based"] = "bkt"
    initialization: Literal["synthetic_assumption", "diagnostic", "default_prior"] = "default_prior"
    updated_at: str = Field(default_factory=utcnow)

    def get_mastery(self, concept_id: str, default: float = 0.5) -> float:
        return self.mastery.get(concept_id, default)

    @property
    def active_misconceptions(self) -> list[str]:
        return [m for m, r in self.misconceptions.items() if r.status == MisconceptionStatus.ACTIVE]

    def summary(self, concepts: list[str] | None = None) -> str:
        """Short text for prompts (labelled as estimates)."""
        keys = concepts or sorted(self.mastery)
        parts = [f"{c}={self.get_mastery(c):.2f}" for c in keys]
        label = "heuristic scores" if self.tracker == "rule_based" else "BKT estimates (uncalibrated)"
        mis = ", ".join(self.active_misconceptions) or "none"
        return f"Mastery ({label}): {', '.join(parts)}. Active misconceptions: {mis}. Support level: {self.support_level}."

    def to_public_dict(self) -> dict:
        """Compact form matching the specification's ``learner_state`` example."""
        return {
            "student_id": self.student_id,
            "mastery": {k: round(v, 4) for k, v in self.mastery.items()},
            "misconceptions": self.active_misconceptions,
            "interaction_count": self.interaction_count,
            "support_level": self.support_level,
        }


class KnowledgeTracker(Protocol):
    """Interface shared by the rule-based and BKT trackers (swappable)."""

    name: str

    def initial(self, concept_id: str) -> float: ...

    def update(self, concept_id: str, prior: float, correct: bool) -> float: ...


def support_level_for(mastery: float, consecutive_errors: int = 0) -> SupportLevel:
    if mastery < 0.4 or consecutive_errors >= 2:
        return "high"
    if mastery < 0.7:
        return "medium"
    return "low"
