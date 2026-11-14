"""Prompt construction.

Coupled system (C) prompt = system instructions + exercise + student message +
relevant domain subgraph + learner-state summary + selected pedagogical action +
output constraints. Baselines (A, B) use :func:`build_baseline_prompt`.
"""

from __future__ import annotations

import json
from functools import lru_cache

from pydantic import BaseModel, Field

from adaptive_tutor.analysis.response_analyzer import AnalysisResult
from adaptive_tutor.domain.models import RemediationPlan
from adaptive_tutor.pedagogy.actions import ACTION_DESCRIPTIONS, ActionDecision
from config.settings import PROMPTS_DIR

PROMPT_VERSION = "v1.0"


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")


class NextStepInfo(BaseModel):
    description: str
    operation: str
    undo_phrase: str
    term_display: str | None = None
    technique_name: str
    justification: str | None = None


class AnalogExample(BaseModel):
    task_id: str
    equation: str
    steps: list[str]
    step_descriptions: list[str]
    solution: str


class GenerationContext(BaseModel):
    exercise_id: str
    original_equation: str
    current_equation: str
    student_message: str
    analysis: AnalysisResult
    decision: ActionDecision
    learner_summary: str = ""
    subgraph_text: str = ""
    target_concept_name: str | None = None
    target_concept_description: str | None = None
    remediation: RemediationPlan | None = None
    next_step: NextStepInfo | None = None
    analog: AnalogExample | None = None
    mini_example: str | None = None
    mini_example_equations: list[str] = Field(default_factory=list)
    solution_value: str = Field("", description="Used by the validator only; never put in prompts")


def build_tutor_prompt(ctx: GenerationContext) -> tuple[str, str]:
    d = ctx.decision
    system = load_prompt("tutor").replace("{action}", d.action.value)
    payload = {
        "exercise": ctx.original_equation,
        "current_equation": ctx.current_equation,
        "student_message": ctx.student_message,
        "verification": {
            "response_type": ctx.analysis.response_type.value,
            "correctness": ctx.analysis.correctness.value,
            "misconceptions": ctx.analysis.misconceptions,
            "reasoning": ctx.analysis.reasoning,
        },
        "selected_action": {
            "action": d.action.value,
            "meaning": ACTION_DESCRIPTIONS[d.action],
            "reason": d.reason,
            "target_concept": d.target_concept,
            "target_concept_name": ctx.target_concept_name,
            "support_level": d.support_level,
            "hint_level": d.hint_level,
            "reveal_answer_allowed": d.reveal_answer_allowed,
        },
        "learner_state": ctx.learner_summary,
        "domain_knowledge": ctx.subgraph_text,
        "next_step": ctx.next_step.model_dump() if ctx.next_step else None,
        "remediation": ctx.remediation.model_dump() if ctx.remediation else None,
        "analogous_example": ctx.analog.model_dump() if ctx.analog else None,
        "prerequisite_mini_exercise": ctx.mini_example,
    }
    return system, json.dumps(payload, ensure_ascii=False, indent=1)


def build_baseline_prompt(exercise: str, student_message: str, history: list[dict[str, str]],
                          misconception_labels: list[str], learner_summary: str | None = None) -> tuple[str, str]:
    """System A (learner_summary=None) and System B (with explicit learner state)."""
    learner_block = (f"\nWhat we know about this learner (estimates, not certainties): {learner_summary}\n"
                     "Adapt the amount of support to this learner.") if learner_summary else ""
    system = (load_prompt("baseline").replace("{learner_block}", learner_block)
              .replace("{misconception_labels}", ", ".join(misconception_labels)))
    user = json.dumps({"exercise": exercise, "conversation_history": history[-6:], "student_message": student_message},
                      ensure_ascii=False, indent=1)
    return system, user
