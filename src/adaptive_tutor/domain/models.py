"""Typed data contracts for the praxeological (ATD) domain model.

Anthropological Theory of the Didactic (Chevallard, 1999): a praxeology is a
quadruple [T / tau / theta / Theta]:

* T      - a *type of task*            -> NodeType.TASK_TYPE
* tau    - a *technique* solving T     -> NodeType.TECHNIQUE
* theta  - a *technology*: discourse   -> NodeType.TECHNOLOGY
           justifying the technique
* Theta  - a *theory* grounding theta  -> NodeType.THEORY

We add two didactic node types that the ATD quadruple does not name explicitly
but that tutoring needs: CONCEPT (knowledge components tracked by the learner
model) and MISCONCEPTION (documented erroneous conceptions).
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class NodeType(str, Enum):
    TASK_TYPE = "TASK_TYPE"
    TECHNIQUE = "TECHNIQUE"
    TECHNOLOGY = "TECHNOLOGY"
    THEORY = "THEORY"
    CONCEPT = "CONCEPT"
    MISCONCEPTION = "MISCONCEPTION"


class EdgeType(str, Enum):
    SOLVED_BY = "SOLVED_BY"
    JUSTIFIED_BY = "JUSTIFIED_BY"
    GROUNDED_IN = "GROUNDED_IN"
    REQUIRES = "REQUIRES"
    DEPENDS_ON = "DEPENDS_ON"
    CONTRADICTS = "CONTRADICTS"
    ASSOCIATED_WITH_ERROR = "ASSOCIATED_WITH_ERROR"


# Semantics of every edge type: (allowed source types, allowed target types, meaning)
EDGE_SCHEMA: dict[EdgeType, tuple[set[NodeType], set[NodeType], str]] = {
    EdgeType.SOLVED_BY: ({NodeType.TASK_TYPE}, {NodeType.TECHNIQUE},
                         "Task type T can be accomplished with technique tau (praxis block)."),
    EdgeType.JUSTIFIED_BY: ({NodeType.TECHNIQUE}, {NodeType.TECHNOLOGY},
                            "Technique tau is explained/validated by technology theta (logos block)."),
    EdgeType.GROUNDED_IN: ({NodeType.TECHNOLOGY}, {NodeType.THEORY},
                           "Technology theta is itself justified within theory Theta."),
    EdgeType.REQUIRES: ({NodeType.TASK_TYPE, NodeType.TECHNIQUE}, {NodeType.CONCEPT},
                        "Performing the task / technique mobilises the concept (knowledge component assessed)."),
    EdgeType.DEPENDS_ON: ({NodeType.CONCEPT}, {NodeType.CONCEPT},
                          "Source concept has the target concept as a prerequisite (must form a DAG)."),
    EdgeType.CONTRADICTS: ({NodeType.MISCONCEPTION}, {NodeType.TECHNOLOGY, NodeType.CONCEPT},
                           "The misconception violates the property stated by the technology/concept."),
    EdgeType.ASSOCIATED_WITH_ERROR: ({NodeType.CONCEPT, NodeType.TECHNIQUE}, {NodeType.MISCONCEPTION},
                                     "Learners working on the concept / applying the technique are prone to the misconception."),
}


class DomainNode(BaseModel):
    id: str
    type: NodeType
    name: str
    description: str = ""
    difficulty: int = Field(1, ge=1, le=5)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IncorrectStep(BaseModel):
    step: str
    misconception: str


class Task(BaseModel):
    """An exercise-level task type (T) with reference solution data."""

    id: str
    name: str
    equation: str
    solution: str
    description: str = ""
    difficulty: int = Field(1, ge=1, le=5)
    family: str
    solved_by: list[str]
    requires: list[str]
    correct_steps: list[str] = Field(default_factory=list)
    incorrect_steps: list[IncorrectStep] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Remediation(BaseModel):
    concept: str
    technique: str
    strategy: str
    prompt_hint: str


class Misconception(BaseModel):
    id: str
    name: str
    description: str
    severity: Literal["low", "medium", "high"]
    difficulty: int = Field(1, ge=1, le=5)
    contradicts: list[str] = Field(default_factory=list)
    associated_concepts: list[str]
    remediation: Remediation
    example: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RemediationPlan(BaseModel):
    """Output of get_recommended_remediation: everything a policy/generator needs."""

    misconception_id: str
    misconception_name: str
    severity: str
    target_concept: str
    technique_id: str
    technique_name: str
    justifications: list[str]
    strategy: str
    prompt_hint: str
    prerequisites: list[str]


class DomainSubgraph(BaseModel):
    """The slice of the praxeological graph relevant to one exercise."""

    task_id: str
    nodes: list[DomainNode]
    edges: list[tuple[str, str, str]]

    def node_ids(self) -> set[str]:
        return {n.id for n in self.nodes}

    def by_type(self, node_type: NodeType) -> list[DomainNode]:
        return [n for n in self.nodes if n.type == node_type]

    def to_prompt_context(self) -> str:
        """Compact, human-readable rendering for LLM prompts."""
        lines: list[str] = []
        for label, nt in (("Task", NodeType.TASK_TYPE), ("Techniques", NodeType.TECHNIQUE),
                          ("Justifications", NodeType.TECHNOLOGY), ("Theory", NodeType.THEORY),
                          ("Concepts", NodeType.CONCEPT), ("Known misconceptions", NodeType.MISCONCEPTION)):
            nodes = self.by_type(nt)
            if not nodes:
                continue
            lines.append(f"{label}:")
            for n in nodes:
                extra = n.metadata.get("statement") or n.description
                lines.append(f"  - {n.name}: {extra}")
        return "\n".join(lines)
