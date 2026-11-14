"""Loading the JSON knowledge base into typed objects.

The domain is entirely data-driven: replacing the files in ``data/domain`` with
another praxeological knowledge base (same schema) changes the domain without
touching the architecture.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from adaptive_tutor.domain.models import DomainNode, Misconception, NodeType, Task


class DomainData(BaseModel):
    concepts: list[dict]
    tasks: list[Task]
    techniques: list[dict]
    technologies: list[dict]
    theories: list[dict]
    misconceptions: list[Misconception]


def _read(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def load_domain_data(domain_dir: Path) -> DomainData:
    just = _read(domain_dir / "justifications.json")
    return DomainData(
        concepts=_read(domain_dir / "concepts.json")["concepts"],
        tasks=[Task.model_validate(t) for t in _read(domain_dir / "tasks.json")["tasks"]],
        techniques=_read(domain_dir / "techniques.json")["techniques"],
        technologies=just["technologies"],
        theories=just["theories"],
        misconceptions=[Misconception.model_validate(m) for m in _read(domain_dir / "misconceptions.json")["misconceptions"]],
    )


def to_node(raw: dict, node_type: NodeType) -> DomainNode:
    metadata = dict(raw.get("metadata", {}))
    if "statement" in raw:
        metadata["statement"] = raw["statement"]
    return DomainNode(
        id=raw["id"], type=node_type, name=raw["name"], description=raw.get("description", ""),
        difficulty=raw.get("difficulty", 1), metadata=metadata,
    )
