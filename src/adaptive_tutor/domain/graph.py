"""Praxeological knowledge graph (NetworkX MultiDiGraph with typed nodes/edges)."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from adaptive_tutor.domain.models import (
    DomainNode,
    DomainSubgraph,
    EdgeType,
    Misconception,
    NodeType,
    RemediationPlan,
    Task,
)
from adaptive_tutor.domain.repository import DomainData, load_domain_data, to_node


class UnknownNodeError(KeyError):
    pass


class PraxeologicalGraph:
    """Typed directed graph over tasks, techniques, technologies, theories,
    concepts and misconceptions, plus the query API used by the tutor."""

    def __init__(self, data: DomainData, validate: bool = True) -> None:
        self.data = data
        self.graph = nx.MultiDiGraph()
        self.tasks: dict[str, Task] = {t.id: t for t in data.tasks}
        self.misconceptions: dict[str, Misconception] = {m.id: m for m in data.misconceptions}
        self._build()
        if validate:
            from adaptive_tutor.domain.validation import validate_graph

            validate_graph(self, raise_on_error=True)

    @classmethod
    def from_directory(cls, domain_dir: Path, validate: bool = True) -> "PraxeologicalGraph":
        return cls(load_domain_data(domain_dir), validate=validate)

    # ---------------------------------------------------------------- build
    def _add_node(self, node: DomainNode) -> None:
        self.graph.add_node(node.id, data=node, type=node.type)

    def _add_edge(self, src: str, dst: str, etype: EdgeType) -> None:
        self.graph.add_edge(src, dst, key=etype.value, type=etype)

    def _build(self) -> None:
        d = self.data
        for c in d.concepts:
            self._add_node(to_node(c, NodeType.CONCEPT))
        for th in d.theories:
            self._add_node(to_node(th, NodeType.THEORY))
        for tg in d.technologies:
            self._add_node(to_node(tg, NodeType.TECHNOLOGY))
        for tq in d.techniques:
            self._add_node(to_node(tq, NodeType.TECHNIQUE))
        for t in d.tasks:
            self._add_node(DomainNode(id=t.id, type=NodeType.TASK_TYPE, name=t.name, description=t.description,
                                      difficulty=t.difficulty, metadata={"equation": t.equation, "family": t.family, **t.metadata}))
        for m in d.misconceptions:
            self._add_node(DomainNode(id=m.id, type=NodeType.MISCONCEPTION, name=m.name, description=m.description,
                                      difficulty=m.difficulty, metadata={"severity": m.severity}))
        # edges -----------------------------------------------------------
        for c in d.concepts:
            for dep in c.get("depends_on", []):
                self._add_edge(c["id"], dep, EdgeType.DEPENDS_ON)
        for tg in d.technologies:
            for th in tg.get("grounded_in", []):
                self._add_edge(tg["id"], th, EdgeType.GROUNDED_IN)
        for tq in d.techniques:
            for j in tq.get("justified_by", []):
                self._add_edge(tq["id"], j, EdgeType.JUSTIFIED_BY)
            for c in tq.get("requires", []):
                self._add_edge(tq["id"], c, EdgeType.REQUIRES)
            for m in tq.get("error_prone", []):
                self._add_edge(tq["id"], m, EdgeType.ASSOCIATED_WITH_ERROR)
        for t in d.tasks:
            for tq in t.solved_by:
                self._add_edge(t.id, tq, EdgeType.SOLVED_BY)
            for c in t.requires:
                self._add_edge(t.id, c, EdgeType.REQUIRES)
        for m in d.misconceptions:
            for target in m.contradicts:
                self._add_edge(m.id, target, EdgeType.CONTRADICTS)
            for c in m.associated_concepts:
                self._add_edge(c, m.id, EdgeType.ASSOCIATED_WITH_ERROR)

    # -------------------------------------------------------------- helpers
    def node(self, node_id: str) -> DomainNode:
        if node_id not in self.graph:
            raise UnknownNodeError(node_id)
        return self.graph.nodes[node_id]["data"]

    def has_node(self, node_id: str) -> bool:
        return node_id in self.graph

    def nodes_of_type(self, node_type: NodeType) -> list[DomainNode]:
        return [d["data"] for _, d in self.graph.nodes(data=True) if d["type"] == node_type]

    def successors(self, node_id: str, etype: EdgeType) -> list[str]:
        self.node(node_id)
        return [v for _, v, k in self.graph.out_edges(node_id, keys=True) if k == etype.value]

    def predecessors(self, node_id: str, etype: EdgeType) -> list[str]:
        self.node(node_id)
        return [u for u, _, k in self.graph.in_edges(node_id, keys=True) if k == etype.value]

    def edges(self) -> list[tuple[str, str, str]]:
        return [(u, v, k) for u, v, k in self.graph.edges(keys=True)]

    # ----------------------------------------------------------- query API
    def get_required_concepts(self, task_id: str) -> list[str]:
        """Concepts required by the task directly and through its techniques."""
        concepts = list(self.successors(task_id, EdgeType.REQUIRES))
        for tq in self.successors(task_id, EdgeType.SOLVED_BY):
            for c in self.successors(tq, EdgeType.REQUIRES):
                if c not in concepts:
                    concepts.append(c)
        return concepts

    def get_applicable_techniques(self, task_id: str) -> list[str]:
        return self.successors(task_id, EdgeType.SOLVED_BY)

    def get_technique_justification(self, technique_id: str) -> list[DomainNode]:
        return [self.node(j) for j in self.successors(technique_id, EdgeType.JUSTIFIED_BY)]

    def get_prerequisites(self, concept_id: str, transitive: bool = False) -> list[str]:
        direct = self.successors(concept_id, EdgeType.DEPENDS_ON)
        if not transitive:
            return direct
        seen: list[str] = []
        stack = list(direct)
        while stack:
            c = stack.pop(0)
            if c not in seen:
                seen.append(c)
                stack.extend(self.successors(c, EdgeType.DEPENDS_ON))
        return seen

    def get_related_misconceptions(self, concept_id: str) -> list[str]:
        return self.successors(concept_id, EdgeType.ASSOCIATED_WITH_ERROR)

    def get_recommended_remediation(self, misconception_id: str) -> RemediationPlan:
        m = self.misconceptions.get(misconception_id)
        if m is None:
            raise UnknownNodeError(misconception_id)
        tech = self.node(m.remediation.technique)
        return RemediationPlan(
            misconception_id=m.id, misconception_name=m.name, severity=m.severity,
            target_concept=m.remediation.concept, technique_id=tech.id, technique_name=tech.name,
            justifications=[j.metadata.get("statement", j.description) for j in self.get_technique_justification(tech.id)],
            strategy=m.remediation.strategy, prompt_hint=m.remediation.prompt_hint,
            prerequisites=self.get_prerequisites(m.remediation.concept),
        )

    def get_task(self, task_id: str) -> Task:
        if task_id not in self.tasks:
            raise UnknownNodeError(task_id)
        return self.tasks[task_id]

    def find_analogous_task(self, task_id: str) -> Task | None:
        """Another task of the same family (for worked examples)."""
        task = self.get_task(task_id)
        candidates = [t for t in self.tasks.values() if t.family == task.family and t.id != task.id]
        if not candidates:
            candidates = [t for t in self.tasks.values() if set(t.solved_by) & set(task.solved_by) and t.id != task.id]
        return sorted(candidates, key=lambda t: (abs(t.difficulty - task.difficulty), t.id))[0] if candidates else None

    def technique_concepts(self) -> dict[str, list[str]]:
        return {n.id: self.successors(n.id, EdgeType.REQUIRES) for n in self.nodes_of_type(NodeType.TECHNIQUE)}

    def misconception_concepts(self) -> dict[str, list[str]]:
        return {m.id: list(m.associated_concepts) for m in self.misconceptions.values()}

    def get_subgraph(self, task_id: str) -> DomainSubgraph:
        """Only the knowledge relevant to one exercise (not the whole graph):
        task -> techniques -> technologies -> theories, required concepts and
        their direct prerequisites, and misconceptions linked to the techniques
        or concepts involved."""
        ids: list[str] = [task_id]

        def add(i: str) -> None:
            if i not in ids:
                ids.append(i)

        techniques = self.get_applicable_techniques(task_id)
        for tq in techniques:
            add(tq)
            for j in self.successors(tq, EdgeType.JUSTIFIED_BY):
                add(j)
                for th in self.successors(j, EdgeType.GROUNDED_IN):
                    add(th)
        concepts = self.get_required_concepts(task_id)
        for c in concepts:
            add(c)
            for p in self.get_prerequisites(c):
                add(p)
        for tq in techniques:
            for m in self.successors(tq, EdgeType.ASSOCIATED_WITH_ERROR):
                add(m)
        for c in concepts:
            for m in self.get_related_misconceptions(c):
                add(m)
        sub = self.graph.subgraph(ids)
        return DomainSubgraph(
            task_id=task_id,
            nodes=[self.node(i) for i in ids],
            edges=[(u, v, k) for u, v, k in sub.edges(keys=True)],
        )
