"""Integrity checks run when the graph is loaded (fail fast at startup)."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

import networkx as nx

from adaptive_tutor.analysis.math_verifier import ParseError, UnsupportedExpressionError, parse_equation
from adaptive_tutor.analysis.misconception_detector import detect_misconception
from adaptive_tutor.domain.models import EDGE_SCHEMA, EdgeType, NodeType

if TYPE_CHECKING:  # pragma: no cover
    from adaptive_tutor.domain.graph import PraxeologicalGraph


class DomainIntegrityError(ValueError):
    def __init__(self, issues: list[str]) -> None:
        super().__init__("Domain graph integrity check failed:\n  - " + "\n  - ".join(issues))
        self.issues = issues


@dataclass
class ValidationReport:
    errors: list[str]
    warnings: list[str]

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_graph(pg: "PraxeologicalGraph", raise_on_error: bool = False) -> ValidationReport:
    errors: list[str] = []
    warnings: list[str] = []
    g = pg.graph

    # 1. every edge endpoint exists and respects the type schema
    for u, v, k in g.edges(keys=True):
        etype = EdgeType(k)
        if "data" not in g.nodes[u] or "data" not in g.nodes[v]:
            errors.append(f"edge {u} -{k}-> {v} references an undefined node")
            continue
        src_ok, dst_ok, _ = EDGE_SCHEMA[etype]
        if g.nodes[u]["type"] not in src_ok or g.nodes[v]["type"] not in dst_ok:
            errors.append(f"edge {u} -{k}-> {v} violates type schema")

    if errors:  # remaining checks assume consistent nodes
        return _finish(errors, warnings, raise_on_error)

    # 2. praxeological completeness
    for n in pg.nodes_of_type(NodeType.TASK_TYPE):
        if not pg.successors(n.id, EdgeType.SOLVED_BY):
            errors.append(f"task {n.id} has no technique (SOLVED_BY)")
    for n in pg.nodes_of_type(NodeType.TECHNIQUE):
        if not pg.successors(n.id, EdgeType.JUSTIFIED_BY):
            errors.append(f"technique {n.id} has no justification (JUSTIFIED_BY)")
    for n in pg.nodes_of_type(NodeType.TECHNOLOGY):
        if not pg.successors(n.id, EdgeType.GROUNDED_IN):
            errors.append(f"technology {n.id} is not grounded in a theory")

    # 3. prerequisites form a DAG
    dep = nx.DiGraph([(u, v) for u, v, k in g.edges(keys=True) if k == EdgeType.DEPENDS_ON.value])
    if dep.number_of_nodes() and not nx.is_directed_acyclic_graph(dep):
        errors.append(f"cyclic prerequisites: {nx.find_cycle(dep)}")

    # 4. misconceptions: remediation references exist
    for m in pg.misconceptions.values():
        if not pg.has_node(m.remediation.concept) or pg.node(m.remediation.concept).type != NodeType.CONCEPT:
            errors.append(f"misconception {m.id}: remediation concept {m.remediation.concept} missing")
        if not pg.has_node(m.remediation.technique) or pg.node(m.remediation.technique).type != NodeType.TECHNIQUE:
            errors.append(f"misconception {m.id}: remediation technique {m.remediation.technique} missing")
        if not m.associated_concepts:
            errors.append(f"misconception {m.id} has no associated concept")

    # 5. mathematical consistency of every task (checked with the verifier)
    for t in pg.tasks.values():
        try:
            eq = parse_equation(t.equation)
        except (ParseError, UnsupportedExpressionError) as exc:
            errors.append(f"task {t.id}: equation unparseable ({exc})")
            continue
        sol = eq.solution_set()
        if sol.kind != "unique" or sol.value != Fraction(t.solution):
            errors.append(f"task {t.id}: stated solution {t.solution} does not solve {t.equation}")
        for step in t.correct_steps:
            if not parse_equation(step).is_equivalent_to(eq):
                errors.append(f"task {t.id}: correct step '{step}' is not equivalent")
        for bad in t.incorrect_steps:
            if bad.misconception not in pg.misconceptions:
                errors.append(f"task {t.id}: unknown misconception {bad.misconception}")
                continue
            step_eq = parse_equation(bad.step)
            if step_eq.is_equivalent_to(eq):
                errors.append(f"task {t.id}: incorrect step '{bad.step}' is actually valid")
            match = detect_misconception(eq, step_eq)
            if match is None or match.misconception_id != bad.misconception:
                warnings.append(f"task {t.id}: detector labels '{bad.step}' as {match.misconception_id if match else None}, KB says {bad.misconception}")

    return _finish(errors, warnings, raise_on_error)


def _finish(errors: list[str], warnings: list[str], raise_on_error: bool) -> ValidationReport:
    if errors and raise_on_error:
        raise DomainIntegrityError(errors)
    return ValidationReport(errors, warnings)
