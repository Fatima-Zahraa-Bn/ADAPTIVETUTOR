import json

import pytest

from adaptive_tutor.domain.graph import PraxeologicalGraph
from adaptive_tutor.domain.models import EdgeType, NodeType
from adaptive_tutor.domain.validation import DomainIntegrityError, validate_graph


def test_graph_loads_and_is_valid(graph):
    report = validate_graph(graph)
    assert report.ok, report.errors
    assert report.warnings == []  # every KB incorrect step is diagnosed as labelled


def test_knowledge_base_size(graph):
    assert len(graph.nodes_of_type(NodeType.TASK_TYPE)) >= 15
    assert len(graph.nodes_of_type(NodeType.TECHNIQUE)) >= 10
    assert len(graph.nodes_of_type(NodeType.MISCONCEPTION)) >= 10


def test_every_task_has_technique_and_every_technique_a_justification(graph):
    for t in graph.nodes_of_type(NodeType.TASK_TYPE):
        assert graph.get_applicable_techniques(t.id)
    for tq in graph.nodes_of_type(NodeType.TECHNIQUE):
        justs = graph.get_technique_justification(tq.id)
        assert justs and all(j.type == NodeType.TECHNOLOGY for j in justs)
        for j in justs:
            assert graph.successors(j.id, EdgeType.GROUNDED_IN)


def test_queries(graph):
    assert "tech_two_step_isolation" in graph.get_applicable_techniques("task_08")
    req = graph.get_required_concepts("task_08")
    assert "transformation_order" in req and "variable_isolation" in req
    assert set(graph.get_prerequisites("variable_isolation")) == {"addition_subtraction", "multiplication_division"}
    assert "equality_preservation" in graph.get_prerequisites("variable_isolation", transitive=True)
    assert "distribution_error" in graph.get_related_misconceptions("distributive_property")
    plan = graph.get_recommended_remediation("partial_division")
    assert plan.technique_id == "tech_two_step_isolation" and plan.justifications


def test_subgraph_is_relevant_slice(graph):
    sub = graph.get_subgraph("task_01")
    ids = sub.node_ids()
    assert "task_01" in ids and "tech_subtract_constant" in ids and "just_additive_equality" in ids
    assert "task_12" not in ids and "distributive_property" not in ids
    assert len(ids) < graph.graph.number_of_nodes()
    assert "Additive property of equality" in sub.to_prompt_context()


def test_edge_semantics_enforced(tmp_domain):
    path = tmp_domain / "techniques.json"
    data = json.loads(path.read_text())
    data["techniques"][0]["justified_by"] = ["theory_elementary_algebra"]  # technique -> theory is not allowed
    path.write_text(json.dumps(data))
    with pytest.raises(DomainIntegrityError):
        PraxeologicalGraph.from_directory(tmp_domain)


def test_missing_justification_detected(tmp_domain):
    path = tmp_domain / "techniques.json"
    data = json.loads(path.read_text())
    data["techniques"][0]["justified_by"] = []
    path.write_text(json.dumps(data))
    with pytest.raises(DomainIntegrityError, match="no justification"):
        PraxeologicalGraph.from_directory(tmp_domain)


def test_cyclic_prerequisites_detected(tmp_domain):
    path = tmp_domain / "concepts.json"
    data = json.loads(path.read_text())
    for c in data["concepts"]:
        if c["id"] == "integer_arithmetic":
            c["depends_on"] = ["variable_isolation"]
    path.write_text(json.dumps(data))
    with pytest.raises(DomainIntegrityError, match="cyclic"):
        PraxeologicalGraph.from_directory(tmp_domain)


def test_wrong_task_solution_detected(tmp_domain):
    path = tmp_domain / "tasks.json"
    data = json.loads(path.read_text())
    data["tasks"][0]["solution"] = "8"
    path.write_text(json.dumps(data))
    with pytest.raises(DomainIntegrityError, match="does not solve"):
        PraxeologicalGraph.from_directory(tmp_domain)


def test_analogous_task_same_family(graph):
    analog = graph.find_analogous_task("task_08")
    assert analog is not None and analog.family == "two_step" and analog.id != "task_08"
