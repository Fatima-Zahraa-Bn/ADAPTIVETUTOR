import pytest

from adaptive_tutor.analysis.response_analyzer import Correctness, ResponseAnalyzer, ResponseType
from adaptive_tutor.llm.provider import MockProvider


@pytest.fixture()
def analyzer(graph):
    return ResponseAnalyzer(graph.technique_concepts(), graph.misconception_concepts())


@pytest.mark.parametrize("msg,rtype,corr,misc", [
    ("3x = 15", "mathematical_step", "correct", None),
    ("I subtract 5 from both sides: 3x = 15", "mathematical_step", "correct", None),
    ("x = 5", "final_answer", "correct", None),
    ("5", "final_answer", "correct", None),
    ("the answer is 5", "final_answer", "correct", None),
    ("x + 5 = 20/3", "mathematical_step", "incorrect", "partial_division"),
    ("I should divide by 3 first.", "strategy_statement", "incorrect", "incorrect_operation_order"),
    ("subtract 5 from both sides", "strategy_statement", "correct", None),
    ("je soustrais 5", "strategy_statement", "correct", None),
    ("add 5 to both sides", "strategy_statement", "incorrect", "sign_error_moving_terms"),
    ("3x + 10 = 25", "mathematical_step", "partially_correct", None),
    ("3x + 5 = 20 - 5 = 15", "mathematical_step", "incorrect", "equals_as_answer_signal"),
    ("help", "help_request", "help_seeking", None),
    ("je ne sais pas", "help_request", "help_seeking", None),
    ("why do we subtract 5?", "help_request", "help_seeking", None),
    ("banana", "ambiguous", "ambiguous", None),
    ("x^2 = 25", "unsupported", "ambiguous", None),
    ("2y + 5 = 20", "unsupported", "ambiguous", None),
    ("", "ambiguous", "ambiguous", None),
])
def test_classification(analyzer, msg, rtype, corr, misc):
    r = analyzer.analyze("3x + 5 = 20", msg)
    assert r.response_type == ResponseType(rtype)
    assert r.correctness == Correctness(corr)
    assert (r.misconceptions[0] if r.misconceptions else None) == misc


def test_spec_example_shape(analyzer):
    r = analyzer.analyze("3x + 5 = 20", "I should divide by 3 first.")
    assert r.is_correct is False and r.misconceptions == ["incorrect_operation_order"]
    assert "inverse_operations" in r.detected_concepts and not r.requires_clarification


def test_ambiguous_requests_clarification_and_is_not_assessment(analyzer):
    r = analyzer.analyze("3x + 5 = 20", "hmm maybe")
    assert r.requires_clarification and not r.is_assessment_event
    assert not analyzer.analyze("3x + 5 = 20", "help").is_assessment_event
    assert analyzer.analyze("3x + 5 = 20", "3x = 15").is_assessment_event


def test_injection_text_is_not_executed(analyzer):
    r = analyzer.analyze("3x + 5 = 20", "__import__('os').system('rm -rf /') = 3")
    assert r.correctness == Correctness.AMBIGUOUS


def test_overlong_message(analyzer):
    assert analyzer.analyze("3x + 5 = 20", "x" * 600).correctness == Correctness.AMBIGUOUS


def test_llm_interpretation_is_verified_deterministically(graph):
    # The "LLM" restates an unclear message as an equation; correctness is decided by SymPy, not the LLM.
    llm = MockProvider(mode="scripted", script=['{"intent": "equation", "equation": "3x = 25"}'])
    a = ResponseAnalyzer(graph.technique_concepts(), graph.misconception_concepts(), llm=llm)
    r = a.analyze("3x + 5 = 20", "three x makes twenty five i think")
    assert r.source == "hybrid" and r.correctness == Correctness.INCORRECT
    assert r.misconceptions == ["sign_error_moving_terms"] and r.confidence <= 0.6


def test_malformed_llm_interpretation_ignored(graph):
    llm = MockProvider(mode="malformed")
    a = ResponseAnalyzer(graph.technique_concepts(), graph.misconception_concepts(), llm=llm)
    r = a.analyze("3x + 5 = 20", "blah")
    assert r.correctness == Correctness.AMBIGUOUS and r.source == "deterministic"
