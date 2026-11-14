from adaptive_tutor.analysis.response_analyzer import AnalysisResult, ConceptEvidence, Correctness, ResponseType
from adaptive_tutor.learner.models import LearnerState, MisconceptionRecord
from adaptive_tutor.pedagogy.actions import PedagogicalAction as A
from adaptive_tutor.pedagogy.policy import PedagogicalPolicy, PolicyContext

PREREQS = {"multiplication_division": ["inverse_operations", "equality_preservation"], "inverse_operations": ["integer_arithmetic"],
           "transformation_order": ["variable_isolation"], "addition_subtraction": ["inverse_operations", "equality_preservation"]}


def incorrect(misc="partial_division", concepts=("multiplication_division",)):
    return AnalysisResult(response_type=ResponseType.MATHEMATICAL_STEP, correctness=Correctness.INCORRECT, is_correct=False,
                          confidence=0.9, detected_concepts=list(concepts), misconceptions=[misc] if misc else [],
                          reasoning="", evidence=[ConceptEvidence(concept_id=c, correct=False) for c in concepts])


def ctx(analysis, mastery, **kw):
    learner = LearnerState(student_id="s", mastery=mastery)
    for mid, n in kw.pop("misc_hist", {}).items():
        learner.misconceptions[mid] = MisconceptionRecord(misconception_id=mid, occurrences=n)
    return PolicyContext(analysis=analysis, learner=learner, exercise_concepts=["multiplication_division"], prerequisites=PREREQS,
                         misconception_severity={"partial_division": "high"},
                         misconception_targets={"partial_division": ["multiplication_division"]}, **kw)


def test_mastery_thresholds():
    p = PedagogicalPolicy()
    base = {"inverse_operations": 0.5, "equality_preservation": 0.5}
    assert p.decide(ctx(incorrect(), {**base, "multiplication_division": 0.45})).action == A.GUIDED_HINT
    assert p.decide(ctx(incorrect(), {**base, "multiplication_division": 0.7})).action == A.SOCRATIC_QUESTION
    assert p.decide(ctx(incorrect(), {**base, "multiplication_division": 0.9})).action == A.KNOWLEDGE_CHECK


def test_low_mastery_with_weak_prerequisite_reviews_prerequisite():
    d = PedagogicalPolicy().decide(ctx(incorrect(), {"multiplication_division": 0.1, "inverse_operations": 0.1, "equality_preservation": 0.6}))
    assert d.action == A.PREREQUISITE_REVIEW and d.target_concept == "inverse_operations"


def test_low_mastery_without_weak_prerequisite_gives_hint():
    d = PedagogicalPolicy().decide(ctx(incorrect(), {"multiplication_division": 0.1, "inverse_operations": 0.6, "equality_preservation": 0.6}))
    assert d.action == A.GUIDED_HINT and d.support_level == "high"


def test_repeated_misconception_and_errors():
    p = PedagogicalPolicy()
    m = {"multiplication_division": 0.5, "inverse_operations": 0.5, "equality_preservation": 0.5}
    assert p.decide(ctx(incorrect(), m, misc_hist={"partial_division": 2})).action == A.ERROR_EXPLANATION
    assert p.decide(ctx(incorrect(), m, consecutive_errors=2)).action == A.WORKED_EXAMPLE


def help_req(kind="hint"):
    return AnalysisResult(response_type=ResponseType.HELP_REQUEST, correctness=Correctness.HELP_SEEKING, confidence=0.85,
                          detected_concepts=["multiplication_division"], reasoning="", help_request_type=kind)


def test_help_requests():
    p = PedagogicalPolicy()
    m = {"multiplication_division": 0.5, "inverse_operations": 0.5, "equality_preservation": 0.5}
    assert p.decide(ctx(help_req(), m)).action == A.GUIDED_HINT
    assert p.decide(ctx(help_req("example"), m)).action == A.WORKED_EXAMPLE
    assert p.decide(ctx(help_req("explanation"), m)).action == A.DIRECT_EXPLANATION
    assert p.decide(ctx(help_req(), m, help_requests_in_row=2)).action == A.WORKED_EXAMPLE


def test_anti_repetition_escalates():
    m = {"multiplication_division": 0.5, "inverse_operations": 0.5, "equality_preservation": 0.5}
    d = PedagogicalPolicy().decide(ctx(help_req(), m, recent_actions=["GUIDED_HINT", "GUIDED_HINT"]))
    assert d.action == A.WORKED_EXAMPLE and "anti-repetition" in " ".join(d.rule_trace)


def test_correct_and_ambiguous():
    p = PedagogicalPolicy()
    ok = AnalysisResult(response_type=ResponseType.FINAL_ANSWER, correctness=Correctness.CORRECT, is_correct=True, confidence=0.95,
                        detected_concepts=["multiplication_division"], reasoning="", is_final=True)
    d = p.decide(ctx(ok, {"multiplication_division": 0.5}))
    assert d.action == A.POSITIVE_FEEDBACK and d.reveal_answer_allowed
    amb = AnalysisResult(response_type=ResponseType.AMBIGUOUS, correctness=Correctness.AMBIGUOUS, confidence=0.5, reasoning="")
    assert p.decide(ctx(amb, {})).action == A.CLARIFICATION_REQUEST


def test_every_decision_has_reason_target_and_support():
    d = PedagogicalPolicy().decide(ctx(incorrect(), {"multiplication_division": 0.45}))
    assert d.reason and d.target_concept == "multiplication_division" and d.support_level in ("low", "medium", "high")
    assert d.target_misconception == "partial_division" and d.rule_trace
