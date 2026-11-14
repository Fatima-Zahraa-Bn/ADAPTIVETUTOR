import pytest

from adaptive_tutor.learner.bkt import BKTTracker
from adaptive_tutor.learner.models import MisconceptionStatus
from adaptive_tutor.learner.repository import LearnerRepository, StudentNotFoundError
from adaptive_tutor.learner.rule_based import RuleBasedParams, RuleBasedTracker
from adaptive_tutor.storage.database import Database

CONCEPTS = ["inverse_operations", "equality_preservation", "variable_isolation", "transformation_order"]
MISC = {"incorrect_operation_order": ["transformation_order", "inverse_operations"]}


def repo(tracker=None, tmp=None):
    db = Database(tmp or ":memory:")
    return LearnerRepository(db, tracker or BKTTracker(), CONCEPTS, MISC)


def test_create_and_retrieve_with_synthetic_profile():
    r = repo()
    s = r.create_student("student_001", "A", {"inverse_operations": 0.35}, source="synthetic_assumption")
    assert s.mastery["inverse_operations"] == 0.35
    assert s.mastery["transformation_order"] == 0.25  # tracker prior
    assert s.initialization == "synthetic_assumption"
    assert r.get_state("student_001").mastery == s.mastery
    with pytest.raises(ValueError):
        r.create_student("student_001")


def test_invalid_initial_mastery_rejected():
    with pytest.raises(ValueError):
        repo().create_student("x", initial_mastery={"inverse_operations": 1.5})


def test_unknown_student():
    with pytest.raises(StudentNotFoundError):
        repo().get_state("nobody")


def test_rule_based_increment_decrement_and_clamp():
    t = RuleBasedTracker(RuleBasedParams(increment=0.1, decrement=0.15))
    assert t.update("c", 0.5, True) == pytest.approx(0.6)
    assert t.update("c", 0.5, False) == pytest.approx(0.35)
    assert t.update("c", 0.95, True) == 1.0
    assert t.update("c", 0.1, False) == 0.0


def test_assessment_updates_and_history():
    r = repo(RuleBasedTracker())
    r.create_student("s", initial_mastery={"inverse_operations": 0.5})
    state, applied = r.apply_assessment("e1", "s", "task_08", "i1", [("inverse_operations", True)], [], True)
    assert applied and state.mastery["inverse_operations"] == pytest.approx(0.6)
    hist = [h for h in r.get_mastery_history("s") if h["concept_id"] == "inverse_operations"]
    assert [round(h["mastery"], 2) for h in hist] == [0.5, 0.6]
    assert len(r.get_assessment_events("s")) == 1


def test_idempotent_event_processing():
    r = repo()
    r.create_student("s")
    s1, a1 = r.apply_assessment("same", "s", "t", "i", [("inverse_operations", False)], [], False)
    s2, a2 = r.apply_assessment("same", "s", "t", "i", [("inverse_operations", False)], [], False)
    assert a1 and not a2
    assert s1.mastery == s2.mastery and s2.assessment_count == 1


def test_misconception_lifecycle_requires_multiple_correct():
    r = repo()
    r.create_student("s")
    r.apply_assessment("e0", "s", "t", None, [("transformation_order", False)], ["incorrect_operation_order"], False)
    rec = r.get_state("s").misconceptions["incorrect_operation_order"]
    assert rec.status == MisconceptionStatus.ACTIVE and rec.occurrences == 1
    r.apply_assessment("e1", "s", "t", None, [("transformation_order", True)], [], True)
    assert r.get_state("s").misconceptions["incorrect_operation_order"].status == MisconceptionStatus.ACTIVE  # one is not enough
    r.apply_assessment("e2", "s", "t", None, [("transformation_order", True)], [], True)
    assert r.get_state("s").misconceptions["incorrect_operation_order"].status == MisconceptionStatus.POSSIBLY_RESOLVED
    for i in range(3, 5):
        r.apply_assessment(f"e{i}", "s", "t", None, [("transformation_order", True)], [], True)
    assert r.get_state("s").misconceptions["incorrect_operation_order"].status == MisconceptionStatus.RESOLVED
    r.apply_assessment("e9", "s", "t", None, [("transformation_order", False)], ["incorrect_operation_order"], False)
    rec = r.get_state("s").misconceptions["incorrect_operation_order"]
    assert rec.status == MisconceptionStatus.ACTIVE and rec.occurrences == 2


def test_persistence_across_connections(tmp_path):
    path = tmp_path / "db.sqlite"
    r = repo(tmp=path)
    r.create_student("s")
    r.apply_assessment("e", "s", "t", None, [("inverse_operations", True)], [], True)
    r.db.close()
    r2 = repo(tmp=path)
    assert r2.get_state("s").assessment_count == 1


def test_reset_and_diagnostic_initialisation():
    r = repo()
    st = r.initialize_from_diagnostic("d", [("inverse_operations", True), ("inverse_operations", True)])
    assert st.initialization == "diagnostic" and st.mastery["inverse_operations"] > 0.4
    reset = r.reset_student("d")
    assert reset.assessment_count == 0 and r.get_assessment_events("d") == []


def test_bounds_after_many_updates():
    r = repo()
    r.create_student("s")
    for i in range(50):
        st, _ = r.apply_assessment(f"e{i}", "s", "t", None, [("inverse_operations", i % 3 == 0)], [], None)
        assert all(0.0 <= v <= 1.0 for v in st.mastery.values())
