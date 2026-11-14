from adaptive_tutor.evaluation.metrics import simulate_knowledge_tracking
from adaptive_tutor.evaluation.runner import ExperimentConfig, ExperimentRunner


def test_complete_session_solves_exercise(agent):
    agent.create_student("s1", mastery={"inverse_operations": 0.25})
    turns = ["I should divide by 3 first.", "3x = 15", "x = 5"]
    results = [agent.process_interaction("s1", "task_08", m) for m in turns]
    assert [r["decision"]["action"] for r in results] == ["GUIDED_HINT", "POSITIVE_FEEDBACK", "POSITIVE_FEEDBACK"]
    assert results[0]["tutor_message"] == "You will divide by 3 later. First, what operation would remove +5 from both sides?"
    assert results[-1]["session"]["status"] == "solved"
    assert len(agent.get_conversation("s1", "task_08")) == 3
    st = agent.learners.get_state("s1")
    assert st.interaction_count == 3 and st.assessment_count == 3


def test_state_updates_only_on_assessment_events(agent):
    agent.create_student("s")
    before = agent.learners.get_state("s").mastery
    for m in ["help", "banana", "why?", "x^2 = 4"]:
        r = agent.process_interaction("s", "task_08", m)
        assert not r["assessment_applied"]
    assert agent.learners.get_state("s").mastery == before
    r = agent.process_interaction("s", "task_08", "x + 5 = 20/3")
    assert r["assessment_applied"] and agent.learners.get_state("s").mastery != before


def test_duplicate_interaction_id_is_idempotent(agent):
    agent.create_student("s")
    r1 = agent.process_interaction("s", "task_08", "3x = 15", interaction_id="abc")
    st1 = agent.learners.get_state("s")
    r2 = agent.process_interaction("s", "task_08", "3x = 15", interaction_id="abc")
    st2 = agent.learners.get_state("s")
    assert r2["duplicate"] and r1["tutor_message"] == r2["tutor_message"]
    assert st1.mastery == st2.mastery and st1.interaction_count == st2.interaction_count


def test_worked_example_uses_analog_and_hides_answer(agent):
    agent.create_student("s")
    r = agent.process_interaction("s", "task_08", "show me an example")
    assert r["decision"]["action"] == "WORKED_EXAMPLE"
    assert "2x + 3 = 11" in r["tutor_message"] and "x = 5" not in r["tutor_message"]


def test_bracket_session(agent):
    agent.create_student("s")
    r = agent.process_interaction("s", "task_12", "4x + 2 = 20")
    assert r["analysis"]["misconceptions"] == ["distribution_error"]
    for m in ["4x + 8 = 20", "4x = 12", "x = 3"]:
        r = agent.process_interaction("s", "task_12", m)
        assert r["analysis"]["correctness"] == "correct"
    assert r["session"]["status"] == "solved"


def test_experiment_pipeline_with_mock(tmp_path):
    cfg = ExperimentConfig(split="dev", systems=["A", "B", "C"], provider="mock", model="mock-1")
    out = ExperimentRunner(cfg, results_dir=tmp_path).run()
    for f in ["config.json", "raw_outputs.jsonl", "metrics.json", "summary.csv", "report.md", "comparison.html"]:
        assert (out / f).exists()
    import json

    meta = json.loads((out / "config.json").read_text())
    assert meta["is_mock"] and "NOT evidence" in meta["disclaimer"]
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["C"]["reliability"]["application_failure_rate"] == 0
    assert metrics["C"]["knowledge_tracking"]["idempotency_rate"] == 1.0


def test_knowledge_tracking_simulation_bounds():
    res = simulate_knowledge_tracking(n_students=30, n_opportunities=10, seed=1)
    assert res["estimates_within_bounds"]
    assert set(res["mae_vs_true_state"]) == {"bkt", "rule_based"}
