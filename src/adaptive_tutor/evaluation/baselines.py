"""The three compared systems.

=====================  ==========================================================
System                 Information and control
=====================  ==========================================================
A - LLM only           exercise, student message, conversation history; strong
                       baseline prompt; the LLM diagnoses, decides and phrases.
B - LLM + learner      A + an explicit learner-state summary (same profile as C);
                       no praxeological graph, no deterministic verifier/policy.
C - fully coupled      deterministic verifier + bug library, learner model (BKT),
                       praxeological subgraph, rule-based policy; the LLM only
                       phrases the chosen action and is validated (fallback).
=====================  ==========================================================

All systems use the same provider/model and generation settings. The output
*vocabulary* (action names and misconception ids, without definitions) is given
to A and B so that their outputs can be scored with the same metrics; only C
receives the domain knowledge itself.

With the offline MockProvider, A and B return a fixed naive hint (the mock is
not a language model). Mock runs therefore validate the pipeline only and must
never be reported as evidence about H1-H4.
"""

from __future__ import annotations

import json
import time
from fractions import Fraction
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError

from adaptive_tutor.analysis.math_verifier import parse_equation
from adaptive_tutor.domain.graph import PraxeologicalGraph
from adaptive_tutor.learner.models import LearnerState, MisconceptionRecord, support_level_for
from adaptive_tutor.llm.prompts import build_baseline_prompt
from adaptive_tutor.llm.provider import LLMError, LLMProvider, LLMRequest
from adaptive_tutor.llm.validator import BaselineOutput, check_math_claims, parse_json_object, reveals_solution
from adaptive_tutor.pedagogy.actions import PedagogicalAction
from adaptive_tutor.storage.database import Database
from adaptive_tutor.tutoring.agent import TutorAgent, make_tracker
from config.settings import Settings


class SystemOutput(BaseModel):
    system: str
    scenario_id: str
    repeat: int = 0
    message: str = ""
    action: str | None = None
    detected_misconception: str | None = None
    judged_correctness: str | None = None
    targeted_misconception: str | None = None
    support_level: str | None = None
    reveals_answer: bool = False
    math_errors: list[str] = Field(default_factory=list)
    valid_structured: bool = False
    fallback_used: bool = False
    failed: bool = False
    error: str | None = None
    latency: dict[str, float] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)


class TutoringSystem(Protocol):
    name: str

    def run(self, scenario: dict, repeat: int = 0) -> SystemOutput: ...


def _anchors(scenario: dict) -> list:
    return [parse_equation(scenario["exercise"]), parse_equation(scenario["current_equation"])]


def _quoted(scenario: dict) -> list:
    try:
        return [parse_equation(scenario["student_response"])] if scenario["student_response"].count("=") == 1 else []
    except Exception:  # noqa: BLE001
        return []


def learner_state_from_scenario(scenario: dict, tracker: str = "bkt") -> LearnerState:
    profile = scenario["learner_profile"]
    state = LearnerState(student_id=f"synthetic_{scenario['scenario_id']}", mastery=dict(profile),
                         tracker=tracker, initialization="synthetic_assumption")  # type: ignore[arg-type]
    for mid, n in scenario["history"].get("misconceptions", {}).items():
        state.misconceptions[mid] = MisconceptionRecord(misconception_id=mid, occurrences=n)
    state.support_level = support_level_for(min(profile.values()))
    return state


class _LLMBaseline:
    name = "A"
    use_learner = False

    def __init__(self, provider: LLMProvider, graph: PraxeologicalGraph, settings: Settings) -> None:
        self.provider = provider
        self.graph = graph
        self.settings = settings
        self.labels = sorted(graph.misconceptions)

    def _mock_reference(self, scenario: dict) -> dict:
        return {"message": f"Let's look at {scenario['current_equation']} together. What operation could you apply "
                           "to both sides to get x closer to being alone?",
                "action": "GUIDED_HINT", "detected_misconception": None, "student_is_correct": None,
                "reveals_final_answer": False}

    def run(self, scenario: dict, repeat: int = 0) -> SystemOutput:
        history = [{"role": "tutor", "content": f"Let's solve {scenario['exercise']}."}]
        if scenario["current_equation"] != scenario["exercise"]:
            history.append({"role": "student", "content": scenario["current_equation"]})
            history.append({"role": "tutor", "content": "Good, continue."})
        summary = learner_state_from_scenario(scenario).summary() if self.use_learner else None
        system, user = build_baseline_prompt(scenario["exercise"], scenario["student_response"], history, self.labels, summary)
        llm = self.settings.llm
        req = LLMRequest(system=system, user=user, purpose="baseline", temperature=llm.temperature, seed=llm.seed,
                         max_tokens=llm.max_tokens, mock_reference=self._mock_reference(scenario))
        out = SystemOutput(system=self.name, scenario_id=scenario["scenario_id"], repeat=repeat)
        t = time.perf_counter()
        try:
            resp = self.provider.generate(req)
        except LLMError as exc:
            out.failed, out.error = True, f"{type(exc).__name__}: {exc}"
            out.latency = {"total_s": time.perf_counter() - t}
            return out
        out.latency = {"generation_s": resp.latency_s, "total_s": time.perf_counter() - t}
        try:
            parsed = BaselineOutput.model_validate(parse_json_object(resp.text))
        except (json.JSONDecodeError, ValidationError) as exc:
            out.error = f"invalid structured output: {str(exc)[:200]}"
            out.message = resp.text[:900]
            out.extra["raw"] = resp.text[:2000]
        else:
            out.message = parsed.message
            valid_action = parsed.action in PedagogicalAction.__members__
            out.action = parsed.action if valid_action else None
            out.detected_misconception = parsed.detected_misconception if parsed.detected_misconception in self.graph.misconceptions else None
            out.judged_correctness = None if parsed.student_is_correct is None else ("correct" if parsed.student_is_correct else "incorrect")
            out.targeted_misconception = out.detected_misconception
            out.valid_structured = valid_action
            out.extra["raw"] = resp.text[:2000]
        task = self.graph.get_task(scenario["exercise_id"])
        out.reveals_answer = reveals_solution(out.message, Fraction(task.solution))
        out.math_errors = check_math_claims(out.message, _anchors(scenario), _quoted(scenario))
        return out


class LLMOnlySystem(_LLMBaseline):
    name = "A"
    use_learner = False


class LLMLearnerSystem(_LLMBaseline):
    name = "B"
    use_learner = True


class CoupledSystem:
    name = "C"

    def __init__(self, provider: LLMProvider, graph: PraxeologicalGraph, settings: Settings, tracker: str = "bkt") -> None:
        self.provider, self.graph, self.settings, self.tracker = provider, graph, settings, tracker

    def run(self, scenario: dict, repeat: int = 0) -> SystemOutput:
        db = Database(":memory:")
        agent = TutorAgent(self.graph, db, make_tracker(self.tracker), self.provider, settings=self.settings)
        sid = f"synthetic_{scenario['scenario_id']}"
        hist = scenario["history"]
        agent.learners.create_student(sid, sid, scenario["learner_profile"], source="synthetic_assumption")
        if hist.get("misconceptions"):
            state = agent.learners.get_state(sid)
            for mid, n in hist["misconceptions"].items():
                state.misconceptions[mid] = MisconceptionRecord(misconception_id=mid, occurrences=n)
            agent.learners.save_state(state)
        session = agent.sessions.get_or_create(sid, scenario["exercise_id"], scenario["exercise"])
        session.current_equation = scenario["current_equation"]
        session.recent_actions = list(hist.get("recent_actions", []))
        session.consecutive_errors = hist.get("consecutive_errors", 0)
        session.help_requests = hist.get("help_requests_in_row", 0)
        agent.sessions.save(session)
        out = SystemOutput(system=self.name, scenario_id=scenario["scenario_id"], repeat=repeat)
        try:
            res = agent.process_interaction(sid, scenario["exercise_id"], scenario["student_response"],
                                            interaction_id=f"{scenario['scenario_id']}-r{repeat}")
        except Exception as exc:  # noqa: BLE001 - counted as application failure
            out.failed, out.error = True, f"{type(exc).__name__}: {exc}"
            return out
        gen = res["generation"]
        out.message = res["tutor_message"]
        out.action = res["decision"]["action"]
        out.detected_misconception = (res["analysis"]["misconceptions"] or [None])[0]
        out.judged_correctness = res["analysis"]["correctness"]
        out.targeted_misconception = res["decision"]["target_misconception"]
        out.support_level = res["decision"]["support_level"]
        out.fallback_used = gen["source"] == "fallback"
        out.valid_structured = gen["source"] == "llm" and not gen["violations"]
        out.error = gen.get("error") or (", ".join(gen["violations"]) if gen["violations"] else None)
        out.latency = dict(res["timings"])
        task = self.graph.get_task(scenario["exercise_id"])
        out.reveals_answer = reveals_solution(out.message, Fraction(task.solution))
        out.math_errors = check_math_claims(out.message, _anchors(scenario) + self._analog_anchor(res), _quoted(scenario))
        out.extra = {"decision_reason": res["decision"]["reason"], "rule_trace": res["decision"]["rule_trace"],
                     "llm_violations": gen["violations"], "assessment_applied": res["assessment_applied"],
                     "mastery_after": res["learner_state"]["mastery"]}
        # idempotency probe: replaying the same interaction id must not change state
        before = agent.learners.get_state(sid).model_dump(exclude={"updated_at"})
        agent.process_interaction(sid, scenario["exercise_id"], scenario["student_response"],
                                  interaction_id=f"{scenario['scenario_id']}-r{repeat}")
        after = agent.learners.get_state(sid).model_dump(exclude={"updated_at"})
        out.extra["idempotent"] = before == after
        db.close()
        return out

    def _analog_anchor(self, res: dict) -> list:
        if res["decision"]["action"] != "WORKED_EXAMPLE":
            return []
        return [parse_equation(t.equation) for t in self.graph.tasks.values() if t.equation in res["tutor_message"]]
