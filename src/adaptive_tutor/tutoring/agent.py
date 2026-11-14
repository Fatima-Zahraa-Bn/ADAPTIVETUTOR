"""The coupled tutoring agent (System C): the complete tutoring pipeline.

receive message -> retrieve exercise, learner state and praxeological subgraph
-> analyse + verify (deterministic) -> update knowledge only for valid
assessment events (idempotent by interaction id) -> choose pedagogical action
-> build constrained prompt -> generate + validate (fallback on failure)
-> persist interaction and state.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

from adaptive_tutor.analysis.math_verifier import canonical_path, describe_term, format_number, next_steps, parse_equation
from adaptive_tutor.analysis.response_analyzer import Correctness, ResponseAnalyzer
from adaptive_tutor.domain.graph import PraxeologicalGraph
from adaptive_tutor.domain.models import NodeType
from adaptive_tutor.learner.bkt import BKTTracker
from adaptive_tutor.learner.models import KnowledgeTracker, LearnerState, utcnow
from adaptive_tutor.learner.repository import LearnerRepository
from adaptive_tutor.learner.rule_based import RuleBasedTracker
from adaptive_tutor.llm.generator import MINI_EXAMPLES, TutorGenerator
from adaptive_tutor.llm.prompts import AnalogExample, GenerationContext, NextStepInfo, load_prompt
from adaptive_tutor.llm.provider import LLMProvider, MockProvider, create_provider
from adaptive_tutor.pedagogy.actions import PedagogicalAction
from adaptive_tutor.pedagogy.policy import PedagogicalPolicy, PolicyContext
from adaptive_tutor.storage.database import Database
from adaptive_tutor.tutoring.session import SessionState, SessionStore
from config.settings import DOMAIN_DIR, Settings, get_settings

logger = logging.getLogger(__name__)

UNDO_PHRASES = {
    "subtract": "remove {term} from both sides",
    "add": "remove {term} from both sides",
    "divide": "undo the multiplication by {operand}",
    "multiply": "undo the division by {operand}",
    "negate": "turn -x into x",
    "distribute": "remove the brackets",
    "divide_factor": "remove the factor in front of the brackets",
    "combine": "combine the like terms",
    "collect": "bring all the x-terms to one side",
}


def make_tracker(name: str) -> KnowledgeTracker:
    return BKTTracker() if name == "bkt" else RuleBasedTracker()


class TutorAgent:
    def __init__(self, graph: PraxeologicalGraph, db: Database, tracker: KnowledgeTracker,
                 provider: LLMProvider | None, policy: PedagogicalPolicy | None = None,
                 use_llm_for_analysis: bool = False, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.graph = graph
        self.db = db
        concepts = [n.id for n in graph.nodes_of_type(NodeType.CONCEPT)]
        self.learners = LearnerRepository(db, tracker, concepts, graph.misconception_concepts())
        self.sessions = SessionStore(db)
        self.analyzer = ResponseAnalyzer(graph.technique_concepts(), graph.misconception_concepts(),
                                         llm=provider if use_llm_for_analysis else None,
                                         analyzer_prompt=load_prompt("analyzer"))
        self.policy = policy or PedagogicalPolicy()
        llm = self.settings.llm
        self.generator = TutorGenerator(provider, temperature=llm.temperature, seed=llm.seed, max_tokens=llm.max_tokens)
        self.provider = provider

    @classmethod
    def create(cls, settings: Settings | None = None, db_path: str | Path | None = None,
               provider: LLMProvider | None = None, tracker: str | None = None,
               domain_dir: Path | None = None) -> "TutorAgent":
        settings = settings or get_settings()
        graph = PraxeologicalGraph.from_directory(domain_dir or DOMAIN_DIR)
        db = Database(db_path if db_path is not None else settings.database_path)
        if provider is None:
            llm = settings.llm
            provider = create_provider(llm.provider, llm.model, llm.base_url, llm.timeout_seconds)
        return cls(graph, db, make_tracker(tracker or settings.knowledge_tracker), provider, settings=settings,
                   use_llm_for_analysis=not isinstance(provider, MockProvider))

    # ----------------------------------------------------------- students
    def create_student(self, student_id: str, display_name: str | None = None,
                       mastery: dict[str, float] | None = None, misconceptions: list[str] | None = None,
                       source: str = "synthetic_assumption") -> LearnerState:
        return self.learners.create_student(student_id, display_name, mastery, source=source if mastery else "default_prior",
                                            misconceptions=misconceptions)

    def reset_exercise(self, student_id: str, exercise_id: str) -> SessionState:
        return self.sessions.reset(student_id, exercise_id, self.graph.get_task(exercise_id).equation)

    # ------------------------------------------------------- domain helpers
    def _next_step_info(self, equation: str) -> NextStepInfo | None:
        eq = parse_equation(equation)
        steps = next_steps(eq)
        if not steps:
            return None
        s = steps[0]
        o = eq.oriented()
        const = [t for t in o.lhs_terms if not t.var]
        term = describe_term(const[0]) if const and s.operation in ("subtract", "add") else None
        operand = format_number(abs(s.operand)) if s.operand is not None else ""
        if s.operation == "collect" and s.operand is not None:
            operand = format_number(abs(s.operand)) + "x"
        tech = self.graph.node(s.technique_id)
        justs = self.graph.get_technique_justification(s.technique_id)
        return NextStepInfo(
            description=s.description, operation=s.operation,
            undo_phrase=UNDO_PHRASES[s.operation].format(term=term or "", operand=operand),
            term_display=term, technique_name=tech.name,
            justification=justs[0].metadata.get("statement") if justs else None,
        )

    def _analog(self, task_id: str) -> AnalogExample | None:
        task = self.graph.get_task(task_id)
        candidates = [t for t in self.graph.tasks.values()
                      if t.family == task.family and t.id != task.id and t.solution != task.solution]
        analog = sorted(candidates, key=lambda t: (abs(t.difficulty - task.difficulty), t.id))[0] if candidates \
            else self.graph.find_analogous_task(task_id)
        if analog is None:
            return None
        path = canonical_path(parse_equation(analog.equation))
        return AnalogExample(task_id=analog.id, equation=analog.equation, steps=[p.result.text for p in path],
                             step_descriptions=[p.description for p in path], solution=analog.solution)

    # ------------------------------------------------------------- pipeline
    def process_interaction(self, student_id: str, exercise_id: str, student_message: str,
                            interaction_id: str | None = None) -> dict[str, Any]:
        if interaction_id is not None:
            row = self.db.query_one("SELECT result_json FROM interactions WHERE interaction_id = ?", (interaction_id,))
            if row is not None:
                result = json.loads(row["result_json"])
                result["duplicate"] = True
                return result
        interaction_id = interaction_id or str(uuid.uuid4())
        timings: dict[str, float] = {}
        t0 = time.perf_counter()

        # 1. retrieval -----------------------------------------------------
        t = time.perf_counter()
        task = self.graph.get_task(exercise_id)
        subgraph = self.graph.get_subgraph(exercise_id)
        session = self.sessions.get_or_create(student_id, exercise_id, task.equation)
        learner = self.learners.get_state(student_id)
        timings["retrieval_s"] = time.perf_counter() - t

        # 2. analysis + deterministic verification --------------------------
        t = time.perf_counter()
        analysis = self.analyzer.analyze(session.current_equation, student_message, task.equation)
        timings["verification_s"] = time.perf_counter() - t

        # 3. learner model update (only valid assessment events) ------------
        t = time.perf_counter()
        errors_before = session.consecutive_errors
        help_before = session.help_requests
        learner = self.learners.record_interaction(student_id)
        assessment_applied = False
        if analysis.is_assessment_event:
            if analysis.correctness == Correctness.INCORRECT:
                session.consecutive_errors += 1
            elif analysis.correctness == Correctness.CORRECT:
                session.consecutive_errors = 0
            learner, assessment_applied = self.learners.apply_assessment(
                f"{interaction_id}:assessment", student_id, exercise_id, interaction_id,
                evidence=[(e.concept_id, e.correct) for e in analysis.evidence],
                misconceptions=analysis.misconceptions, is_correct=analysis.is_correct,
                consecutive_errors=session.consecutive_errors,
            )
        session.help_requests = session.help_requests + 1 if analysis.correctness == Correctness.HELP_SEEKING else 0
        if analysis.resulting_equation and analysis.is_correct:
            session.current_equation = analysis.resulting_equation
            if analysis.is_final:
                session.status = "solved"
        timings["learner_update_s"] = time.perf_counter() - t

        # 4. pedagogical policy ---------------------------------------------
        t = time.perf_counter()
        concepts = self.graph.get_required_concepts(exercise_id)
        all_concepts = set(concepts) | set(analysis.detected_concepts)
        for mid in analysis.misconceptions:
            all_concepts |= set(self.graph.misconception_concepts().get(mid, []))
        ctx = PolicyContext(
            analysis=analysis, learner=learner, exercise_concepts=concepts,
            prerequisites={c: self.graph.get_prerequisites(c) for c in all_concepts if self.graph.has_node(c)},
            misconception_severity={m.id: m.severity for m in self.graph.misconceptions.values()},
            misconception_targets=self.graph.misconception_concepts(),
            recent_actions=session.recent_actions, consecutive_errors=errors_before, help_requests_in_row=help_before,
        )
        decision = self.policy.decide(ctx)
        timings["policy_s"] = time.perf_counter() - t

        # 5. constrained generation + validation ----------------------------
        t = time.perf_counter()
        target = decision.target_concept
        target_node = self.graph.node(target) if target and self.graph.has_node(target) else None
        remediation = self.graph.get_recommended_remediation(decision.target_misconception) if decision.target_misconception else None
        mini = MINI_EXAMPLES.get(target or "") if decision.action == PedagogicalAction.PREREQUISITE_REVIEW else None
        gen_ctx = GenerationContext(
            exercise_id=exercise_id, original_equation=task.equation, current_equation=session.current_equation,
            student_message=student_message, analysis=analysis, decision=decision,
            learner_summary=learner.summary(concepts), subgraph_text=subgraph.to_prompt_context(),
            target_concept_name=target_node.name if target_node else None,
            target_concept_description=target_node.description if target_node else None,
            remediation=remediation, next_step=self._next_step_info(session.current_equation),
            analog=self._analog(exercise_id) if decision.action == PedagogicalAction.WORKED_EXAMPLE else None,
            mini_example=mini[0] if mini else None, mini_example_equations=mini[1] if mini else [],
            solution_value=task.solution,
        )
        generation = self.generator.generate(gen_ctx)
        timings["generation_s"] = time.perf_counter() - t

        # 6. persistence ------------------------------------------------------
        session.recent_actions = (session.recent_actions + [decision.action.value])[-10:]
        session.turn_count += 1
        self.sessions.save(session)
        timings["total_s"] = time.perf_counter() - t0
        result: dict[str, Any] = {
            "interaction_id": interaction_id,
            "student_id": student_id,
            "exercise_id": exercise_id,
            "exercise": task.equation,
            "student_message": student_message,
            "analysis": analysis.model_dump(mode="json"),
            "decision": decision.model_dump(mode="json"),
            "tutor_message": generation.message,
            "generation": generation.model_dump(mode="json", exclude={"raw_text"}),
            "learner_state": learner.to_public_dict(),
            "assessment_applied": assessment_applied,
            "session": {"current_equation": session.current_equation, "status": session.status,
                        "consecutive_errors": session.consecutive_errors},
            "subgraph_node_ids": sorted(subgraph.node_ids()),
            "timings": timings,
            "duplicate": False,
            "created_at": utcnow(),
        }
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT INTO interactions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (interaction_id, student_id, exercise_id, student_message, json.dumps(result["analysis"]),
                 decision.action.value, json.dumps(result["decision"]), generation.message, generation.source,
                 json.dumps(result), result["created_at"]),
            )
        logger.info("interaction_processed", extra={"interaction_id": interaction_id, "action": decision.action.value,
                                                    "correctness": analysis.correctness.value, "source": generation.source})
        return result

    def get_conversation(self, student_id: str, exercise_id: str) -> list[dict[str, Any]]:
        rows = self.db.query("SELECT result_json FROM interactions WHERE student_id = ? AND exercise_id = ? ORDER BY created_at, rowid",
                             (student_id, exercise_id))
        return [json.loads(r["result_json"]) for r in rows]
