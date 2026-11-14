"""Persistence and update logic for the dynamic learner model."""

from __future__ import annotations

import json
import logging
from typing import Iterable

from adaptive_tutor.learner.models import (
    KnowledgeTracker,
    LearnerState,
    MisconceptionRecord,
    MisconceptionResolutionRule,
    MisconceptionStatus,
    support_level_for,
    utcnow,
)
from adaptive_tutor.storage.database import Database

logger = logging.getLogger(__name__)


class StudentNotFoundError(KeyError):
    pass


class LearnerRepository:
    def __init__(
        self,
        db: Database,
        tracker: KnowledgeTracker,
        concept_ids: Iterable[str],
        misconception_concepts: dict[str, list[str]],
        resolution_rule: MisconceptionResolutionRule | None = None,
    ) -> None:
        self.db = db
        self.tracker = tracker
        self.concept_ids = list(concept_ids)
        self.misconception_concepts = misconception_concepts
        self.rule = resolution_rule or MisconceptionResolutionRule()

    # ------------------------------------------------------------ creation
    def student_exists(self, student_id: str) -> bool:
        return self.db.query_one("SELECT 1 FROM students WHERE student_id = ?", (student_id,)) is not None

    def create_student(
        self,
        student_id: str,
        display_name: str | None = None,
        initial_mastery: dict[str, float] | None = None,
        source: str = "default_prior",
        misconceptions: list[str] | None = None,
    ) -> LearnerState:
        """Create a student. ``initial_mastery`` values are clearly labelled by
        ``source`` (synthetic_assumption | diagnostic | default_prior)."""
        if self.student_exists(student_id):
            raise ValueError(f"student {student_id} already exists")
        mastery = {c: self.tracker.initial(c) for c in self.concept_ids}
        for c, v in (initial_mastery or {}).items():
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"mastery for {c} must be in [0, 1]")
            mastery[c] = float(v)
        state = LearnerState(student_id=student_id, mastery=mastery, tracker=self.tracker.name,  # type: ignore[arg-type]
                             initialization=source)  # type: ignore[arg-type]
        for mid in misconceptions or []:
            state.misconceptions[mid] = MisconceptionRecord(misconception_id=mid, occurrences=1, last_detected_at=utcnow())
        state.support_level = support_level_for(min(mastery.values()) if mastery else 0.5)
        with self.db.transaction() as conn:
            conn.execute("INSERT INTO students VALUES (?, ?, ?, ?)", (student_id, display_name or student_id, source, utcnow()))
        self.save_state(state, event_id="init")
        return state

    def initialize_from_diagnostic(self, student_id: str, responses: list[tuple[str, bool]],
                                   display_name: str | None = None) -> LearnerState:
        """Diagnostic initialisation: start from the tracker prior and replay
        diagnostic item outcomes (concept, correct) as assessment evidence."""
        state = self.create_student(student_id, display_name, source="diagnostic")
        for i, (concept, correct) in enumerate(responses):
            self.apply_assessment(f"diag:{student_id}:{i}", student_id, "diagnostic", None,
                                  evidence=[(concept, correct)], misconceptions=[], is_correct=correct)
        return self.get_state(student_id) if responses else state

    # ----------------------------------------------------------- retrieval
    def get_state(self, student_id: str) -> LearnerState:
        row = self.db.query_one("SELECT state_json FROM learner_states WHERE student_id = ?", (student_id,))
        if row is None:
            raise StudentNotFoundError(student_id)
        return LearnerState.model_validate_json(row["state_json"])

    def list_students(self) -> list[dict]:
        return [dict(r) for r in self.db.query("SELECT * FROM students ORDER BY created_at, student_id")]

    def save_state(self, state: LearnerState, event_id: str | None = None) -> None:
        state.updated_at = utcnow()
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT INTO learner_states VALUES (?, ?, ?, ?) ON CONFLICT(student_id) DO UPDATE SET "
                "tracker=excluded.tracker, state_json=excluded.state_json, updated_at=excluded.updated_at",
                (state.student_id, state.tracker, state.model_dump_json(), state.updated_at),
            )
            if event_id == "init":  # record the starting point of every concept
                for c, v in state.mastery.items():
                    conn.execute("INSERT INTO mastery_history (student_id, concept_id, mastery, event_id, tracker, created_at) VALUES (?,?,?,?,?,?)",
                                 (state.student_id, c, v, event_id, state.tracker, state.updated_at))
            for mid, rec in state.misconceptions.items():
                conn.execute(
                    "INSERT INTO misconceptions VALUES (?,?,?,?,?,?) ON CONFLICT(student_id, misconception_id) DO UPDATE SET "
                    "occurrences=excluded.occurrences, status=excluded.status, consecutive_correct=excluded.consecutive_correct, "
                    "last_detected_at=excluded.last_detected_at",
                    (state.student_id, mid, rec.occurrences, rec.status.value, rec.consecutive_correct, rec.last_detected_at),
                )

    def record_interaction(self, student_id: str) -> LearnerState:
        state = self.get_state(student_id)
        state.interaction_count += 1
        self.save_state(state)
        return state

    # -------------------------------------------------------------- updates
    def event_processed(self, event_id: str) -> bool:
        return self.db.query_one("SELECT 1 FROM assessment_events WHERE event_id = ?", (event_id,)) is not None

    def apply_assessment(
        self,
        event_id: str,
        student_id: str,
        exercise_id: str,
        interaction_id: str | None,
        evidence: list[tuple[str, bool]],
        misconceptions: list[str],
        is_correct: bool | None,
        consecutive_errors: int = 0,
    ) -> tuple[LearnerState, bool]:
        """Apply one assessment event. Idempotent: returns (state, False) if the
        event id was already processed."""
        if self.event_processed(event_id):
            logger.info("assessment_event_duplicate", extra={"event_id": event_id})
            return self.get_state(student_id), False
        state = self.get_state(student_id)
        changed: dict[str, float] = {}
        for concept, correct in evidence:
            prior = state.mastery.get(concept, self.tracker.initial(concept))
            new = self.tracker.update(concept, prior, correct)
            if not 0.0 <= new <= 1.0:  # pragma: no cover - defensive
                raise ValueError("tracker produced out-of-bounds mastery")
            state.mastery[concept] = new
            changed[concept] = new
        self._update_misconceptions(state, evidence, misconceptions)
        state.assessment_count += 1
        focus = [state.mastery[c] for c, _ in evidence] or list(state.mastery.values())
        state.support_level = support_level_for(min(focus), consecutive_errors)
        now = utcnow()
        state.updated_at = now
        with self.db.transaction() as conn:
            conn.execute("INSERT INTO assessment_events VALUES (?,?,?,?,?,?,?,?)",
                         (event_id, student_id, exercise_id, interaction_id, json.dumps(evidence),
                          json.dumps(misconceptions), None if is_correct is None else int(is_correct), now))
            for c, v in changed.items():
                conn.execute("INSERT INTO mastery_history (student_id, concept_id, mastery, event_id, tracker, created_at) VALUES (?,?,?,?,?,?)",
                             (student_id, c, v, event_id, state.tracker, now))
        self.save_state(state)
        return state, True

    def _update_misconceptions(self, state: LearnerState, evidence: list[tuple[str, bool]], detected: list[str]) -> None:
        now = utcnow()
        for mid in detected:
            rec = state.misconceptions.get(mid) or MisconceptionRecord(misconception_id=mid)
            rec.occurrences += 1
            rec.last_detected_at = now
            rec.last_detected_interaction = state.interaction_count
            rec.status = MisconceptionStatus.ACTIVE
            rec.consecutive_correct = 0
            state.misconceptions[mid] = rec
        for mid, rec in state.misconceptions.items():
            if mid in detected:
                continue
            related = set(self.misconception_concepts.get(mid, []))
            obs = [ok for c, ok in evidence if c in related]
            if not obs:
                continue
            if all(obs):
                rec.consecutive_correct += 1
            else:
                rec.consecutive_correct = 0
            if rec.consecutive_correct >= self.rule.resolved_after:
                rec.status = MisconceptionStatus.RESOLVED
            elif rec.consecutive_correct >= self.rule.possibly_resolved_after:
                rec.status = MisconceptionStatus.POSSIBLY_RESOLVED

    # --------------------------------------------------------------- history
    def get_mastery_history(self, student_id: str) -> list[dict]:
        return [dict(r) for r in self.db.query(
            "SELECT concept_id, mastery, event_id, tracker, created_at, id FROM mastery_history WHERE student_id = ? ORDER BY id", (student_id,))]

    def get_assessment_events(self, student_id: str) -> list[dict]:
        return [dict(r) for r in self.db.query(
            "SELECT * FROM assessment_events WHERE student_id = ? ORDER BY created_at, rowid", (student_id,))]

    def reset_student(self, student_id: str) -> LearnerState:
        """Delete all progress and recreate the student with its original source label."""
        row = self.db.query_one("SELECT display_name, profile_source FROM students WHERE student_id = ?", (student_id,))
        if row is None:
            raise StudentNotFoundError(student_id)
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
        return self.create_student(student_id, row["display_name"], source="default_prior")
