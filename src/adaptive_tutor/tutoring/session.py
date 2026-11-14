"""Per (student, exercise) tutoring session state, persisted in SQLite."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field

from adaptive_tutor.learner.models import utcnow
from adaptive_tutor.storage.database import Database


class SessionState(BaseModel):
    student_id: str
    exercise_id: str
    current_equation: str
    status: Literal["in_progress", "solved"] = "in_progress"
    recent_actions: list[str] = Field(default_factory=list)
    consecutive_errors: int = 0
    help_requests: int = 0
    turn_count: int = 0


class SessionStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    def get(self, student_id: str, exercise_id: str) -> SessionState | None:
        row = self.db.query_one("SELECT * FROM tutoring_sessions WHERE student_id = ? AND exercise_id = ?", (student_id, exercise_id))
        if row is None:
            return None
        return SessionState(student_id=student_id, exercise_id=exercise_id, current_equation=row["current_equation"],
                            status=row["status"], recent_actions=json.loads(row["recent_actions_json"]),
                            consecutive_errors=row["consecutive_errors"], help_requests=row["help_requests"],
                            turn_count=row["turn_count"])

    def get_or_create(self, student_id: str, exercise_id: str, equation: str) -> SessionState:
        state = self.get(student_id, exercise_id)
        if state is None:
            state = SessionState(student_id=student_id, exercise_id=exercise_id, current_equation=equation)
            self.save(state)
        return state

    def save(self, s: SessionState) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT INTO tutoring_sessions VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(student_id, exercise_id) DO UPDATE SET "
                "current_equation=excluded.current_equation, status=excluded.status, recent_actions_json=excluded.recent_actions_json, "
                "consecutive_errors=excluded.consecutive_errors, help_requests=excluded.help_requests, turn_count=excluded.turn_count, "
                "updated_at=excluded.updated_at",
                (s.student_id, s.exercise_id, s.current_equation, s.status, json.dumps(s.recent_actions[-10:]),
                 s.consecutive_errors, s.help_requests, s.turn_count, utcnow()),
            )

    def reset(self, student_id: str, exercise_id: str, equation: str) -> SessionState:
        state = SessionState(student_id=student_id, exercise_id=exercise_id, current_equation=equation)
        self.save(state)
        return state
