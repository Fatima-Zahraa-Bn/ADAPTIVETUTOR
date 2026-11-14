"""SQLite schema. Event and interaction ids are primary keys, which makes event
processing idempotent: re-submitting the same id never updates state twice."""

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS students (
    student_id      TEXT PRIMARY KEY,
    display_name    TEXT NOT NULL,
    profile_source  TEXT NOT NULL,          -- synthetic_assumption | diagnostic | default_prior
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS learner_states (
    student_id  TEXT PRIMARY KEY REFERENCES students(student_id) ON DELETE CASCADE,
    tracker     TEXT NOT NULL,
    state_json  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS interactions (
    interaction_id   TEXT PRIMARY KEY,
    student_id       TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
    exercise_id      TEXT NOT NULL,
    student_message  TEXT NOT NULL,
    analysis_json    TEXT NOT NULL,
    action           TEXT NOT NULL,
    decision_json    TEXT NOT NULL,
    tutor_message    TEXT NOT NULL,
    generation_source TEXT NOT NULL,        -- llm | fallback
    result_json      TEXT NOT NULL,
    created_at       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_interactions_student ON interactions(student_id, exercise_id, created_at);

CREATE TABLE IF NOT EXISTS mastery_history (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id  TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
    concept_id  TEXT NOT NULL,
    mastery     REAL NOT NULL CHECK (mastery >= 0.0 AND mastery <= 1.0),
    event_id    TEXT,
    tracker     TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mastery_student ON mastery_history(student_id, concept_id, id);

CREATE TABLE IF NOT EXISTS misconceptions (
    student_id          TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
    misconception_id    TEXT NOT NULL,
    occurrences         INTEGER NOT NULL,
    status              TEXT NOT NULL CHECK (status IN ('active','possibly_resolved','resolved')),
    consecutive_correct INTEGER NOT NULL,
    last_detected_at    TEXT,
    PRIMARY KEY (student_id, misconception_id)
);

CREATE TABLE IF NOT EXISTS assessment_events (
    event_id        TEXT PRIMARY KEY,
    student_id      TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
    exercise_id     TEXT NOT NULL,
    interaction_id  TEXT,
    evidence_json   TEXT NOT NULL,
    misconceptions_json TEXT NOT NULL,
    is_correct      INTEGER,
    created_at      TEXT NOT NULL
);

-- Extension (not in the minimal table list): per-exercise tutoring session state
CREATE TABLE IF NOT EXISTS tutoring_sessions (
    student_id        TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
    exercise_id       TEXT NOT NULL,
    current_equation  TEXT NOT NULL,
    status            TEXT NOT NULL CHECK (status IN ('in_progress','solved')),
    recent_actions_json TEXT NOT NULL,
    consecutive_errors INTEGER NOT NULL,
    help_requests     INTEGER NOT NULL,
    turn_count        INTEGER NOT NULL,
    updated_at        TEXT NOT NULL,
    PRIMARY KEY (student_id, exercise_id)
);
"""
