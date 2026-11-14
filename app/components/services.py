"""Shared, cached resources for the Streamlit pages."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st  # noqa: E402

from adaptive_tutor.llm.provider import MockProvider  # noqa: E402
from adaptive_tutor.logging_utils import configure_logging  # noqa: E402
from adaptive_tutor.tutoring.agent import TutorAgent  # noqa: E402
from config.settings import PROFILES_PATH, get_settings  # noqa: E402


@st.cache_resource(show_spinner="Loading AdaptiveTutor...")
def get_agent() -> TutorAgent:
    settings = get_settings()
    configure_logging(settings.log_level)
    agent = TutorAgent.create(settings)
    _seed_profiles(agent)
    return agent


def provider_status(agent: TutorAgent) -> tuple[str, bool]:
    p = agent.provider
    if p is None:
        return "no LLM provider (deterministic templates)", False
    if isinstance(p, MockProvider):
        return "mock provider (offline deterministic templates, not an LLM)", True
    ok = p.is_available()
    return (f"{p.name} / {p.model}" + ("" if ok else " - NOT reachable, deterministic fallback in use")), ok


def load_profiles() -> dict:
    return json.loads(PROFILES_PATH.read_text(encoding="utf-8"))


def _seed_profiles(agent: TutorAgent) -> None:
    data = load_profiles()
    for s in data["students"]:
        if agent.learners.student_exists(s["student_id"]):
            continue
        mastery = dict(data["base_profiles"][s["base"]])
        mastery.update(s["overrides"])
        agent.learners.create_student(s["student_id"], s["display_name"], mastery, source="synthetic_assumption",
                                      misconceptions=s["misconceptions"])
