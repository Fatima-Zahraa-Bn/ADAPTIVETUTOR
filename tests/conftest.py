from __future__ import annotations

from pathlib import Path

import pytest

from adaptive_tutor.domain.graph import PraxeologicalGraph
from adaptive_tutor.llm.provider import MockProvider
from adaptive_tutor.tutoring.agent import TutorAgent
from config.settings import DOMAIN_DIR


@pytest.fixture(scope="session")
def graph() -> PraxeologicalGraph:
    return PraxeologicalGraph.from_directory(DOMAIN_DIR)


@pytest.fixture()
def agent(graph: PraxeologicalGraph) -> TutorAgent:
    from adaptive_tutor.learner.bkt import BKTTracker
    from adaptive_tutor.storage.database import Database

    return TutorAgent(graph, Database(":memory:"), BKTTracker(), MockProvider())


@pytest.fixture()
def tmp_domain(tmp_path: Path) -> Path:
    import shutil

    dst = tmp_path / "domain"
    shutil.copytree(DOMAIN_DIR, dst)
    return dst
