"""AdaptiveTutor - Streamlit entry point.

    streamlit run app/main.py
"""

from __future__ import annotations

import streamlit as st

from components.services import get_agent, provider_status

st.set_page_config(page_title="AdaptiveTutor", layout="wide")
agent = get_agent()
status, ok = provider_status(agent)

st.title("AdaptiveTutor")
st.caption("Adaptive LLM-based tutoring through learner modeling and praxeological knowledge representation - research prototype")
(st.success if ok else st.warning)(f"LLM: {status}")
st.markdown(
    """
**Pipeline:** student message -> deterministic verification (SymPy, bug library) -> learner model (BKT) ->
praxeological subgraph -> rule-based pedagogical policy -> constrained LLM phrasing -> validation / fallback -> state update.

Use the pages in the sidebar:

* **tutoring** - solve an exercise with a synthetic learner and see the chosen action and its rationale;
* **learner dashboard** - mastery estimates, trajectories, misconceptions, recent assessments;
* **knowledge graph** - explore tasks, techniques, technologies, theories, concepts and misconceptions;
* **research dashboard** - A/B/C experiment results and metrics.

All learner profiles are **synthetic** (no real student data). Mastery values are model estimates
(BKT with fixed, uncalibrated parameters), not measured probabilities.
"""
)
c1, c2, c3 = st.columns(3)
c1.metric("Exercises", len(agent.graph.tasks))
c2.metric("Graph nodes", agent.graph.graph.number_of_nodes())
c3.metric("Synthetic students", len(agent.learners.list_students()))
