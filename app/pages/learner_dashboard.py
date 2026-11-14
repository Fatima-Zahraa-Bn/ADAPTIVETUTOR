from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import mastery_bar, mastery_history
from components.services import get_agent

st.set_page_config(page_title="Learner dashboard - AdaptiveTutor", layout="wide")
agent = get_agent()
st.title("Learner dashboard")
students = agent.learners.list_students()
sid = st.selectbox("Synthetic student", [s["student_id"] for s in students])
state = agent.learners.get_state(sid)
label = "heuristic scores" if state.tracker == "rule_based" else "BKT estimates, uncalibrated"
st.info(f"Initialisation: **{state.initialization}**. Values are {label}; they are not empirical probabilities.")

c1, c2, c3 = st.columns(3)
c1.metric("Interactions", state.interaction_count)
c2.metric("Assessment events", state.assessment_count)
c3.metric("Support level", state.support_level)

left, right = st.columns(2)
left.plotly_chart(mastery_bar(state.mastery, label), use_container_width=True)
right.plotly_chart(mastery_history(agent.learners.get_mastery_history(sid)), use_container_width=True)

st.subheader("Misconceptions")
if state.misconceptions:
    st.dataframe(pd.DataFrame([r.model_dump(mode="json") for r in state.misconceptions.values()]), use_container_width=True)
else:
    st.write("None recorded.")
st.subheader("Recent assessment events")
events = agent.learners.get_assessment_events(sid)
st.dataframe(pd.DataFrame(events[-20:]) if events else pd.DataFrame(), use_container_width=True)
if st.button("Reset this student (delete all progress)"):
    agent.learners.reset_student(sid)
    st.rerun()
