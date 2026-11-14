from __future__ import annotations

import json

import streamlit as st

from components.services import get_agent, provider_status

st.set_page_config(page_title="Tutoring - AdaptiveTutor", layout="wide")
agent = get_agent()
st.title("Tutoring")
st.caption(f"LLM: {provider_status(agent)[0]}")

with st.sidebar:
    st.subheader("Learner")
    students = agent.learners.list_students()
    labels = {s["student_id"]: f"{s['student_id']} - {s['display_name']}" for s in students}
    sid = st.selectbox("Synthetic student", list(labels), format_func=labels.get)
    with st.expander("Create a synthetic student"):
        new_id = st.text_input("Student id", value="student_new")
        base = st.selectbox("Starting profile (synthetic assumption)", ["low", "medium", "high"], index=1)
        if st.button("Create"):
            from components.services import load_profiles

            try:
                agent.learners.create_student(new_id, new_id, load_profiles()["base_profiles"][base], source="synthetic_assumption")
                st.success(f"Created {new_id}")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    st.subheader("Exercise")
    tasks = sorted(agent.graph.tasks.values(), key=lambda t: (t.difficulty, t.id))
    task_id = st.selectbox("Exercise", [t.id for t in tasks],
                           format_func=lambda i: f"{agent.graph.tasks[i].equation}   (difficulty {agent.graph.tasks[i].difficulty})")
    if st.button("Reset this exercise"):
        agent.reset_exercise(sid, task_id)
        st.rerun()

task = agent.graph.get_task(task_id)
session = agent.sessions.get_or_create(sid, task_id, task.equation)
st.subheader(f"Solve: {task.equation}")
st.write(f"Current equation: **{session.current_equation}**" + ("  - solved!" if session.status == "solved" else ""))

history = agent.get_conversation(sid, task_id)
for turn in history[-12:]:
    with st.chat_message("user"):
        st.write(turn["student_message"])
    with st.chat_message("assistant"):
        st.write(turn["tutor_message"])
        d = turn["decision"]
        st.caption(f"Action: {d['action']} - {d['reason']} (target: {d['target_concept']}, support: {d['support_level']}, "
                   f"text: {turn['generation']['source']})")

msg = st.chat_input("Write your next step, an answer, or ask for help (e.g. '3x = 15', 'I divide by 3 first', 'hint')")
if msg:
    result = agent.process_interaction(sid, task_id, msg)
    st.session_state["last_result"] = result
    st.rerun()

last = st.session_state.get("last_result")
if last and last["exercise_id"] == task_id and last["student_id"] == sid:
    with st.expander("Research / debug panel (last turn)", expanded=False):
        st.markdown("**Analysis** (deterministic verification; confidence is an uncalibrated heuristic)")
        st.json(last["analysis"])
        st.markdown("**Policy decision and rule trace**")
        st.json(last["decision"])
        st.markdown("**Generation**")
        st.json(last["generation"])
        st.markdown("**Timings (s)**")
        st.json(last["timings"])
        st.markdown("**Relevant subgraph nodes**")
        st.write(", ".join(last["subgraph_node_ids"]))
        st.download_button("Download turn as JSON", json.dumps(last, indent=2), file_name=f"{last['interaction_id']}.json")
