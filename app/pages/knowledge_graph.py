from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import NODE_COLORS, graph_figure
from components.services import get_agent

st.set_page_config(page_title="Knowledge graph - AdaptiveTutor", layout="wide")
agent = get_agent()
g = agent.graph
st.title("Praxeological knowledge graph")
st.caption("T (task type) -> tau (technique) -> theta (technology / justification) -> Theta (theory); plus concepts and misconceptions.")

types = st.multiselect("Node types", list(NODE_COLORS), default=list(NODE_COLORS))
task_id = st.selectbox("Highlight the subgraph retrieved for exercise", ["(none)"] + sorted(g.tasks),
                       format_func=lambda i: i if i == "(none)" else f"{i}: {g.tasks[i].equation}")
visible = {n for n in g.graph.nodes if g.graph.nodes[n]["type"].value in types}
highlight = g.get_subgraph(task_id).node_ids() if task_id != "(none)" else set()
st.plotly_chart(graph_figure(g.graph, visible, highlight), use_container_width=True)

if task_id != "(none)":
    sub = g.get_subgraph(task_id)
    st.subheader("Retrieved subgraph (what the LLM sees as domain knowledge)")
    st.code(sub.to_prompt_context())
    st.dataframe(pd.DataFrame(sub.edges, columns=["source", "target", "edge_type"]), use_container_width=True)

st.subheader("Nodes")
rows = [{"id": n, "type": d["type"].value, "name": d["data"].name, "difficulty": d["data"].difficulty,
         "description": d["data"].description} for n, d in g.graph.nodes(data=True) if d["type"].value in types]
st.dataframe(pd.DataFrame(rows), use_container_width=True)
