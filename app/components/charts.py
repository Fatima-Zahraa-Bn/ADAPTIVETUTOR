"""Plotly figures used by the dashboards."""

from __future__ import annotations

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

NODE_COLORS = {"TASK_TYPE": "#2a6fdb", "TECHNIQUE": "#16a34a", "TECHNOLOGY": "#d97706", "THEORY": "#7c3aed",
               "CONCEPT": "#0891b2", "MISCONCEPTION": "#dc2626"}


def mastery_bar(mastery: dict[str, float], label: str) -> go.Figure:
    df = pd.DataFrame({"concept": list(mastery), "mastery": list(mastery.values())}).sort_values("mastery")
    fig = px.bar(df, x="mastery", y="concept", orientation="h", range_x=[0, 1], title=f"Current mastery ({label})")
    for x, name in ((0.3, "0.30"), (0.6, "0.60"), (0.85, "0.85")):
        fig.add_vline(x=x, line_dash="dot", line_color="gray", annotation_text=name)
    fig.update_layout(template="plotly_white", height=420)
    return fig


def mastery_history(history: list[dict]) -> go.Figure:
    if not history:
        return go.Figure()
    df = pd.DataFrame(history)
    df["step"] = df.groupby("concept_id").cumcount()
    fig = px.line(df, x="step", y="mastery", color="concept_id", markers=True, range_y=[0, 1],
                  title="Mastery trajectory per concept (assessment events)")
    fig.update_layout(template="plotly_white", height=420)
    return fig


def graph_figure(g: nx.MultiDiGraph, visible: set[str], highlight: set[str]) -> go.Figure:
    sub = g.subgraph(visible)
    pos = nx.spring_layout(nx.DiGraph(sub), seed=3, k=0.9)
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for u, v in sub.edges():
        edge_x += [pos[u][0], pos[v][0], None]
        edge_y += [pos[u][1], pos[v][1], None]
    fig = go.Figure(go.Scatter(x=edge_x, y=edge_y, mode="lines", line={"width": 0.6, "color": "#bbb"}, hoverinfo="none",
                               showlegend=False))
    for ntype, color in NODE_COLORS.items():
        nodes = [n for n in sub.nodes if sub.nodes[n]["type"].value == ntype]
        if not nodes:
            continue
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text", name=ntype,
            text=[n if n in highlight else "" for n in nodes], textposition="top center", textfont={"size": 9},
            hovertext=[f"{sub.nodes[n]['data'].name}<br>{sub.nodes[n]['data'].description[:120]}" for n in nodes],
            hoverinfo="text",
            marker={"size": [16 if n in highlight else 8 for n in nodes], "color": color,
                    "opacity": [1.0 if (not highlight or n in highlight) else 0.25 for n in nodes],
                    "line": {"width": [2 if n in highlight else 0 for n in nodes], "color": "black"}},
        ))
    fig.update_layout(template="plotly_white", height=650, xaxis={"visible": False}, yaxis={"visible": False},
                      title="Praxeological knowledge graph")
    return fig
