"""Tables, charts (Plotly HTML) and a Markdown report for one experiment run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go

SYSTEM_LABELS = {"A": "A - LLM only", "B": "B - LLM + learner", "C": "C - fully coupled"}


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return "n/a" if v != v else f"{v:.3f}"
    return str(v)


def summary_table(metrics: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for s, m in metrics.items():
        if s.startswith("_"):
            continue
        lat = m["latency"].get("total_s", {})
        rows.append({
            "system": SYSTEM_LABELS.get(s, s),
            "math_correctness": m["mathematical_correctness"]["value"],
            "misconception_macro_f1": m["misconception_detection"]["macro_f1"],
            "misconception_micro_f1": m["misconception_detection"]["micro_f1"],
            "action_acceptable": m["action_accuracy"]["acceptable"],
            "action_exact": m["action_accuracy"]["exact"],
            "correctness_judgement": m["correctness_judgement"]["value"],
            "answer_reveal_rate": m["answer_reveal_violations"]["rate"],
            "misconception_targeting": m["misconception_targeting"]["value"],
            "personalization_appropriate": m["personalization"]["appropriate_differentiation_rate"],
            "valid_structured": m["reliability"]["valid_structured_output_rate"],
            "fallback_rate": m["reliability"]["fallback_rate"],
            "failure_rate": m["reliability"]["application_failure_rate"],
            "latency_mean_s": lat.get("mean"),
            "latency_p95_s": lat.get("p95"),
        })
    return pd.DataFrame(rows)


def _markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def comparison_chart(df: pd.DataFrame) -> go.Figure:
    metrics = ["math_correctness", "misconception_micro_f1", "action_acceptable", "correctness_judgement",
               "misconception_targeting", "personalization_appropriate"]
    fig = go.Figure()
    for _, r in df.iterrows():
        fig.add_bar(name=r["system"], x=metrics, y=[r[m] if r[m] is not None else 0 for m in metrics])
    fig.update_layout(barmode="group", yaxis_range=[0, 1], title="System comparison (synthetic scenarios)",
                      yaxis_title="score", template="plotly_white")
    return fig


def latency_chart(raw: list[dict]) -> go.Figure:
    fig = go.Figure()
    for s in sorted({o["system"] for o in raw}):
        vals = [o["latency"].get("total_s", 0) for o in raw if o["system"] == s]
        fig.add_box(y=vals, name=SYSTEM_LABELS.get(s, s))
    fig.update_layout(title="End-to-end latency per response", yaxis_title="seconds", template="plotly_white")
    return fig


def load_run(run_dir: Path) -> tuple[dict, dict, list[dict]]:
    meta = json.loads((run_dir / "config.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    raw = [json.loads(line) for line in (run_dir / "raw_outputs.jsonl").read_text().splitlines() if line.strip()]
    return meta, metrics, raw


def write_report(run_dir: Path) -> Path:
    meta, metrics, raw = load_run(run_dir)
    df = summary_table(metrics)
    df.to_csv(run_dir / "summary.csv", index=False)
    comparison_chart(df).write_html(run_dir / "comparison.html", include_plotlyjs="cdn")
    latency_chart(raw).write_html(run_dir / "latency.html", include_plotlyjs="cdn")
    sim = metrics.get("_knowledge_tracking_simulation", {})
    lines = [
        f"# Experiment report - {meta['run_id']}",
        "",
        f"> {meta['disclaimer']}",
        "",
        f"- Provider / model: `{meta['provider']}` / `{meta['model']}`  ",
        f"- Prompt version: `{meta['prompt_version']}`; split: `{meta['config']['split']}`; scenarios: {meta['n_scenarios']}; "
        f"repeats: {meta['config']['repeats']}; temperature: {meta['config']['temperature']}; seed: {meta['config']['seed']}",
        f"- Timestamp (UTC): {meta['timestamp_utc']}",
        "",
        "## Summary",
        "",
        _markdown_table(df),
        "",
        "## Misconception detection per class",
        "",
    ]
    for s, m in metrics.items():
        if s.startswith("_"):
            continue
        lines.append(f"### {SYSTEM_LABELS.get(s, s)}")
        lines.append("")
        lines.append("| misconception | precision | recall | F1 | support |")
        lines.append("|---|---|---|---|---|")
        for c, v in m["misconception_detection"]["per_class"].items():
            lines.append(f"| {c} | {_fmt(v['precision'])} | {_fmt(v['recall'])} | {_fmt(v['f1'])} | {v['support']} |")
        lines.append("")
        if s == "C":
            lat = m["latency"]
            lines.append("Latency breakdown (System C, seconds): " + ", ".join(
                f"{k}: mean {_fmt(v['mean'])}, median {_fmt(v['median'])}, p95 {_fmt(v['p95'])}" for k, v in lat.items()))
            lines.append("")
            lines.append(f"Knowledge-tracking checks during runs: {m['knowledge_tracking']}")
            lines.append("")
    if sim:
        lines += ["## Knowledge tracing on simulated learners (H4)", "",
                  "| simulator | tracker | MAE vs true state | Brier (next answer) |", "|---|---|---|---|"]
        for name, res in sim.items():
            for tr in res["mae_vs_true_state"]:
                lines.append(f"| {name} | {tr} | {_fmt(res['mae_vs_true_state'][tr])} | {_fmt(res['brier_next_answer'][tr])} |")
        lines += ["", "The matched simulator uses the same model family as BKT and therefore favours BKT by construction; "
                  "the mismatched simulator uses different slip/guess/learning rates.", ""]
    failures = [o for o in raw if o["failed"]]
    lines += ["## Errors and failures", "", f"Application failures: {len(failures)}"]
    for o in failures[:20]:
        lines.append(f"- {o['system']} {o['scenario_id']}: {o['error']}")
    lines += ["", "## Error analysis (scenarios where a system disagrees with the labels)", ""]
    scen = {}
    for split_file in ("development_scenarios.json", "test_scenarios.json"):
        from config.settings import EVALUATION_DIR

        for sc in json.loads((EVALUATION_DIR / split_file).read_text())["scenarios"]:
            scen[sc["scenario_id"]] = sc
    lines += ["| system | scenario | expected misconception | detected | expected action(s) | chosen action |", "|---|---|---|---|---|---|"]
    for o in raw:
        sc = scen.get(o["scenario_id"])
        if sc is None or o["failed"] or o["repeat"] != 0:
            continue
        bad_action = o["action"] not in sc["acceptable_actions"]
        bad_misc = (o["detected_misconception"] or None) != sc["expected_misconception"]
        if bad_action or bad_misc:
            lines.append(f"| {o['system']} | {o['scenario_id']} | {sc['expected_misconception']} | {o['detected_misconception']} | "
                         f"{'/'.join(sc['acceptable_actions'])} | {o['action']} |")
    lines += ["", "Charts: `comparison.html`, `latency.html`. Raw outputs: `raw_outputs.jsonl`."]
    path = run_dir / "report.md"
    path.write_text("\n".join(lines) + "\n")
    return path
