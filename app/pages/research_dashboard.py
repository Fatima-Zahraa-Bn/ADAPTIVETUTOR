from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from components.services import get_agent  # noqa: F401 - must come first: sets up sys.path
from adaptive_tutor.evaluation.reporting import comparison_chart, latency_chart, load_run, summary_table  # noqa: E402
from config.settings import RESULTS_DIR  # noqa: E402

st.set_page_config(page_title="Research dashboard - AdaptiveTutor", layout="wide")
st.title("Research dashboard")
st.caption("Systems: A = LLM only, B = LLM + learner state, C = fully coupled (learner model + praxeological graph + policy + LLM).")

runs = sorted([p for p in RESULTS_DIR.iterdir() if p.is_dir() and (p / "metrics.json").exists()], reverse=True) if RESULTS_DIR.exists() else []
with st.expander("Run a new experiment"):
    st.write("The mock provider validates the pipeline only. For a real comparison run with Ollama from a terminal:")
    st.code("python experiments/run_experiments.py --provider ollama --model llama3.2:3b --split test --repeats 3")
    if st.button("Run pipeline check with the mock provider (test split)"):
        from adaptive_tutor.evaluation.runner import ExperimentConfig, ExperimentRunner

        with st.spinner("Running..."):
            out = ExperimentRunner(ExperimentConfig(split="test", provider="mock", model="mock-1")).run()
        st.success(f"Results in {out}")
        st.rerun()

if not runs:
    st.info("No experiment results yet. Run `python experiments/run_experiments.py` first.")
    st.stop()

run = st.selectbox("Run", runs, format_func=lambda p: p.name)
meta, metrics, raw = load_run(run)
(st.warning if meta.get("is_mock") else st.info)(meta["disclaimer"])
st.write(f"Provider/model: `{meta['provider']}` / `{meta['model']}` - prompt `{meta['prompt_version']}` - "
         f"split `{meta['config']['split']}` - {meta['n_scenarios']} scenarios x {meta['config']['repeats']} repeat(s)")
df = summary_table(metrics)
st.dataframe(df, use_container_width=True)
c1, c2 = st.columns(2)
c1.plotly_chart(comparison_chart(df), use_container_width=True)
c2.plotly_chart(latency_chart(raw), use_container_width=True)

st.subheader("Misconception detection per class")
system = st.selectbox("System", [s for s in metrics if not s.startswith("_")])
st.dataframe(pd.DataFrame(metrics[system]["misconception_detection"]["per_class"]).T, use_container_width=True)
st.subheader("Knowledge tracing on simulated learners")
st.json(metrics.get("_knowledge_tracking_simulation", {}))
st.subheader("Raw outputs")
st.dataframe(pd.DataFrame([{k: o[k] for k in ("system", "scenario_id", "action", "detected_misconception", "judged_correctness",
                                              "fallback_used", "failed", "message")} for o in raw]), use_container_width=True)
st.download_button("Download metrics.json", json.dumps(metrics, indent=2), file_name="metrics.json")
