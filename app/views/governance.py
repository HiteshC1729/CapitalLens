"""Governance and Methodology: sources, methods, validation, agent controls, evaluation, reproducibility."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from cl_app import data, theme  # noqa: E402

theme.setup(
    "Governance and Methodology",
    "How the numbers in this application are produced, validated and limited.",
)
M = data.methodology()
tabs = st.tabs(
    [
        "Data sources",
        "Financial methodology",
        "Model validation",
        "Agent controls",
        "Agent evaluation",
        "Reproducibility",
    ]
)

with tabs[0]:
    st.markdown("\n".join(f"- {x}" for x in M["data_sources"]))
    cov = data.data_coverage()
    a, b = st.columns(2)
    a.markdown("**Available**\n" + "\n".join(f"- {x}" for x in cov["available"]))
    b.markdown("**Not available**\n" + "\n".join(f"- {x}" for x in cov["not_available"]))
    theme.note(
        "Licensing review and download manifests (URL, date, SHA-256): docs/DATA_SOURCES.md and data/manifests/. Raw files are kept unmodified."
    )

with tabs[1]:
    a, b = st.columns(2)
    with a:
        st.markdown("**Forecasting**\n" + "\n".join(f"- {x}" for x in M["forecasting"]))
    with b:
        st.markdown(
            "**Capital sensitivity**\n" + "\n".join(f"- {x}" for x in M["capital_sensitivity"])
        )
        st.markdown(
            "**Fed benchmark-inspired mode**\n" + "\n".join(f"- {x}" for x in M["fed_benchmark"])
        )
    theme.note("Full detail: docs/METHODOLOGY.md, docs/CAPITAL_SENSITIVITY.md.")

with tabs[2]:
    reg = data.require(data.registry)
    rows = []
    for name, c in reg["configs"].items():
        sel = next((x for x in c["common_window_metrics"] if x["model"] == c["selected_model"]), {})
        rows.append({"configuration": name, "selected model": c["selected_model"], "status": c["status"], "training rows": c["train_rows"],
                     "training origins": f"{c['train_first_origin']}–{c['train_last_origin']}", "RMSE vs naive (selected)": sel.get("rmse_vs_naive"),
                     "DM vs naive (selected)": sel.get("dm_stat_vs_naive")})  # fmt: skip
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    st.markdown("\n".join(f"- {x}" for x in M["limitations"]))

with tabs[3]:
    from capitallens.agent import tools as T

    st.markdown(
        "**Workflow (LangGraph):** scope guard → plan ↔ execute tools → draft → deterministic verification → one revision if needed → finalize.\n\n"
        "**Controls**\n"
        "- The model can call only the typed tools below. There is no shell, SQL, file-system or code tool.\n"
        "- Tool outputs and questions are treated as data, not instructions.\n"
        "- Every number in the answer must cite a tool call and a path; code checks it within rounding.\n"
        "- A keyword scope guard refuses unsupported analyses before any LLM call; the model is also told to check data coverage.\n"
        "- Statuses: *verified* (numbers matched, workflow complete), *incomplete* (numbers matched, but an LLM call failed or a limit was hit), "
        "*failed*, and *refused*.\n"
        "- Free-tier only: one request limiter per server process (pacing, request cap, bounded retries, stop on quota or authentication errors)."
    )
    st.dataframe(pd.DataFrame([{"tool": t.name, "evidence kind": t.kind, "description": t.description} for t in T.TOOLS.values()]),
                 hide_index=True, width="stretch")  # fmt: skip

with tabs[4]:
    st.markdown(
        f"{theme.tag('methodology')} **Numerical verification is not the same as analytical accuracy.** The verifier proves that each stated "
        "number came from a tool output. It cannot detect omitted context, weak reasoning or awkward notation. Those were graded separately "
        "with predefined checks and a manual review.",
        unsafe_allow_html=True,
    )
    runs = data.eval_runs()
    if runs:
        name = st.selectbox("Recorded run (raw results, local)", list(runs)[::-1], key="gv_run")
        st.dataframe(pd.DataFrame(runs[name]), hide_index=True, width="stretch")
        theme.note(
            "Read directly from reports/agent/eval/ (gitignored). Grades are as recorded, including failures; corrections are documented in the report below."
        )
    else:
        st.info(
            "Raw evaluation records are not present locally (reports/ is gitignored). The documented results are shown below."
        )
    report = data.doc("AGENT_EVALUATION.md")
    if report:
        with st.expander("Full evaluation report (docs/AGENT_EVALUATION.md)", expanded=False):
            st.markdown(report)
    else:
        st.warning("docs/AGENT_EVALUATION.md is missing.")

with tabs[5]:
    st.code(
        "uv sync --all-groups                 # dependencies from uv.lock\n"
        "uv run capitallens-ingest run        # Federal Reserve downloads with manifests\n"
        "uv run capitallens-process build     # cleaned panel, DuckDB, Parquet\n"
        "uv run capitallens-model research    # research findings\n"
        "uv run capitallens-model train       # backtests and model artifacts\n"
        "uv run pytest -q                     # offline tests\n"
        "uv run streamlit run app/streamlit_app.py",
        language="bash",
    )
    theme.note(
        "Results are retrospective. Re-running on newer Federal Reserve releases will change the latest values, and revisions can change history."
    )
