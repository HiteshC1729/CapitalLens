"""CapitalLens dashboard entry point: ``uv run streamlit run app/streamlit_app.py``.

Pages live in ``app/views``. They present results from ``src/capitallens``; they compute nothing
financial themselves. The AI Risk Analyst calls Gemini only when a question is submitted.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="CapitalLens", page_icon=None, layout="wide")

VIEWS = Path(__file__).resolve().parent / "views"
pages = {
    "Analytics": [
        st.Page(VIEWS / "overview.py", title="Market Overview", default=True),
        st.Page(VIEWS / "research.py", title="Research Explorer"),
        st.Page(VIEWS / "models.py", title="Predictive Models"),
        st.Page(VIEWS / "stress_lab.py", title="Capital Stress Lab"),
    ],
    "AI and governance": [
        st.Page(VIEWS / "analyst.py", title="AI Risk Analyst"),
        st.Page(VIEWS / "governance.py", title="Governance and Methodology"),
    ],
}

with st.sidebar:
    st.markdown("### CapitalLens")
    st.caption(
        "Independent analytics on US consumer credit risk and illustrative bank capital "
        "sensitivity. Federal Reserve Board data only. Not affiliated with any bank. "
        "Not investment advice and not a regulatory stress test."
    )

st.navigation(pages, position="sidebar").run()
