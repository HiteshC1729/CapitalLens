"""AI Risk Analyst: the LangGraph + Gemini agent with deterministic verification.

Gemini is called only when the form is submitted. Answers are kept for the session.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from cl_app import analyst as A  # noqa: E402
from cl_app import theme  # noqa: E402

theme.setup(
    "AI Risk Analyst",
    "Ask an analytical question. The model chooses controlled tools, writes commentary, and code verifies every number against the tool outputs.",
)
A.init()

STATUS = {
    "verified": (
        "success",
        "Verified",
        "Every stated number matches a tool output and the workflow completed.",
    ),
    "incomplete": (
        "warning",
        "Incomplete",
        "Numbers match tool outputs, but an LLM call failed or a limit cut the run short. Treat as partial.",
    ),
    "failed": (
        "error",
        "Failed verification",
        "At least one number or label could not be verified, or no answer was produced. Do not rely on it.",
    ),
    "refused": (
        "info",
        "Refused: outside data coverage",
        "The question needs data CapitalLens does not have.",
    ),
}

from capitallens.config.settings import Settings  # noqa: E402

cfg = Settings()
ready = A.key_configured()
c = st.columns([3, 2])
with c[0]:
    theme.note(f"Model: <b>{cfg.gemini_model}</b> (free tier) · thinking level {cfg.gemini_thinking_level} · paced at {cfg.gemini_rpm:g} requests/min, "
               f"max {cfg.gemini_max_requests} requests per server process. Questions and public Federal Reserve aggregates are sent to Google; nothing else.")  # fmt: skip
with c[1]:
    lim = A.shared_limiter() if ready else None
    if lim is not None:
        theme.note(
            f"Gemini requests used by this server process: <b>{lim.requests}</b> of {lim.max_requests}"
            + (f" · <b>stopped:</b> {lim.stopped}" if lim.stopped else "")
        )

if not ready:
    st.warning(
        "**Gemini is not configured.** The analytics pages work without it. To enable the analyst, add your key to the gitignored project `.env` file:"
    )
    st.code("GEMINI_API_KEY=your-key-here", language="bash")
    st.caption("The key is read only through the settings module and is never displayed or logged.")

if st.session_state[A.INFLIGHT]:
    st.warning(
        f'A previous request ("{st.session_state[A.INFLIGHT]["question"][:80]}") was interrupted by a page change. It was not retried. Submit it again if needed.'
    )
    st.session_state[A.INFLIGHT] = None


def _use_suggestion() -> None:
    pick = st.session_state["an_pick"]
    st.session_state["an_q"] = "" if pick == "(write your own)" else pick


st.session_state.setdefault("an_q", "")
st.selectbox(
    "Suggested questions",
    ["(write your own)", *A.SUGGESTED],
    key="an_pick",
    on_change=_use_suggestion,
)
with st.form("ask", clear_on_submit=False, border=True):
    q = st.text_area("Question", height=90, max_chars=2000, key="an_q")
    again = st.checkbox(
        "Ask again even if this question was already answered in this session", key="an_again"
    )
    sent = st.form_submit_button("Ask the analyst", type="primary", disabled=not ready)

if sent and q.strip():
    prev = A.previous(q)
    if prev and not again:
        st.info(
            "Already answered in this session; showing the stored result (no new API call). Tick “Ask again” to re-run."
        )
    else:
        with st.status(
            "Running the analyst: planning, calling tools, drafting, verifying…", expanded=False
        ) as box:
            rec = A.submit(q.strip())
            box.update(
                label=f"Finished in {rec['seconds']} s",
                state="complete" if rec["report"] else "error",
            )
elif sent:
    st.warning("Enter a question first.")


def render(rec: dict) -> None:
    if rec["error"] == "missing_key":
        st.error("Gemini is not configured (missing GEMINI_API_KEY).")
        return
    if rec["error"]:
        st.error(
            f"The analyst could not run ({rec['error']}). No partial answer is shown. Check the network and try again later."
        )
        return
    r = rec["report"]
    kind, title, expl = STATUS[A.outcome(r)]
    getattr(st, kind)(f"**{title}.** {expl}")
    err = A.classify_error(r)
    if err == "quota":
        st.warning(
            "The free-tier quota or rate limit was reached. Further requests are blocked for this server process; try again after the quota resets (daily limits reset at midnight Pacific time)."
        )
    elif err == "auth":
        st.error("Gemini rejected the API key. Check GEMINI_API_KEY in `.env`.")
    st.markdown(f"#### Summary\n{r.executive_summary}")
    if r.key_findings:
        st.markdown("#### Findings")
        for fnd in r.key_findings:
            st.markdown(f"{theme.tag(fnd.kind)} {fnd.statement}", unsafe_allow_html=True)
    if r.supporting_evidence:
        with st.expander(
            f"Evidence: {sum(c.matched for c in r.supporting_evidence)}/{len(r.supporting_evidence)} numbers matched tool outputs"
        ):
            st.dataframe(pd.DataFrame([{"finding": c.finding_index, "value": c.claim.value, "unit": c.claim.unit, "tool call": c.claim.call_id,
                                        "path": c.claim.path, "tool value": c.actual, "matched": c.matched, "reason": c.reason}
                                       for c in r.supporting_evidence]), hide_index=True, width="stretch")  # fmt: skip
    a, b = st.columns(2)
    with a:
        with st.expander("Sources and periods"):
            st.markdown("\n".join(f"- {x}" for x in r.sources + r.periods) or "None")
        with st.expander("Assumptions and methodology"):
            st.markdown("\n".join(f"- {x}" for x in r.methodology_and_assumptions) or "None")
    with b:
        with st.expander("Limitations", expanded=True):
            st.markdown("\n".join(f"- {x}" for x in r.limitations) or "None")
        with st.expander(f"Tool trace ({len(r.tool_trace)} calls) and verification"):
            st.dataframe(pd.DataFrame([{"call": t.call_id, "tool": t.tool, "arguments": str(t.arguments), "ok": t.ok,
                                        "ms": t.duration_ms, "error": t.error} for t in r.tool_trace]), hide_index=True, width="stretch")  # fmt: skip
            st.markdown(
                f"Verification status: **{r.verification.status}** · revisions: {r.verification.revisions}"
            )
            for i in r.verification.issues + r.workflow_errors:
                st.markdown(f"- {i}")
    theme.note(f"{r.label} Model: {r.model}. Took {rec['seconds']} s.")


hist = st.session_state[A.HISTORY]
if hist:
    st.markdown("---")
    for i, rec in enumerate(reversed(hist)):
        with st.container(border=True):
            st.markdown(f"**Q{len(hist) - i}.** {rec['question']}")
            if i == 0 or st.toggle("Show answer", key=f"an_show_{rec['id']}"):
                render(rec)
else:
    theme.note(
        "No questions asked yet in this session. Nothing is sent to Gemini until you press “Ask the analyst”."
    )
