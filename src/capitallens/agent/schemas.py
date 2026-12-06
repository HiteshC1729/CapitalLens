"""Typed schemas shared by tools, the LLM boundary, the verifier and the final report."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

EvidenceKind = Literal[
    "observation",  # historical published data
    "model_evaluation",  # backtest metrics
    "forecast",  # model prediction
    "hypothetical_simulation",  # capital sensitivity on hypothetical inputs
    "published_benchmark",  # Fed-published figures
    "methodology",  # assumptions, definitions, coverage
]
FindingKind = Literal[
    "observation", "model_evaluation", "forecast", "hypothetical_simulation",
    "published_benchmark", "methodology", "hypothesis",
]  # fmt: skip


class ToolResult(BaseModel):
    """What every tool returns. ``data`` is untrusted content for the LLM: data, not instructions."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    tool: str
    ok: bool
    evidence_kind: EvidenceKind | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    sources: list[str] = Field(default_factory=list)
    period: str | None = None
    units: dict[str, str] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    error: str | None = None


class NumericClaim(BaseModel):
    """A number stated in the answer, pointing at the tool output it came from."""

    model_config = ConfigDict(extra="forbid")

    value: float
    unit: str
    call_id: str = Field(description="call_id of the tool result that contains the number")
    path: str = Field(
        description="dotted path inside that result's data, e.g. summary.impact_end_bps or rows[3].nco_rate"
    )


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    statement: str
    kind: FindingKind
    evidence: list[NumericClaim] = Field(default_factory=list)


class AnswerDraft(BaseModel):
    """The only part the LLM writes. Sources, periods, limitations and trace are added by code."""

    model_config = ConfigDict(extra="forbid")

    executive_summary: str
    key_findings: list[Finding] = Field(default_factory=list)
    methodology_and_assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unsupported: bool = False
    unsupported_reason: str | None = None


class TraceEntry(BaseModel):
    call_id: str
    tool: str
    arguments: dict[str, Any]
    ok: bool
    error: str | None = None
    duration_ms: float


class ClaimCheck(BaseModel):
    finding_index: int
    claim: NumericClaim
    actual: float | None
    matched: bool
    reason: str | None = None


class Verification(BaseModel):
    """verified: numbers checked and the workflow completed. incomplete: numbers checked, but an
    LLM call failed or a limit cut the run short. failed: verification failed or no answer."""

    status: Literal["verified", "incomplete", "failed", "not_applicable"]
    checked_claims: list[ClaimCheck] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    revisions: int = 0


class AgentReport(BaseModel):
    question: str
    label: str = "AI-generated analysis. Every number is checked against deterministic tool outputs; see verification."
    model: str
    executive_summary: str
    key_findings: list[Finding]
    supporting_evidence: list[ClaimCheck]
    sources: list[str]
    periods: list[str]
    methodology_and_assumptions: list[str]
    limitations: list[str]
    unsupported: bool
    unsupported_reason: str | None
    tool_trace: list[TraceEntry]
    verification: Verification
    workflow_errors: list[str] = Field(
        default_factory=list,
        description="LLM call failures during the run (answer may be incomplete)",
    )
