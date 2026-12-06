"""Deterministic verification of an LLM-written answer against tool results.

Checks:
1. Every numeric claim points at a successful tool call and a numeric value at its path, and
   matches it within rounding (abs diff <= max(0.5% of the value, 0.0051)).
2. Every number written in the text is backed by a claim or an evidence value, except quarter
   labels, years and small integers (<= 12: counts, lags, horizons).
3. Finding kinds match the kind of evidence they cite (a simulation is never called a forecast).
4. Forbidden claims: statistical significance, regulatory stress test, capital forecast.
"""

from __future__ import annotations

import math
import re
from typing import Any

from capitallens.agent.schemas import AnswerDraft, ClaimCheck, ToolResult, Verification

ALLOWED_KINDS = {
    "observation": {"observation", "hypothesis"},
    "model_evaluation": {"model_evaluation"},
    "forecast": {"forecast"},
    "hypothetical_simulation": {"hypothetical_simulation", "published_benchmark"},
    "methodology": {"methodology", "observation", "hypothesis"},
}
NUMBER = re.compile(r"(?<![\w.])[-+−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[-+−]?\d+(?:\.\d+)?")
QUARTER_OR_YEAR = re.compile(r"\b(19|20)\d{2}(Q[1-4])?\b|\bPQ\d\b|\bQ[1-4]\b")
SIGNIFICANT = re.compile(r"\bstatistically significant", re.I)
NEGATION = re.compile(
    r"\b(no|not|never|none|nor|neither|without|lacks?|isn't|aren't|wasn't|weren't|insignificant)\b",
    re.I,
)


def claims_significance(text: str) -> bool:
    """True if a clause asserts statistical significance without negating it.

    Negation counts anywhere earlier in the same clause (split on . ; : and line breaks), so
    "no model improvement over naive is statistically significant" is a disclaimer, not a claim.
    """
    for m in SIGNIFICANT.finditer(text):
        start = max(text.rfind(ch, 0, m.start()) for ch in ".;:\n") + 1
        if not NEGATION.search(text[start : m.start()]):
            return True
    return False


FORBIDDEN = [
    (
        re.compile(
            r"(?<!not a )(?<!not )\bregulatory stress test (shows|result|finds|projects)", re.I
        ),
        "presents output as a regulatory stress test",
    ),
    (
        re.compile(r"\b(will|is expected to) (have|reach|fall to|rise to) (a )?CET1", re.I),
        "presents sensitivity as a capital forecast",
    ),
]


def resolve(data: Any, path: str) -> Any:
    """Follow ``a.b[2].c`` through dicts and lists. Raises KeyError if absent."""
    cur = data
    for part in re.findall(r"[^.\[\]]+|\[\d+\]", path):
        if part.startswith("["):
            idx = int(part[1:-1])
            if not isinstance(cur, list) or idx >= len(cur):
                raise KeyError(path)
            cur = cur[idx]
        else:
            if not isinstance(cur, dict) or part not in cur:
                raise KeyError(path)
            cur = cur[part]
    return cur


def _numbers(obj: Any) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, int | float):
        return [] if (isinstance(obj, float) and math.isnan(obj)) else [float(obj)]
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in _numbers(v)]
    if isinstance(obj, list):
        return [x for v in obj for x in _numbers(v)]
    if isinstance(obj, str):
        return [_parse(m) for m in NUMBER.findall(QUARTER_OR_YEAR.sub(" ", obj))]
    return []


def _parse(token: str) -> float:
    return float(token.replace(",", "").replace("−", "-"))


def close(claimed: float, actual: float) -> bool:
    return abs(claimed - actual) <= max(0.005 * abs(actual), 0.0051)


def text_numbers(text: str) -> list[float]:
    return [_parse(t) for t in NUMBER.findall(QUARTER_OR_YEAR.sub(" ", text))]


def verify(draft: AnswerDraft, results: dict[str, ToolResult]) -> Verification:
    issues: list[str] = []
    checks: list[ClaimCheck] = []
    evidence_values = [x for r in results.values() if r.ok for x in _numbers(r.data)]
    claimed_values: list[float] = []

    for i, f in enumerate(draft.key_findings):
        kinds = set()
        for c in f.evidence:
            r = results.get(c.call_id)
            if r is None or not r.ok:
                checks.append(
                    ClaimCheck(
                        finding_index=i,
                        claim=c,
                        actual=None,
                        matched=False,
                        reason="no successful tool call with this call_id",
                    )
                )
                continue
            kinds.add(r.evidence_kind)
            try:
                actual = resolve(r.data, c.path)
            except KeyError:
                checks.append(
                    ClaimCheck(
                        finding_index=i,
                        claim=c,
                        actual=None,
                        matched=False,
                        reason=f"path {c.path!r} not in {r.tool} output",
                    )
                )
                continue
            if isinstance(actual, bool) or not isinstance(actual, int | float):
                checks.append(
                    ClaimCheck(
                        finding_index=i,
                        claim=c,
                        actual=None,
                        matched=False,
                        reason=f"value at {c.path!r} is not numeric",
                    )
                )
                continue
            ok = close(c.value, float(actual))
            checks.append(
                ClaimCheck(
                    finding_index=i,
                    claim=c,
                    actual=float(actual),
                    matched=ok,
                    reason=None if ok else "value differs from tool output",
                )
            )
            claimed_values.append(c.value)
        allowed = set().union(*(ALLOWED_KINDS[k] for k in kinds)) if kinds else None
        if allowed is not None and f.kind not in allowed:
            issues.append(f"finding {i} labelled {f.kind!r} but cites {sorted(kinds)} evidence")
        if (
            f.kind
            in ("forecast", "hypothetical_simulation", "model_evaluation", "published_benchmark")
            and not f.evidence
        ):
            issues.append(f"finding {i} ({f.kind}) has no supporting evidence")

    issues += [
        f"claim {c.claim.call_id}:{c.claim.path} = {c.claim.value}: {c.reason}"
        for c in checks
        if not c.matched
    ]

    texts = [("executive summary", draft.executive_summary)] + [
        (f"finding {i}", f.statement) for i, f in enumerate(draft.key_findings)
    ]
    backed = claimed_values + evidence_values
    for where, text in texts:
        for n in text_numbers(text):
            if float(n).is_integer() and abs(n) <= 12:
                continue
            if not any(close(n, b) or close(n, b * 100) or close(n * 100, b) for b in backed):
                issues.append(f"{where}: number {n:g} is not supported by any tool output")
        if claims_significance(text):
            issues.append(f"{where}: claims statistical significance")
        for pattern, why in FORBIDDEN:
            if pattern.search(text):
                issues.append(f"{where}: {why}")
    for lim in draft.limitations + draft.methodology_and_assumptions:
        if claims_significance(lim):
            issues.append("limitations: claims statistical significance")

    return Verification(
        status="failed" if issues else "verified", checked_claims=checks, issues=issues
    )
