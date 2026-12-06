"""Pure validation functions: bytes in, ``ValidationResult`` out.

Validators never modify or repair data. A blank value is *reported* as missing, never
filled. Errors make a file fail validation. Warnings are recorded but do not fail it.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from xml.etree import ElementTree as ET

from capitallens.config.sources import FedPackage, FileSource, SeriesSpec
from capitallens.ingestion.models import ValidationResult

MISSING_TOKENS = {"", ".", "NA", "null"}
QUARTER_RE = re.compile(r"^(\d{4}) Q([1-4])$")
MAX_LISTED = 20


# ----- helpers -----
def _decode(content: bytes) -> tuple[str | None, str | None]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        return None, f"not valid UTF-8: {exc}"
    head = text.lstrip()[:200].lower()
    if head.startswith("<!doctype") or head.startswith("<html") or "<html" in head:
        return None, "content looks like HTML, not data (blocked, captcha or error page?)"
    return text, None


def _result(errors: list[str], warnings: list[str], coverage: dict) -> ValidationResult:
    return ValidationResult(passed=not errors, errors=errors, warnings=warnings, coverage=coverage)


def _to_float(token: str) -> float | None:
    try:
        value = float(token)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _add_months(d: date, months: int) -> date:
    total = d.year * 12 + (d.month - 1) + months
    return date(total // 12, total % 12 + 1, 1)


def period_end(period_start: date, frequency: str) -> date:
    """Last calendar day of the period that starts on ``period_start``."""
    if frequency == "daily":
        return period_start
    months = 3 if frequency == "quarterly" else 1
    from datetime import timedelta

    return _add_months(period_start, months) - timedelta(days=1)


def _parse_date(token: str) -> date | None:
    try:
        return date.fromisoformat(token)
    except ValueError:
        return None


def _check_spacing(dates: list[date], frequency: str) -> list[str]:
    """Return calendar gaps. Daily series only flag gaps longer than 10 days."""
    gaps: list[str] = []
    for prev, cur in zip(dates, dates[1:], strict=False):
        if frequency == "daily":
            if (cur - prev).days > 10:
                gaps.append(f"{prev}->{cur}")
            continue
        step = 3 if frequency == "quarterly" else 1
        if _add_months(prev, step) != cur:
            gaps.append(f"{prev}->{cur}")
    return gaps


# ----- Federal Reserve data packages -----
def validate_observations(
    rows: list[tuple[str, str | None]], spec: SeriesSpec, label: str
) -> ValidationResult:
    """Validate one series given as (date text, value text or None for blank).

    Blanks are reported, never filled. Quarterly series use quarter-end dates.
    """
    errors: list[str] = []
    warnings: list[str] = []
    dates: list[date] = []
    missing: list[str] = []
    for index, (period, value) in enumerate(rows, start=1):
        d = _parse_date(period)
        if d is None:
            errors.append(f"{label} obs {index}: invalid date {period!r}")
            continue
        dates.append(d)
        if value is None:
            missing.append(period)
        elif _to_float(value) is None:
            errors.append(f"{label} {period}: non-numeric value {value!r}")
    dupes = sorted(str(d) for d, n in Counter(dates).items() if n > 1)
    if dupes:
        errors.append(f"{label}: duplicate observation dates {dupes[:MAX_LISTED]}")
    if dates != sorted(dates):
        errors.append(f"{label}: observation dates are not in ascending order")
    starts = sorted({_period_start(d, spec.frequency) for d in dates})
    gaps = _check_spacing(starts, spec.frequency)
    if gaps:
        errors.append(f"{label}: missing periods ({spec.frequency}): {gaps[:MAX_LISTED]}")
    if dates and dates[0] != spec.expected_start:
        errors.append(f"{label}: first observation {dates[0]} differs from {spec.expected_start}")
    if len(dates) < spec.min_observations:
        errors.append(
            f"{label}: {len(dates)} observations, expected at least {spec.min_observations}"
        )
    if missing:
        warnings.append(f"{label}: {len(missing)} blank observation(s), not imputed")
    coverage = {
        "observations": len(dates),
        "first_observation": str(dates[0]) if dates else None,
        "last_observation": str(dates[-1]) if dates else None,
        "missing_values": len(missing),
        "frequency": spec.frequency,
    }
    return _result(errors, warnings, coverage)


def _period_start(d: date, frequency: str) -> date:
    """Normalize a period-end (quarterly) or exact (daily) date to a comparable start."""
    if frequency == "quarterly":
        return date(d.year, 3 * ((d.month - 1) // 3) + 1, 1)
    return d


def validate_fed_package(content: bytes, package: FedPackage) -> ValidationResult:
    from capitallens.ingestion.fedpackage import FedPackageError, read_series

    try:
        found = read_series(
            content,
            package.data_member,
            [s.series_name for s in package.series],
            package.max_member_bytes,
        )
    except (FedPackageError, ET.ParseError) as exc:
        return _result([f"package unreadable: {exc}"], [], {})
    errors: list[str] = []
    warnings: list[str] = []
    coverage: dict = {}
    for spec in package.series:
        rows = found.get(spec.series_name)
        if rows is None:
            errors.append(f"series {spec.series_name!r} ({spec.id}) not found in package")
            continue
        r = validate_observations(rows, spec, spec.id)
        errors += r.errors
        warnings += r.warnings
        coverage[spec.id] = r.coverage
    return _result(errors, warnings, coverage)


# ----- DFAST -----
def _quarter_index(label: str) -> int | None:
    m = QUARTER_RE.match(label)
    return int(m.group(1)) * 4 + int(m.group(2)) - 1 if m else None


def validate_dfast_scenario(content: bytes, src: FileSource) -> ValidationResult:
    text, err = _decode(content)
    if err or text is None:
        return _result([err or "decode failed"], [], {})
    rows = list(csv.reader(io.StringIO(text)))
    errors: list[str] = []
    warnings: list[str] = []
    header = rows[0] if rows else []
    if src.expected_header and header != src.expected_header:
        added = [c for c in header if c not in src.expected_header]
        removed = [c for c in src.expected_header if c not in header]
        return _result([f"schema change: added={added} removed={removed}"], [], {})
    body = rows[1:]
    quarters: list[int] = []
    missing_by_col: Counter[str] = Counter()
    for line_no, row in enumerate(body, start=2):
        if len(row) != len(header):
            errors.append(f"line {line_no}: expected {len(header)} fields, got {len(row)}")
            continue
        if src.scenario_name and row[0] != src.scenario_name:
            errors.append(f"line {line_no}: scenario {row[0]!r} != {src.scenario_name!r}")
        q = _quarter_index(row[1])
        if q is None:
            errors.append(f"line {line_no}: invalid quarter label {row[1]!r}")
        else:
            quarters.append(q)
        for col, token in zip(header[2:], row[2:], strict=True):
            if token in MISSING_TOKENS:
                missing_by_col[col] += 1
            elif _to_float(token) is None:
                errors.append(f"line {line_no}: non-numeric {col}={token!r}")
    dupes = [q for q, n in Counter(quarters).items() if n > 1]
    if dupes:
        errors.append(f"duplicate quarters: {len(dupes)}")
    if quarters != sorted(quarters):
        errors.append("quarters not in ascending order")
    gaps = [(a, b) for a, b in zip(quarters, quarters[1:], strict=False) if b - a != 1]
    if gaps:
        errors.append(f"{len(gaps)} gap(s) in quarterly sequence")
    if len(body) < src.min_rows:
        errors.append(f"only {len(body)} rows, expected at least {src.min_rows}")
    if missing_by_col:
        warnings.append(f"blank cells, not imputed: {dict(missing_by_col)}")
    coverage = {
        "rows": len(body),
        "columns": len(header),
        "first_quarter": body[0][1] if body else None,
        "last_quarter": body[-1][1] if body else None,
        "missing_cells_by_column": dict(missing_by_col),
    }
    return _result(errors, warnings, coverage)


NINE_Q_REQUIRED = [
    "Risk-weighted assets",
    "Common equity tier 1 capital",
    "Common equity tier 1 capital ratio",
    "Loan losses, credit cards",
    "Loan loss rate, credit cards",
]


def validate_dfast_nine_quarter(content: bytes, src: FileSource) -> ValidationResult:
    text, err = _decode(content)
    if err or text is None:
        return _result([err or "decode failed"], [], {})
    rows = list(csv.reader(io.StringIO(text)))
    errors: list[str] = []
    expected_pq = [f"PQ{i}" for i in range(1, 10)]
    header_idx = next((i for i, r in enumerate(rows) if r[:1] == ["Item"]), None)
    if header_idx is None or rows[header_idx][1:10] != expected_pq:
        return _result(["no 'Item,PQ1..PQ9' header row found"], [], {})
    if len(rows) < src.min_rows:
        errors.append(f"only {len(rows)} lines, expected at least {src.min_rows}")
    found: dict[str, list[float]] = {}
    for row in rows[header_idx + 1 :]:
        if not row or row[0] not in NINE_Q_REQUIRED or row[0] in found:
            continue
        values = [_to_float(t) for t in row[1:10]]
        if any(v is None for v in values):
            errors.append(f"row {row[0]!r} has non-numeric or missing quarters: {row[1:10]}")
        else:
            found[row[0]] = [v for v in values if v is not None]
    for label in NINE_Q_REQUIRED:
        if label not in found and not any(label in e for e in errors):
            errors.append(f"required row not found: {label!r}")
    coverage = {
        "lines": len(rows),
        "quarters": expected_pq,
        "title": rows[0][0][:120] if rows and rows[0] else None,
        "scenario_line": rows[1][0] if len(rows) > 1 and rows[1] else None,
        "required_rows_found": sorted(found),
    }
    return _result(errors, [], coverage)


RESULTS_KEY = ("exercise_name", "dt_exercise_quarter", "id_rssd", "scenario_id")


def validate_dfast_results(content: bytes, src: FileSource) -> ValidationResult:
    text, err = _decode(content)
    if err or text is None:
        return _result([err or "decode failed"], [], {})
    rows = list(csv.reader(io.StringIO(text)))
    header = rows[0] if rows else []
    if src.expected_header and header != src.expected_header:
        added = [c for c in header if c not in src.expected_header]
        removed = [c for c in src.expected_header if c not in header]
        return _result([f"schema change: added={added} removed={removed}"], [], {})
    errors: list[str] = []
    warnings: list[str] = []
    idx = {c: header.index(c) for c in RESULTS_KEY}
    numeric_cols = [
        i
        for i, c in enumerate(header)
        if c.endswith(("_amt", "_rat", "_rate")) or c in ("scenario_id",)
    ]
    keys: list[tuple[str, ...]] = []
    missing_by_col: Counter[str] = Counter()
    exercises: set[str] = set()
    banks: set[str] = set()
    for line_no, row in enumerate(rows[1:], start=2):
        if len(row) != len(header):
            errors.append(f"line {line_no}: expected {len(header)} fields, got {len(row)}")
            continue
        keys.append(tuple(row[idx[k]] for k in RESULTS_KEY))
        exercises.add(row[idx["exercise_name"]])
        banks.add(row[idx["id_rssd"]])
        for i in numeric_cols:
            token = row[i]
            if token in MISSING_TOKENS:
                missing_by_col[header[i]] += 1
            elif _to_float(token) is None:
                errors.append(f"line {line_no}: non-numeric {header[i]}={token!r}")
    dupes = [k for k, n in Counter(keys).items() if n > 1]
    if dupes:
        errors.append(
            f"{len(dupes)} duplicate (exercise, quarter, rssd, scenario) keys, e.g. {dupes[:3]}"
        )
    if len(keys) < src.min_rows:
        errors.append(f"only {len(keys)} rows, expected at least {src.min_rows}")
    cc = [c for c in header if "credit_card" in c]
    if any(missing_by_col.get(c) for c in cc):
        warnings.append("blank credit card loss cells present")
    coverage = {
        "rows": len(keys),
        "columns": len(header),
        "exercises": len(exercises),
        "distinct_id_rssd": len(banks),
        "missing_cells_by_column": dict(missing_by_col),
    }
    return _result(errors, warnings, coverage)


def validate_pdf(content: bytes, src: FileSource) -> ValidationResult:
    errors: list[str] = []
    if not content.startswith(b"%PDF-"):
        errors.append("missing %PDF- signature")
    if b"%%EOF" not in content[-2048:]:
        errors.append("missing %%EOF trailer (truncated download?)")
    if len(content) < 1000:
        errors.append(f"suspiciously small PDF: {len(content)} bytes")
    return _result(errors, [], {"size_bytes": len(content)})


def validate_file_source(content: bytes, src: FileSource) -> ValidationResult:
    if src.kind == "pdf":
        return validate_pdf(content, src)
    if src.schema_kind == "dfast_scenario":
        return validate_dfast_scenario(content, src)
    if src.schema_kind == "dfast_nine_quarter":
        return validate_dfast_nine_quarter(content, src)
    if src.schema_kind == "dfast_results":
        return validate_dfast_results(content, src)
    text, err = _decode(content)
    return _result([err] if err else [], [], {"decoded": text is not None})
