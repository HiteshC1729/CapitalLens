"""Turn Stress Lab widget values into the rate paths the engine accepts.

This only describes user INPUTS (which annualized rate applies in which quarter). All loss and
capital arithmetic happens in ``capitallens.stress``.
"""

from __future__ import annotations


def build_path(
    shape: str, horizon: int, start: float, peak: float, custom: str = ""
) -> list[float]:
    """Annualized charge-off rates (%) for each quarter of the horizon.

    * constant: ``peak`` in every quarter
    * ramp:     linear from ``start`` to ``peak`` over the first half, then held at ``peak``
    * custom:   comma-separated values; must have exactly ``horizon`` entries
    """
    if horizon < 1:
        raise ValueError("horizon must be at least one quarter")
    if shape == "constant":
        return [round(peak, 4)] * horizon
    if shape == "ramp":
        rise = max(1, (horizon + 1) // 2)
        path = [start + (peak - start) * (i + 1) / rise for i in range(rise)]
        return [round(x, 4) for x in path + [peak] * (horizon - rise)]
    if shape == "custom":
        values = [float(x) for x in custom.replace(";", ",").split(",") if x.strip()]
        if len(values) != horizon:
            raise ValueError(f"enter exactly {horizon} comma-separated rates (got {len(values)})")
        if any(v < 0 or v > 100 for v in values):
            raise ValueError("rates must be between 0 and 100 percent")
        return values
    raise ValueError(f"unknown path shape {shape!r}")
