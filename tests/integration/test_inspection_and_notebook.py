from __future__ import annotations

import json
from pathlib import Path

import pytest

from capitallens.config.settings import Settings
from capitallens.features.definitions import FEATURE_NAMES
from capitallens.processing import inspection as ins
from capitallens.processing.storage import DB_NAME

REPO = Path(__file__).resolve().parents[2]


def test_tracked_notebooks_carry_no_outputs():
    """Executed notebooks embed data values. Only the output-free source may be tracked."""
    for path in (REPO / "notebooks").glob("*.ipynb"):
        nb = json.loads(path.read_text())
        outputs = [c for c in nb["cells"] if c["cell_type"] == "code" and c.get("outputs")]
        assert not outputs, f"{path.name} has outputs; keep executed copies under reports/"
        assert all(
            c.get("execution_count") is None for c in nb["cells"] if c["cell_type"] == "code"
        )


def test_notebook_contains_no_pipeline_logic_and_no_restricted_source_names():
    nb = json.loads((REPO / "notebooks" / "01_data_verification.ipynb").read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "capitallens.processing import inspection" in code
    for forbidden in ("aggregate_quarterly", "annualized_growth", "values_as_of", "pd.read_csv"):
        assert forbidden not in code
    assert "FRED" not in code and "ALFRED" not in code


needs_db = pytest.mark.skipif(
    not (Settings().processed_dir / DB_NAME).exists(), reason="run capitallens-process build"
)


@needs_db
@pytest.mark.realdata
def test_inspection_helpers_return_expected_shapes():
    con = ins.connect()
    r = ins.raw_vs_transformed(con, "FRB_PRIME_RATE", "2024-06-27", "2024-07-08")
    assert r["is_blank"].sum() == 1 and (r["blank_class"] == "federal_holiday").sum() == 1
    am = ins.availability_matrix(con, "estimated_availability")
    assert (
        list(am.columns) == FEATURE_NAMES
        and am.shape == (143, 13)
        and set(am.stack().unique()) <= {0, 1}
    )
    assert set(ins.usable_counts(con)["dataset"]) >= {
        "estimated_availability",
        "retrospective_latest_revised",
    }
    with pytest.raises(ValueError):
        ins.availability_matrix(con, "point_in_time")  # not built: no permitted vintage source
