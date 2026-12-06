import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))
from cl_app.inputs import build_path  # noqa: E402


def test_constant_ramp_and_custom_paths():
    assert build_path("constant", 3, 0, 8) == [8, 8, 8]
    assert build_path("ramp", 4, 4, 8) == [6.0, 8.0, 8.0, 8.0]
    assert build_path("ramp", 1, 4, 8) == [8.0]
    assert build_path("custom", 3, 0, 0, "5, 6; 7") == [5.0, 6.0, 7.0]


@pytest.mark.parametrize(
    "args",
    [
        ("custom", 3, 0, 0, "5, 6"),
        ("custom", 1, 0, 0, "-1"),
        ("bad", 2, 0, 1),
        ("constant", 0, 0, 1),
    ],
)
def test_invalid_paths_raise(args):
    with pytest.raises(ValueError):
        build_path(*args)
