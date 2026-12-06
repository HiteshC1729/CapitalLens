from __future__ import annotations

from datetime import date

from capitallens.ingestion import vintages


def test_rows_as_of_and_values_as_of_agree_and_exclude_future_rows():
    rows = [
        (date(2023, 1, 1), "1.0", date(2023, 4, 27), date(2023, 5, 24)),
        (date(2023, 1, 1), "2.0", date(2023, 5, 25), None),
        (date(2023, 1, 1), "9.9", date(2099, 1, 1), None),  # a future row can never be selected
    ]
    used = vintages.rows_as_of(rows, date(2024, 1, 1))
    assert used == [rows[1]]
    assert max(r[2] for r in used) <= date(2024, 1, 1)
    assert {p: v for p, v, _s, _e in used} == vintages.values_as_of(rows, date(2024, 1, 1))


def test_values_as_of_uses_inclusive_intervals():
    rows = [
        (date(2023, 1, 1), "1.0", date(2023, 4, 27), date(2023, 5, 24)),
        (date(2023, 1, 1), "2.0", date(2023, 5, 25), None),
        (date(2023, 4, 1), "3.0", date(2023, 7, 27), None),
    ]
    assert vintages.values_as_of(rows, date(2023, 4, 26)) == {}
    assert vintages.values_as_of(rows, date(2023, 4, 27)) == {date(2023, 1, 1): "1.0"}
    assert vintages.values_as_of(rows, date(2023, 5, 24)) == {date(2023, 1, 1): "1.0"}
    assert vintages.values_as_of(rows, date(2023, 5, 25)) == {date(2023, 1, 1): "2.0"}
    assert vintages.values_as_of(rows, date(2024, 1, 1)) == {
        date(2023, 1, 1): "2.0",
        date(2023, 4, 1): "3.0",
    }
