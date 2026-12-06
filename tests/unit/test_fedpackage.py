from __future__ import annotations

import io
import zipfile
from datetime import date

import pytest

from capitallens.config.sources import FedPackage, FedSeries
from capitallens.ingestion import validators as v
from capitallens.ingestion.fedpackage import FedPackageError, read_series
from tests.synthetic import daily_obs, quarterly_obs, sdmx_package

MEMBER = "TEST_data.xml"
LIMIT = 10_000_000


def spec(sid="Q", name="Q.SERIES", freq="quarterly", start="2021-03-31", n=5) -> FedSeries:
    return FedSeries(
        id=sid, series_name=name, title=sid, publisher="Fed", frequency=freq,  # type: ignore[arg-type]
        units="u", seasonal_adjustment="SA", expected_start=date.fromisoformat(start),
        min_observations=n,
    )  # fmt: skip


def package(*series: FedSeries) -> FedPackage:
    return FedPackage(
        id="pkg", url="https://www.federalreserve.gov/x.zip", description="d",  # type: ignore[arg-type]
        data_member=MEMBER, series=list(series),
    )  # fmt: skip


QOBS = quarterly_obs("2021Q1", "2022Q4", lambda i: 3.0 + 0.1 * i)  # 8 quarters


# ----- parser -----
def test_reads_only_requested_series_and_keeps_text_values():
    z = sdmx_package({"A": [("2021-03-31", "1.50")], "B": [("2021-03-31", "9.99")]})
    out = read_series(z, MEMBER, ["A"], LIMIT)
    assert out == {"A": [("2021-03-31", "1.50")]}


def test_missing_sentinel_is_a_blank_never_a_number():
    z = sdmx_package({"A": [("2024-07-03", "8.50"), ("2024-07-04", None), ("2024-07-05", "8.50")]})
    rows = read_series(z, MEMBER, ["A"], LIMIT)["A"]
    assert rows[1] == ("2024-07-04", None)
    assert all(val != "-9999" for _, val in rows)


def test_non_normal_status_is_blank_even_with_a_plausible_value():
    xml = (
        '<m xmlns:f="urn:f"><f:Series SERIES_NAME="A">'
        '<f:Obs OBS_STATUS="NA" OBS_VALUE="5.00" TIME_PERIOD="2024-01-01"/>'
        '<f:Obs OBS_VALUE="5.00" TIME_PERIOD="2024-01-02"/></f:Series></m>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(MEMBER, xml)
    rows = read_series(buf.getvalue(), MEMBER, ["A"], LIMIT)["A"]
    assert rows == [("2024-01-01", None), ("2024-01-02", None)]  # status absent -> not "A" -> blank


def test_wanted_series_not_in_package_is_absent_not_empty():
    assert read_series(sdmx_package({"A": []}), MEMBER, ["ZZZ"], LIMIT) == {}


def test_rejects_non_zip_missing_member_and_oversize():
    with pytest.raises(FedPackageError, match="not a zip"):
        read_series(b"<html>blocked</html>", MEMBER, ["A"], LIMIT)
    with pytest.raises(FedPackageError, match="expected one member"):
        read_series(sdmx_package({"A": []}), "OTHER.xml", ["A"], LIMIT)
    with pytest.raises(FedPackageError, match="too large"):
        read_series(sdmx_package({"A": [("2021-03-31", "1")]}), MEMBER, ["A"], 10)


def test_rejects_xml_entities_and_doctype():
    evil = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "boom">]><m><S SERIES_NAME="A"/></m>'
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(MEMBER, evil)
    with pytest.raises(FedPackageError, match="entities or a DOCTYPE"):
        read_series(buf.getvalue(), MEMBER, ["A"], LIMIT)


def test_duplicate_series_rejected():
    xml = (
        '<m><Series SERIES_NAME="A"><Obs TIME_PERIOD="2021-03-31" OBS_STATUS="A" OBS_VALUE="1"/>'
        '</Series><Series SERIES_NAME="A"/></m>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(MEMBER, xml)
    with pytest.raises(FedPackageError, match="twice"):
        read_series(buf.getvalue(), MEMBER, ["A"], LIMIT)


# ----- package validation -----
def test_valid_package_passes_and_reports_coverage():
    res = v.validate_fed_package(sdmx_package({"Q.SERIES": QOBS}), package(spec()))
    assert res.passed, res.errors
    c = res.coverage["Q"]
    assert c["observations"] == 8 and c["first_observation"] == "2021-03-31"
    assert c["last_observation"] == "2022-12-31" and c["missing_values"] == 0


def test_blank_quarter_is_reported_not_filled():
    obs = list(QOBS)
    obs[3] = (obs[3][0], None)
    res = v.validate_fed_package(sdmx_package({"Q.SERIES": obs}), package(spec()))
    assert res.passed and res.coverage["Q"]["missing_values"] == 1
    assert any("not imputed" in w for w in res.warnings)


def test_missing_series_is_an_error():
    res = v.validate_fed_package(sdmx_package({"OTHER": QOBS}), package(spec()))
    assert not res.passed and "not found in package" in res.errors[0]


def test_gap_duplicate_unsorted_wrong_start_and_too_few_are_errors():
    gap = [o for i, o in enumerate(QOBS) if i != 3]
    assert any(
        "missing periods" in e
        for e in v.validate_fed_package(sdmx_package({"Q.SERIES": gap}), package(spec())).errors
    )
    dup = QOBS + [QOBS[-1]]
    assert any(
        "duplicate" in e
        for e in v.validate_fed_package(sdmx_package({"Q.SERIES": dup}), package(spec())).errors
    )
    rev = list(reversed(QOBS))
    assert any(
        "ascending" in e
        for e in v.validate_fed_package(sdmx_package({"Q.SERIES": rev}), package(spec())).errors
    )
    assert any(
        "differs from" in e
        for e in v.validate_fed_package(
            sdmx_package({"Q.SERIES": QOBS}), package(spec(start="2020-03-31"))
        ).errors
    )
    assert any(
        "expected at least" in e
        for e in v.validate_fed_package(
            sdmx_package({"Q.SERIES": QOBS}), package(spec(n=50))
        ).errors
    )


def test_non_numeric_value_and_bad_date_are_errors():
    bad = [*QOBS[:2], ("2021-09-30", "abc"), *QOBS[3:]]
    res = v.validate_fed_package(sdmx_package({"Q.SERIES": bad}), package(spec()))
    assert not res.passed and any("non-numeric" in e for e in res.errors)
    worse = [*QOBS[:2], ("not-a-date", "1.0"), *QOBS[3:]]
    assert any(
        "invalid date" in e
        for e in v.validate_fed_package(sdmx_package({"Q.SERIES": worse}), package(spec())).errors
    )


def test_html_page_instead_of_zip_is_rejected():
    res = v.validate_fed_package(b"<!DOCTYPE html><html>blocked</html>", package(spec()))
    assert not res.passed and "package unreadable" in res.errors[0]


def test_daily_series_gap_threshold_and_blanks():
    d = daily_obs(date(2024, 1, 1), date(2024, 3, 29), lambda d: 8.5, blanks={date(2024, 1, 15)})
    s = spec("D", "D.SERIES", "daily", start="2024-01-01", n=10)
    res = v.validate_fed_package(sdmx_package({"D.SERIES": d}), package(s))
    assert res.passed and res.coverage["D"]["missing_values"] == 1
    far = daily_obs(date(2024, 1, 1), date(2024, 1, 5), lambda d: 8.5) + daily_obs(
        date(2024, 3, 1), date(2024, 3, 5), lambda d: 8.5
    )
    res2 = v.validate_fed_package(
        sdmx_package({"D.SERIES": far}),
        package(spec("D", "D.SERIES", "daily", start="2024-01-01", n=5)),
    )
    assert not res2.passed and any("missing periods" in e for e in res2.errors)
