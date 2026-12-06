"""Point-in-time dataset tests on synthetic data with fully known publication dates."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from capitallens.ingestion.realtime import RealtimeHistory
from capitallens.processing import pointintime as pit
from capitallens.processing import validation as val
from capitallens.processing.calendar import add_quarters, quarter_end, quarter_range
from tests import pit_sim as sim


def latest_target() -> pd.Series:
    """CORCCACBS as finally revised in the simulator (first value + REVISION)."""
    out = {}
    for q in quarter_range(sim.FIRST, sim.LAST):
        start = date(int(q[:4]), 3 * (int(q[-1]) - 1) + 1, 1)
        out[q] = sim.base_value("CORCCACBS", start) + sim.REVISION
    return pd.Series(out)


@pytest.fixture(scope="module")
def built():
    inputs = sim.make_inputs()
    df, avail = pit.build_point_in_time(inputs, latest_target())
    return inputs, df, avail


def row(df, q):
    return df[df["origin_quarter"] == q].iloc[0]


def qstart(q):
    return date(int(q[:4]), 3 * (int(q[-1]) - 1) + 1, 1)


# ----- origins and labels -----
def test_origin_date_is_publication_date_of_target_series(built):
    _, df, _ = built
    for q in ("2010Q2", "2012Q4"):
        assert row(df, q).origin_date.date() == sim.origin_date(q)
        assert row(df, q).origin_date.date() == quarter_end(q) + timedelta(days=50)


def test_target_is_next_quarter_with_first_release_and_label_date(built):
    _, df, _ = built
    r = row(df, "2011Q3")
    assert r.target_quarter == "2011Q4"
    assert r.target_first_release_date.date() == sim.origin_date("2011Q4")
    assert r.label_available_date == r.target_first_release_date
    assert r.target_first_release_value == pytest.approx(
        sim.base_value("CORCCACBS", qstart("2011Q4"))
    )  # first release, not the revised value
    assert r.target_latest_revised == pytest.approx(
        sim.base_value("CORCCACBS", qstart("2011Q4")) + sim.REVISION
    )


def test_last_origin_has_no_label_and_is_kept_as_forecast_row(built):
    _, df, _ = built
    last = df.iloc[-1]
    assert last.origin_quarter == sim.LAST and not last.has_label
    assert pd.isna(last.target_first_release_value) and pd.isna(last.label_available_date)
    assert df["has_label"].sum() == len(df) - 1


def test_validation_passes_on_clean_dataset(built):
    _, df, avail = built
    val.check_point_in_time(df, avail)
    src = pd.Series(
        {q: sim.base_value("CORCCACBS", qstart(q)) for q in quarter_range(sim.FIRST, sim.LAST)}
    )
    val.check_target_alignment(df, src, "target_first_release_value", "first-release target")
    val.check_target_alignment(df, latest_target(), "target_latest_revised", "latest target")


# ----- vintage selection: exact expected values -----
def test_snapshot_returns_first_value_before_revision_and_revised_after(built):
    inputs, _, _ = built
    h = inputs.histories["UNRATE"]
    p = date(2011, 1, 1)
    pub = date(2011, 1, 31) + timedelta(days=5)
    before = pit.snapshot_observations(h, "monthly", pub + timedelta(days=119))[0]
    after = pit.snapshot_observations(h, "monthly", pub + timedelta(days=120))[0]
    get = lambda df: df.loc[df["observation_date"] == pd.Timestamp(p), "value"].iloc[0]  # noqa: E731
    assert get(before) == pytest.approx(sim.base_value("UNRATE", p))
    assert get(after) == pytest.approx(sim.base_value("UNRATE", p) + sim.REVISION)
    published = pit.snapshot_observations(h, "monthly", pub - timedelta(days=1))[0]
    assert pd.Timestamp(p) not in set(published["observation_date"])  # not yet published


def test_features_use_first_values_for_latest_quarter_and_revised_history(built):
    _, df, _ = built
    q = "2012Q3"
    prev = add_quarters(q, -1)
    months = lambda qq: [date(qstart(qq).year, qstart(qq).month + k, 1) for k in range(3)]  # noqa: E731
    cur_mean = sum(sim.base_value("UNRATE", m) for m in months(q)) / 3  # first release: unrevised
    prev_mean = sum(sim.base_value("UNRATE", m) + sim.REVISION for m in months(prev)) / 3  # revised
    r = row(df, q)
    assert r.unemployment_rate == pytest.approx(cur_mean)
    assert r.unemployment_change_1q == pytest.approx(cur_mean - prev_mean)
    # the retrospective (fully revised) value would differ by exactly the revision
    assert cur_mean + sim.REVISION != pytest.approx(r.unemployment_rate)


def known_value(series: str, period: date, as_of: date) -> float | None:
    """Independent statement of the simulator's rule: first value at publication, revised later."""
    pub = sim.period_end_of(series, period) + timedelta(days=sim.LAG[series])
    if as_of < pub:
        return None
    revised = as_of >= pub + timedelta(days=sim.REVISION_AFTER_DAYS) and series != "DPRIME"
    return sim.base_value(series, period) + (sim.REVISION if revised else 0.0)


def test_charge_off_features_use_values_known_at_origin(built):
    _, df, _ = built
    q = "2012Q3"
    r = row(df, q)
    asof = r.origin_date.date()
    vals = [known_value("CORCCACBS", qstart(add_quarters(q, -k)), asof) for k in range(4)]
    assert r.nco_rate == pytest.approx(vals[0])
    assert r.nco_change_1q == pytest.approx(vals[0] - vals[1])
    assert r.nco_mean_4q == pytest.approx(sum(vals) / 4)
    # the simulator's timing really does mix first releases and revised values here
    revised_flags = [
        v - sim.base_value("CORCCACBS", qstart(add_quarters(q, -k))) > 0.1
        for k, v in enumerate(vals)
    ]
    assert revised_flags == [False, False, True, True]


def test_prime_rate_is_available_and_unrevised(built):
    _, df, avail = built
    r = row(df, "2012Q3")
    assert r.prime_rate == pytest.approx(
        pd.Series(
            [sim.base_value("DPRIME", d.date()) for d in pd.bdate_range("2012-04-01", "2012-09-28")]
        ).mean(),
        abs=0.05,
    )
    assert (avail[avail["series_id"] == "DPRIME"]["quarter_status_at_origin"] == "complete").all()


def test_every_vintage_used_is_not_newer_than_the_origin(built):
    _, df, avail = built
    assert (df["max_vintage_date_used"] <= df["origin_date"]).all()
    assert (avail["latest_vintage_used"] <= avail["origin_date"]).all()


def test_features_not_yet_published_at_origin_are_missing_not_filled():
    """If a series is published after the origin its feature is missing, never back-filled."""
    inputs = sim.make_inputs()
    late = sim.make_history("GDPC1")
    delay = timedelta(days=45)  # GDP now arrives 74 days after quarter end, after the origin
    late = RealtimeHistory(
        **{
            **late.__dict__,
            "rows": [(p, v, s + delay, e + delay if e else None) for p, v, s, e in late.rows],
        }
    )
    inputs.histories["GDPC1"] = late
    df, avail = pit.build_point_in_time(inputs, latest_target())
    r = row(df, "2012Q3")
    assert pd.isna(r.real_gdp_growth) and pd.isna(r.real_gdp_growth_mean_4q)
    g = avail[(avail["origin_quarter"] == "2012Q3") & (avail["series_id"] == "GDPC1")].iloc[0]
    assert g.quarter_status_at_origin == "absent"
    val.check_point_in_time(df, avail)  # still a valid (just incomplete) dataset


# ----- history that starts mid-sample: no fabricated vintages -----
def test_origins_begin_only_where_real_release_dates_exist():
    inputs = sim.make_inputs()
    cutoff = date(2010, 6, 30)  # ALFRED's "first vintage" for the target comes later
    for sid in ("CORCCACBS", "DRCCLACBS"):
        h = inputs.histories[sid]
        rows = [(p, v, max(s, cutoff) if s < cutoff else s, e) for p, v, s, e in h.rows]
        inputs.histories[sid] = RealtimeHistory(
            **{**h.__dict__, "rows": rows, "first_vintage": cutoff}
        )
    origins = pit.forecast_origins(inputs)
    assert origins["origin_quarter"].iloc[0] > "2010Q1"
    assert (origins["origin_date"] > pd.Timestamp(cutoff)).all()
    for q in ("2009Q1", "2009Q4", "2010Q1"):
        assert q not in set(origins["origin_quarter"])  # backfilled quarters are not origins


# ----- training-label availability -----
def test_training_rows_are_limited_to_labels_already_published(built):
    _, df, _ = built
    origin = "2013Q2"
    rows = val.usable_training_rows(df, origin)
    odate = row(df, origin).origin_date
    assert (rows["label_available_date"] <= odate).all()
    assert rows["origin_quarter"].max() == "2013Q1"  # its label (2013Q2) is published at the origin
    assert origin not in set(rows["origin_quarter"])  # the row being forecast is excluded
    val.check_training_label_availability(df, origin, "2013Q1")
    with pytest.raises(val.ValidationError):
        val.check_training_label_availability(df, origin, origin)  # label not yet published


# ----- NEGATIVE TESTS: future information must be rejected -----
def test_rejects_vintage_newer_than_origin(built):
    _, df, avail = built
    bad = df.copy()
    i = bad.index[10]
    bad.loc[i, "max_vintage_date_used"] = bad.loc[i, "origin_date"] + timedelta(days=1)
    with pytest.raises(val.ValidationError, match="newer than origin"):
        val.check_point_in_time(bad, avail)


def test_rejects_availability_row_from_the_future(built):
    _, df, avail = built
    bad = avail.copy()
    bad.loc[bad.index[5], "latest_vintage_used"] = bad.loc[bad.index[5], "origin_date"] + timedelta(
        days=30
    )
    with pytest.raises(val.ValidationError, match="newer than origin"):
        val.check_point_in_time(df, bad)


def test_rejects_label_published_before_origin(built):
    _, df, avail = built
    bad = df.copy()
    i = bad.index[3]
    bad.loc[i, "label_available_date"] = bad.loc[i, "origin_date"] - timedelta(days=1)
    with pytest.raises(val.ValidationError, match="not after origin"):
        val.check_point_in_time(bad, avail)


def test_rejects_origin_before_the_quarter_ended(built):
    _, df, avail = built
    bad = df.copy()
    i = bad.index[4]
    bad.loc[i, "origin_date"] = pd.Timestamp(quarter_end(bad.loc[i, "origin_quarter"]))
    with pytest.raises(val.ValidationError, match="not after quarter end"):
        val.check_point_in_time(bad, avail)


def test_rejects_target_that_is_not_next_quarter(built):
    _, df, avail = built
    bad = df.copy()
    bad.loc[bad.index[2], "target_quarter"] = bad.loc[bad.index[2], "origin_quarter"]
    with pytest.raises(val.ValidationError, match="not the next quarter"):
        val.check_point_in_time(bad, avail)


def test_injected_future_revision_does_not_leak_into_features():
    """A value published in 2030 must not influence any 2010-2014 origin."""
    clean_inputs = sim.make_inputs()
    leaky_inputs = sim.make_inputs()
    leaky_inputs.histories["UNRATE"] = sim.make_history("UNRATE", extra_revision_value=99.0)
    clean, _ = pit.build_point_in_time(clean_inputs, latest_target())
    leaky, avail = pit.build_point_in_time(leaky_inputs, latest_target())
    pd.testing.assert_frame_equal(clean, leaky)
    assert (avail["latest_vintage_used"] < pd.Timestamp("2030-01-01")).all()


def test_pipeline_check_catches_a_snapshot_taken_after_the_origin(monkeypatch):
    """If the builder accidentally used a later as-of date, validation must refuse the data."""
    original = pit.snapshot_panel

    def shifted(inputs, as_of, last_quarter):
        return original(inputs, as_of + timedelta(days=200), last_quarter)

    monkeypatch.setattr(pit, "snapshot_panel", shifted)
    df, avail = pit.build_point_in_time(sim.make_inputs(), latest_target())
    with pytest.raises(val.ValidationError, match="newer than origin"):
        val.check_point_in_time(df, avail)


def test_ambiguous_overlapping_vintages_are_rejected_not_silently_resolved():
    """Two rows valid on the same day for one period would make the 'known value' ambiguous."""
    inputs = sim.make_inputs()
    h = inputs.histories["UNRATE"]
    p0 = h.rows[0][0]
    rows = [*h.rows, (p0, "77.0000", date(2010, 1, 1), None)]  # overlaps the open interval
    inputs.histories["UNRATE"] = RealtimeHistory(**{**h.__dict__, "rows": rows})
    with pytest.raises(ValueError, match="duplicate observation dates"):
        pit.build_point_in_time(inputs, latest_target())
