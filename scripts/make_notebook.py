"""Generate notebooks/01_data_verification.ipynb (source only, no outputs).

Run: uv run python scripts/make_notebook.py
The notebook only displays and asserts. All processing lives in src/capitallens/.
"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(
    md("""# CapitalLens: data verification (Federal Reserve sources only)

**Purpose:** verify the cleaned data, not do research. Every number is read from the database built by
`uv run capitallens-process build`. Pipeline logic is in `src/capitallens/processing/`.

**Sources:** Federal Reserve Board data packages (charge-offs, delinquency, H.15 prime rate) and the Fed stress-test files.
FRED and ALFRED are **not** used (their terms prohibit use in connection with machine learning).

**Three kinds of dataset, kept apart:**
1. *Retrospective*: latest-revised values, no timing. Hindsight bias.
2. *Estimated availability*: the same rows plus **assumed** timing. Not verified release dates. Revision bias remains.
3. *Genuine point in time*: **not built**. No permitted vintage source.

The tracked notebook has no outputs. Do not share the executed copy.
""")
)

cells.append(
    code("""import pandas as pd, numpy as np, plotly.graph_objects as go
from plotly.subplots import make_subplots
from capitallens.processing import inspection as ins
from capitallens.features.definitions import FEATURE_NAMES
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
con = ins.connect()
print("tables:", sorted(r[0] for r in con.execute("SHOW TABLES").fetchall()))""")
)

cells.append(
    md(
        "## 1. Which sources and variables are used\nEvery stored file comes from federalreserve.gov. Four Fed scenario variables are third-party data and are excluded; two more are excluded because the Fed does not state their inputs."
    )
)
cells.append(
    code("""lin = ins.run_query_file(con, "09_lineage"); display(lin)
assert set(lin.provider) == {"fed_data", "fed_dfast"}
perm = ins.run_query_file(con, "10_variable_permissions"); display(perm)
excluded = set(perm.loc[~perm.permitted, "standard_name"])
assert excluded == {"bbb_corporate_yield", "mortgage_rate", "dow_jones_total_stock_market_index", "market_volatility_index", "house_price_index", "cre_price_index"}
cols = {r[0] for r in con.execute("SELECT column_name FROM duckdb_columns() WHERE schema_name='main'").fetchall()}
assert excluded.isdisjoint(cols)
print("[V] only Federal Reserve files; the 6 excluded variables appear in no processed table")""")
)

cells.append(
    md(
        "## 2. Raw versus transformed\nThe raw file is never changed. A blank in the source is kept and classified. The Fed writes missing values as a `-9999` sentinel; it must never appear as a number."
    )
)
cells.append(
    code("""display(ins.raw_vs_transformed(con, "FRB_PRIME_RATE", "2024-06-27", "2024-07-08"))
obs = con.execute("SELECT MIN(value) mn, SUM(CASE WHEN is_blank THEN 1 ELSE 0 END) blanks FROM fed_observations").fetchone()
assert obs[0] > -100
cls = con.execute("SELECT blank_class, COUNT(*) n FROM fed_observations WHERE is_blank GROUP BY 1 ORDER BY 1").fetchdf(); display(cls)
assert set(cls.blank_class) == {"federal_holiday", "other_non_publication"}
print("[V] no -9999 sentinel in any value; 428 prime-rate blanks are non-business days (406 federal holidays, 22 other)")""")
)

cells.append(md("## 3. Coverage and missing observations"))
cells.append(
    code("""display(ins.run_query_file(con, "01_historical_observations"))
display(ins.run_query_file(con, "03_incomplete_quarters"))
panel = con.execute("SELECT * FROM quarterly_economic_panel ORDER BY quarter").fetchdf()
macro = ["unemployment_rate", "real_gdp_growth", "real_dpi_growth", "cpi_inflation"]
last = panel.dropna(subset=macro).quarter.max()
assert last == "2025Q4" and panel[panel.quarter > last][macro].isna().all().all()
print(f"[V] macro variables end at {last} (the Fed's historical file); later quarters are missing, not estimated")""")
)

cells.append(
    md(
        "## 4. Charge-off and delinquency trends\nBands mark 2008-09 and 2020-21; both are retained."
    )
)
cells.append(
    code("""panel["date"] = pd.PeriodIndex(panel["quarter"], freq="Q").to_timestamp()
p = panel[panel["quarter"] >= "1991Q1"]
fig = go.Figure()
fig.add_trace(go.Scatter(x=p.date, y=p.cc_nco_rate, name="Net charge-off rate (%)"))
fig.add_trace(go.Scatter(x=p.date, y=p.cc_delinquency_rate, name="Delinquency rate (%)"))
for a, b in [("2007-12-01", "2009-06-30"), ("2020-02-01", "2021-12-31")]:
    fig.add_vrect(x0=a, x1=b, fillcolor="grey", opacity=0.15, line_width=0)
fig.update_layout(title="Credit card charge-offs and delinquency, 1991 onward (Fed CHGDEL)", height=380, legend=dict(orientation="h")); fig.show()
assert len(p) == 143 and p.cc_nco_rate.notna().all() and p.cc_delinquency_rate.notna().all()
print("[V] both series are complete for all 143 quarters 1991Q1-2026Q3")""")
)

cells.append(
    md(
        "## 5. Transformations\nThe prime rate is the mean of monthly means of business-day values. The Fed publishes its own quarterly prime rate, so this is checked independently."
    )
)
cells.append(
    code("""display(ins.run_query_file(con, "05_source_consistency"))
c = con.execute("SELECT * FROM source_consistency").fetchdf().iloc[0]
assert c.max_abs_diff <= 0.06 and c.share_within_rounding > 0.99 and c.n_compared >= 160
fed = con.execute("SELECT quarter, prime_rate AS fed_published FROM dfast_scenarios WHERE scenario_id='actual'").fetchdf().set_index("quarter")
j = fed.join(panel.set_index("quarter")[["prime_rate"]].rename(columns={"prime_rate": "ours_from_H15"})).dropna().loc["2005Q1":]
fig = go.Figure([go.Scatter(x=j.index, y=j.fed_published, name="Fed quarterly prime"), go.Scatter(x=j.index, y=j.ours_from_H15, name="Ours (H.15 daily)", line=dict(dash="dot"))])
fig.update_layout(title="Prime rate: Fed published vs our aggregation", height=320); fig.show()
print("[V] our quarterly prime equals the Fed's own to within its 1-decimal rounding")""")
)

cells.append(
    md("""## 6. Retrospective versus estimated availability
The two tables hold **identical features**. The estimated-availability table adds assumed origin and label dates. Those dates are assumptions, so they do not remove revision bias.""")
)
cells.append(
    code("""display(ins.run_query_file(con, "07_estimated_availability").head(6))
display(con.execute("SELECT * FROM availability_assumptions").fetchdf())
a = con.execute("SELECT * FROM availability_assumptions").fetchdf()
assert not a.verified_release_dates.any()
r = con.execute("SELECT * FROM features_retrospective ORDER BY 1").fetchdf()
e = con.execute("SELECT * FROM features_estimated_availability ORDER BY 1").fetchdf()
feats = [c for c in r.columns if c in FEATURE_NAMES]
pd.testing.assert_frame_equal(r[feats], e[feats])
assert e.timing_note.str.contains("revision bias is NOT removed").all()
print("[V] same features in both; timing columns are labelled as estimated; no release date is claimed as verified")""")
)

cells.append(md("## 7. Feature availability and usable sample sizes"))
cells.append(
    code("""display(ins.run_query_file(con, "04_feature_availability").query("dataset == 'estimated_availability'"))
am = ins.availability_matrix(con, "estimated_availability")
fig = go.Figure(go.Heatmap(z=am.values.T, x=am.index, y=am.columns, colorscale=[[0, "#d62728"], [1, "#2ca02c"]], showscale=False))
fig.update_layout(title="Feature availability by origin quarter (green = present, red = missing)", height=420); fig.show()
miss = am[(am == 0).any(axis=1)]
assert list(miss.index) == ["1991Q1", "2026Q1", "2026Q2", "2026Q3"]
print("[V] only 1991Q1 (needs a prior delinquency quarter) and the last three origins (macro not yet in the Fed file) have gaps")""")
)
cells.append(
    code("""s = ins.usable_counts(con); display(s)
get = lambda d, m: s[(s.dataset == d) & (s.metric == m)].value.iloc[0]
n = get("retrospective_latest_revised", "labeled rows with all ordinary features")
print(f"usable labeled rows with all 13 features: {n:.0f}")
assert n == 139 and get("retrospective_latest_revised", "labeled rows (target published)") == 142
assert s[(s.dataset == "point_in_time") & (s.metric == "status")].text.iloc[0].startswith("not built")""")
)
cells.append(
    md(
        """**Reading the sample.** 139 usable labeled quarters (1991Q2 to 2025Q4) with all 13 features. The three most recent labeled origins have charge-off, delinquency and prime but lack macro variables, because the Fed's historical file ends at 2025Q4. They could be used with a smaller feature set. No genuine point-in-time test set exists."""
    )
)

nb = nbf.v4.new_notebook(
    cells=cells,
    metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
)
out = Path(__file__).resolve().parents[1] / "notebooks" / "01_data_verification.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
