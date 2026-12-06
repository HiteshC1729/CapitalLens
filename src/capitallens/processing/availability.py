"""Estimated publication timing for the "estimated availability" dataset.

THESE ARE ASSUMPTIONS, NOT VERIFIED RELEASE DATES. No permitted source of historical release
dates is connected. The assumed lags only decide when a forecast origin and a training label
are *treated as* available, so that back-tests do not train on a label that could not yet
exist. They do not remove revision bias: all values are latest-revised.

Each assumption states its basis. ``verified_release_dates`` is False for every row because no
historical release calendar was checked.
"""

from __future__ import annotations

import pandas as pd

# The Fed's "About this release" page for CHGDEL says: "Data for each calendar quarter become
# available approximately sixty days after the end of the quarter." (read 2026-12-06)
ORIGIN_OFFSET_DAYS = 60

ASSUMPTIONS = [
    # (source, assumed lag in days after period end, basis)
    ("FRB_CC_CHARGEOFF_RATE", 60,
     "Fed CHGDEL 'About this release': available approximately sixty days after quarter end"),
    ("FRB_CC_DELINQUENCY_RATE", 60,
     "Fed CHGDEL 'About this release': published together with charge-offs"),
    ("FRB_PRIME_RATE", 2,
     "H.15 is a daily release; assumed a few days after the quarter's last business day"),
    ("DFAST:unemployment_rate", 35,
     "assumed from the typical monthly BLS release schedule plus margin; not verified"),
    ("DFAST:cpi_inflation", 35,
     "assumed from the typical monthly BLS release schedule plus margin; not verified"),
    ("DFAST:real_gdp_growth", 60,
     "assumed: BEA advance, second and third estimates complete about 90 days; first estimate "
     "about 30 days; 60 used as a mid-point; not verified"),
    ("DFAST:real_dpi_growth", 60,
     "assumed: BEA personal income follows GDP timing; not verified"),
]  # fmt: skip


def assumptions_table() -> pd.DataFrame:
    df = pd.DataFrame(ASSUMPTIONS, columns=["source", "assumed_lag_days", "basis"])
    df["verified_release_dates"] = False
    df["fits_before_origin_offset"] = df["assumed_lag_days"] <= ORIGIN_OFFSET_DAYS
    return df
