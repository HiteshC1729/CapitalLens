# Data Sources

Labels: **[V]** verified by inspecting the file or page. **[L]** legal interpretation, not verified, **not legal advice**. **[U]** not verified.

> **Current state:** CapitalLens uses **Federal Reserve Board publications only**. FRED, ALFRED, BLS, BEA, the Philadelphia Fed, the New York Fed and FFIEC are not data sources. The FRED/ALFRED-derived files that were once kept under `data/_restricted/` have been **permanently deleted** (confirmed in Phase 4/5). That directory no longer exists [V].

## 1. Current sources
| Source id | What | URL | Coverage |
|---|---|---|---|
| `fed_chgdel` | Charge-Off and Delinquency Rates on Loans and Leases at Commercial Banks (SDMX zip). Series used: credit card charge-off rate `STFBQCCC%STFBAILCC_MA.Q` and delinquency rate `STFBQDCC%STFBAILCC_XEOP_MA.Q` (all commercial banks, SA) | `https://www.federalreserve.gov/releases/chargeoff/data/FRB_CHGDEL_xml.zip` | charge-offs 1985Q1–2026Q3; delinquency 1991Q1–2026Q3 |
| `fed_h15` | H.15 Selected Interest Rates (SDMX zip). Series used: bank prime loan rate `RIFSPBLP_N.B` | `https://www.federalreserve.gov/releases/h15/data/FRB_H15_xml.zip` | 1955–2026 (business days) |
| 12 DFAST files | 2026 stress-test historical macro file, baseline and severely adverse scenarios, nine-quarter paths, published results, dictionaries and methodology PDFs | see `configs/sources.toml` | history 1976Q1–2025Q4; scenarios 2026Q1–2029Q1 |

- **Download records:** every file is downloaded from `www.federalreserve.gov` and recorded in `data/manifests/` (URL, retrieval time, SHA-256).
- **Raw files:** kept unmodified under `data/raw/`, which is gitignored.
- **Missing values:** the Fed writes a missing observation as `OBS_STATUS="ND"` with value `-9999`. The parser keys on the status, so the sentinel can never become a number [V, tested].
- **Macro coverage:** the Fed historical file ends at 2025Q4 and has a single vintage, so there is no revision history.

## 2. Usage terms and attribution
These are the official statements as published. Applying them to this project is a legal question [L]. This document does not claim legal clearance.

| Publisher | Official statement | Checked |
|---|---|---|
| Federal Reserve Board | "Unless otherwise indicated, information on Board's website is in the public domain and may be copied and distributed without permission. Please cite to the Board as the source of the information." Material "associated with a non-Board [source] (such as materials with a copyright or trademark)" needs permission "from the non-Board source". ([disclaimer](https://www.federalreserve.gov/disclaimer.htm)) | [V] 2026-12-06 |
| Bureau of Economic Analysis | "Unless stated otherwise, the information posted on this web site is in the public domain and may be used or reproduced without specific permission. A citation such as 'Source: U.S. Bureau of Economic Analysis' would be appreciated." ([FAQ 147](https://www.bea.gov/help/faq/147)) | [V] 2026-12-06 |
| Bureau of Labor Statistics | BLS publications are generally in the public domain unless otherwise indicated, with citation requested. ([copyright information](https://www.bls.gov/opub/copyright-information.htm)) | [U] The page returned HTTP 403 to automated access, so this summary was not verified against the page text |

**Required attribution:**
- Charge-off, delinquency and prime-rate data: "Source: Board of Governors of the Federal Reserve System (CHGDEL, H.15)".
- Stress-test files: "Source: Board of Governors of the Federal Reserve System, 2026 Stress Test Scenarios and Results".
- Unemployment and CPI inflation (in the Fed historical file): originally published by the U.S. Bureau of Labor Statistics. Credit "U.S. Bureau of Labor Statistics, as republished by the Federal Reserve Board".
- GDP and disposable income growth: originally published by the U.S. Bureau of Economic Analysis. Credit "U.S. Bureau of Economic Analysis, as republished by the Federal Reserve Board".

No BLS or BEA endpoint is accessed directly.

## 3. Third-party content: kept and excluded
The Fed's own variable definitions name the source of each scenario variable [V].

| Kept (10) | Stated source |
|---|---|
| real and nominal GDP growth, real and nominal disposable income growth | BEA (NIPA) |
| unemployment rate, CPI inflation | BLS |
| prime rate, 3-month Treasury rate | Federal Reserve Board H.15 |
| 5- and 10-year Treasury yields | Federal Reserve staff (Svensson method) |

| Excluded (6) | Reason |
|---|---|
| BBB corporate yield | ICE Data Indices, LLC, "used with permission" |
| Mortgage rate | Freddie Mac survey |
| Dow Jones Total Stock Market Index | Bloomberg Finance L.P. |
| VIX | Cboe via Bloomberg |
| House and commercial real estate price indices | Z.1 inputs not stated by the Fed; excluded conservatively |

- **Enforcement:** the exclusions are enforced in code (`dfast.VARIABLE_DICTIONARY`). Tests confirm the columns exist in the raw file and are dropped before any value is stored.
- **Where they never appear:** in any processed table, Parquet file or tracked fixture [V].

## 4. What the repository contains
- **Committed:** code, documentation, download manifests (metadata only) and two small test fixtures.
- **Not committed:** raw files, processed data, model artifacts and reports. They are gitignored, and a fresh clone rebuilds them from the Fed (see README).

**Tracked fixtures** (inspected 2026-12-06):

| File | Content | Third-party or restrictive notice |
|---|---|---|
| `tests/fixtures/2026_Detailed_Nine_Quarter_Paths.csv` (70 lines) | Fed aggregate projections for the 2026 severely adverse scenario: capital ratios, revenues, losses and provisions, labelled "Federal Reserve estimates" | None found [V] |
| `tests/fixtures/dfast_results_slice.csv` (9 lines) | DFAST 2013 published supervisory results for the participating holding companies (named firms, public disclosure) | None found [V] |

Both are excerpts of Board publications with no copyright, trademark or third-party attribution. Under the Board's statement they appear suitable for redistribution with citation [L]. They contain no ICE, Bloomberg, Cboe or Freddie Mac columns.

## 5. Historical record: migration away from FRED/ALFRED
This section is a qualitative record only. No FRED/ALFRED-derived values are reproduced here.

- **Phases 1–3 (superseded):** the first prototype obtained charge-off, delinquency, prime-rate and macro series, plus their historical vintages, from FRED and ALFRED (Federal Reserve Bank of St. Louis). The FFIEC Call Reports, the New York Fed Household Debt and Credit report and the Philadelphia Fed card data were also sampled to assess feasibility.
- **Why the migration was necessary (Phase 3.1):** the FRED terms prohibit using FRED content "in connection with the development or training of any software program or system or machine learning", for all uses, including personal and non-commercial use. They also prohibit storing, caching or archiving FRED content. Both conflict with a forecasting and AI project.
- **Migration (Phase 3.2):** the Board publishes the same charge-off, delinquency and prime-rate series directly. A comparison during migration found the Board's packages matched the previously used copies. Macro variables were taken from the Board's own stress-test historical file. Sources whose terms were unread or unresolved were not used.
- **Consequences:**
  - No permitted source of historical vintages was found, so the project has no genuine point-in-time dataset. All results are labelled retrospective, and publication timing is approximated as quarter end + 60 days.
  - The prototype's real-time features were removed from production. The point-in-time code remains only as tested infrastructure.
- **Clean-up:**
  - FRED/ALFRED raw files, manifests, processed tables, an executed notebook and fixtures were first isolated and then **permanently deleted**.
  - Compliance tests fail if a restricted provider, directory or column reappears.
  - No FRED/ALFRED file appears anywhere in the Git history [V: `git log --all --name-only`].
- **Local samples:** samples from FFIEC, the New York Fed and the Philadelphia Fed may still exist locally under the gitignored `data/raw/*_samples/`. They are not used and not committed. Their terms are unresolved.

## 6. Remaining concerns [L]
1. Whether BLS and BEA series **as republished in the Fed file** are covered by the Board's statement or by the originators' terms. Both originators state public domain unless otherwise indicated. The BLS page text was not verified.
2. Whether the Fed's copy of a series is unaffected by FRED's terms for the same numbers. The project uses only the Fed's copy.
3. The Board's statement covers material "unless otherwise indicated". Future Fed releases should be checked again for new notices.
4. The two fixtures and the documentation are the only data-derived content intended for publication. Processed datasets should not be published without a further review.
