"""Command line interface: ``capitallens-process {build,summary,verify}``."""

from __future__ import annotations

import argparse
import json
import logging
import sys

import duckdb

from capitallens.config.settings import Settings
from capitallens.processing import pipeline, storage
from capitallens.processing.validation import ValidationError


def cmd_build(_: argparse.Namespace, settings: Settings) -> int:
    try:
        result = pipeline.build(settings)
    except ValidationError as exc:
        print(f"BUILD REFUSED: validation failed\n{exc}", file=sys.stderr)
        return 2
    for name in sorted(result.tables):
        df = result.tables[name]
        print(
            f"{name:34} {len(df):>7} rows x {df.shape[1]:>3} cols "
            f"{result.parquet_sha256[name][:12]}"
        )
    print(f"database: {result.db_path}")
    return 0


def cmd_summary(_: argparse.Namespace, settings: Settings) -> int:
    db = settings.processed_dir / storage.DB_NAME
    con = duckdb.connect(str(db), read_only=True)
    rows = con.execute(
        "SELECT dataset, metric, value, text FROM dataset_summary ORDER BY dataset, metric"
    ).fetchall()
    for dataset, metric, value, text in rows:
        print(f"{dataset:30} {metric:50} {value if value is not None else text}")
    return 0


def cmd_verify(_: argparse.Namespace, settings: Settings) -> int:
    path = settings.data_path / storage.MANIFEST_REL
    manifest = json.loads(path.read_text())
    problems = []
    import hashlib

    for name, info in manifest["outputs"].items():
        f = settings.processed_dir / f"{name}.parquet"
        if not f.exists():
            problems.append(f"missing {f.name}")
        elif hashlib.sha256(f.read_bytes()).hexdigest() != info["parquet_sha256"]:
            problems.append(f"changed {f.name}")
    for p in problems:
        print(f"PROBLEM: {p}", file=sys.stderr)
    print("verify: OK" if not problems else f"verify: {len(problems)} problem(s)")
    return 0 if not problems else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="capitallens-process", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "build", help="build standardized tables, datasets, Parquet and DuckDB"
    ).set_defaults(func=cmd_build)
    sub.add_parser("summary", help="print dataset sizes from the database").set_defaults(
        func=cmd_summary
    )
    sub.add_parser(
        "verify", help="check Parquet files against the processing manifest"
    ).set_defaults(func=cmd_verify)
    args = parser.parse_args(argv)
    settings = Settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(levelname)-7s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    return int(args.func(args, settings))


if __name__ == "__main__":
    raise SystemExit(main())
