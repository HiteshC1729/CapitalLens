"""Command line interface: ``capitallens-ingest {run,verify,list,report}``."""

from __future__ import annotations

import argparse
import logging
import sys

from capitallens.config.settings import Settings
from capitallens.config.sources import load_sources
from capitallens.ingestion.http import HttpClient
from capitallens.ingestion.pipeline import GROUPS, IngestionPipeline
from capitallens.ingestion.reports import write_reports
from capitallens.ingestion.store import RawStore


def _build(settings: Settings) -> tuple[IngestionPipeline, RawStore]:
    config = load_sources(settings.sources_path)
    store = RawStore(settings.data_path)
    client = HttpClient(config.http, config.hosts, settings.user_agent)
    return IngestionPipeline(config, store, client), store


def cmd_run(args: argparse.Namespace, settings: Settings) -> int:
    pipeline, store = _build(settings)
    groups = args.groups.split(",") if args.groups else list(GROUPS)
    only = set(args.only.split(",")) if args.only else None
    record = pipeline.run(groups, only)
    write_reports(store, pipeline.config)
    counts: dict[str, int] = {}
    for r in record.results:
        counts[r.outcome] = counts.get(r.outcome, 0) + 1
        if r.outcome in ("failed", "quarantined"):
            print(
                f"  {r.outcome.upper():11} {r.provider}/{r.source_id}: {r.detail}", file=sys.stderr
            )
    print(f"run {record.run_id}: {counts}")
    return 0 if record.ok else 1


def cmd_verify(_: argparse.Namespace, settings: Settings) -> int:
    store = RawStore(settings.data_path)
    problems = store.verify()
    for p in problems:
        print(f"PROBLEM: {p}", file=sys.stderr)
    print("verify: OK" if not problems else f"verify: {len(problems)} problem(s)")
    return 0 if not problems else 1


def cmd_list(_: argparse.Namespace, settings: Settings) -> int:
    store = RawStore(settings.data_path)
    for path in store.iter_manifest_files():
        provider, source_id = path.parent.name, path.stem
        m = store.load_manifest(provider, source_id, "")
        for v in m.versions:
            status = "ok " if v.validation.passed else "BAD"
            head = f"{provider:10} {source_id:34} {v.sha256[:12]} {v.size_bytes:>9}B {status}"
            cov = v.validation.coverage
            if provider == "fed_data":  # one line per series inside the package
                print(head)
                for sid, c in cov.items():
                    span = f"{c['first_observation']}..{c['last_observation']}"
                    n, blanks = c["observations"], c["missing_values"]
                    print(f"{'':12} - {sid:26} n={n} {span} blanks={blanks}")
            else:
                span = cov.get("first_quarter") or ""
                end = cov.get("last_quarter") or ""
                n = cov.get("rows") or ""
                print(f"{head} n={n} {span}..{end}")
    return 0


def cmd_report(_: argparse.Namespace, settings: Settings) -> int:
    config = load_sources(settings.sources_path)
    path = write_reports(RawStore(settings.data_path), config)
    print(f"wrote {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="capitallens-ingest", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="download, validate and store sources")
    run.add_argument("--groups", help=f"comma list from {','.join(GROUPS)} (default all)")
    run.add_argument("--only", help="comma list of source ids, e.g. fed_h15,dfast_public_results")
    run.set_defaults(func=cmd_run)
    sub.add_parser("verify", help="recompute checksums of stored raw files").set_defaults(
        func=cmd_verify
    )
    sub.add_parser("list", help="show stored versions").set_defaults(func=cmd_list)
    sub.add_parser("report", help="rewrite the source catalog").set_defaults(func=cmd_report)
    args = parser.parse_args(argv)
    settings = Settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    return int(args.func(args, settings))


if __name__ == "__main__":
    raise SystemExit(main())
