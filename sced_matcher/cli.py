"""Command line interface: ``sced-matcher``."""

from __future__ import annotations

import argparse
import logging
import sys

from . import __version__
from .catalog import SCED_VERSION, load_catalog


def _progress(done: int, total: int) -> None:
    end = "\n" if done == total else ""
    print(f"\rMatched {done}/{total} distinct courses", end=end, file=sys.stderr, flush=True)


def _cmd_match(args: argparse.Namespace) -> int:
    from .matcher import SCEDMatcher

    provider, options = args.provider, {}
    if args.base_url:
        if provider not in (None, "openai"):
            raise ValueError("--base-url works only with --provider openai")
        provider, options = "openai", {"base_url": args.base_url}
    matcher = SCEDMatcher(provider=provider, model=args.model, **options)
    if args.input:
        out = args.output or args.input.rsplit(".", 1)[0] + "_sced.csv"
        matcher.process_csv_file(
            args.input,
            out,
            course_name_col=args.name_col,
            course_desc_col=False if args.no_description else args.desc_col,
            suggestions=args.suggestions,
            max_workers=args.workers,
            on_progress=None if args.quiet else _progress,
        )
        print(f"Wrote {out}", file=sys.stderr)
        return 0
    result = matcher.match(args.title, args.description)
    print(f"{result.code}\t{result.title}\t({result.confidence})")
    if not args.quiet and result.rationale:
        print(result.rationale)
    if args.suggestions:
        others = [c for c, _ in matcher.suggest(args.title, args.description, args.suggestions + 1)]
        others = [c for c in others if c.code != result.code][: args.suggestions]
        if others:
            print("Other likely codes:")
            for course in others:
                print(f"  {course.code}\t{course.title}")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    for course, score in load_catalog().search(args.query, args.limit):
        print(f"{course.code}\t{score:5.1f}\t{course.title}")
    return 0


def _cmd_lookup(args: argparse.Namespace) -> int:
    status = 0
    for code in args.codes:
        course = load_catalog().get(code, include_archived=True)
        if course is None:
            print(f"{code}\tnot a SCED code", file=sys.stderr)
            status = 1
            continue
        tag = " [archived]" if course.archived else ""
        print(f"{course.code}\t{course.title}{tag}\n  {course.description}")
    return status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sced-matcher",
        description="Match K-12 courses to NCES SCED codes (SCED version %s)." % SCED_VERSION,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    m = sub.add_parser("match", help="match a course, or every row of a CSV file")
    src = m.add_mutually_exclusive_group(required=True)
    src.add_argument("title", nargs="?", help="course title to match")
    src.add_argument("-i", "--input", help="CSV file to match (names in the first column)")
    m.add_argument("-d", "--description", help="course description, with a title")
    m.add_argument("-o", "--output", help="output CSV (default: <input>_sced.csv)")
    m.add_argument("--name-col", help="column with course names (default: first)")
    m.add_argument("--desc-col", help="column with descriptions (default: second)")
    m.add_argument("--no-description", action="store_true", help="match on names only")
    m.add_argument(
        "-p",
        "--provider",
        choices=["gemini", "anthropic", "openai", "keyword"],
        help="model provider, or 'keyword' to match offline without one "
        "(default: $SCED_MATCHER_PROVIDER or gemini)",
    )
    m.add_argument("--model", help="model name (default: $SCED_MATCHER_MODEL or the provider's default)")
    m.add_argument("--base-url", help="OpenAI-compatible server URL, with --provider openai")
    m.add_argument(
        "-s",
        "--suggestions",
        type=int,
        default=0,
        metavar="N",
        help="also list N other likely codes (CSV: SCED_Suggestion_1..N columns)",
    )
    m.add_argument("-w", "--workers", type=int, default=4, help="parallel requests (default: 4)")
    m.add_argument("-q", "--quiet", action="store_true", help="no progress or rationale")
    m.set_defaults(func=_cmd_match)

    s = sub.add_parser("search", help="keyword search of SCED codes (no API key needed)")
    s.add_argument("query")
    s.add_argument("-n", "--limit", type=int, default=10)
    s.set_defaults(func=_cmd_search)

    lk = sub.add_parser("lookup", help="show the title and description of SCED codes")
    lk.add_argument("codes", nargs="+")
    lk.set_defaults(func=_cmd_lookup)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, KeyError, RuntimeError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
