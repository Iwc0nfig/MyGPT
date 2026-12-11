#!/usr/bin/env python3
"""
prep_corpus.py - CLI entry point for the preprocessing pipeline.
"""

import argparse

from prep_corpus import dedup, ingest, pairs, spm, stats

SUBCOMMAND_REGISTRARS = [
    ingest.add_subparser,
    dedup.add_subparser,
    pairs.add_subparser,
    spm.add_subparser,
    stats.add_subparser,
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Local preprocessing for VQ+Planner")
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    for register in SUBCOMMAND_REGISTRARS:
        register(subparsers)
    args = parser.parse_args()
    if not hasattr(args, "func"):
        parser.print_help()
        return
    args.func(args)


if __name__ == "__main__":
    main()
