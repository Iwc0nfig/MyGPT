"""
Modular subcommands for the prep_corpus CLI.
"""

from . import dedup, ingest, pairs, spm, stats

__all__ = ["dedup", "ingest", "pairs", "spm", "stats"]
