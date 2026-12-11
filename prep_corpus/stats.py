"""
Stats subcommand: quick summary metrics for pairs parquet files.
"""

import json

from .utils import read_parquet_iter


def cmd_stats(args) -> None:
    total_pairs = 0
    lengths = []
    codes = []
    for df in read_parquet_iter(args.pairs_glob):
        total_pairs += len(df)
        lengths.extend(df["char_len"].tolist())
        codes.extend(df["est_K"].tolist())
    import numpy as np

    def quantile(arr, p):
        return float(np.quantile(arr, p)) if arr else 0.0

    print(
        json.dumps(
            {
                "total_pairs": total_pairs,
                "char_len": {
                    "p10": quantile(lengths, 0.10),
                    "p50": quantile(lengths, 0.50),
                    "p90": quantile(lengths, 0.90),
                },
                "est_K": {
                    "p10": quantile(codes, 0.10),
                    "p50": quantile(codes, 0.50),
                    "p90": quantile(codes, 0.90),
                },
            },
            indent=2,
        )
    )


def add_subparser(subparsers):
    ap_st = subparsers.add_parser("stats", help="Quick stats on pairs")
    ap_st.add_argument("--pairs_glob", type=str, required=True)
    ap_st.set_defaults(func=cmd_stats)
    return ap_st
