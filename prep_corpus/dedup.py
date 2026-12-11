"""
Deduplication subcommand: near-duplicate removal using MinHash LSH.
"""

from pathlib import Path

import pyarrow as pa
from datasketch import MinHash, MinHashLSH

from .utils import read_parquet_iter, shingle_tokens, write_parquet


def cmd_dedup(args) -> None:
    in_glob = args.in_glob
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    schema = pa.schema(
        [
            ("doc_id", pa.string()),
            ("text", pa.string()),
            ("length", pa.int32()),
            ("score", pa.float32()),
            ("source", pa.string()),
            ("cluster_id", pa.int64()),
        ]
    )

    num_perm = args.num_perm
    lsh = MinHashLSH(threshold=args.threshold, num_perm=num_perm)

    mhashes = {}
    meta = {}

    cluster_id = 0
    keep_rows = []
    global_idx = 0
    seen_keys = set()

    for df in read_parquet_iter(in_glob):
        keys_this_shard = []
        for row in df.itertuples(index=False):
            orig_id = getattr(row, "doc_id")
            text = getattr(row, "text")
            score = float(getattr(row, "score"))
            source = getattr(row, "source", "unknown") if "source" in df.columns else "unknown"
            if not text:
                continue

            shingles = shingle_tokens(text, k=args.shingle_k)
            m = MinHash(num_perm=num_perm)
            for sh in shingles:
                m.update(sh.encode("utf-8"))

            key = f"{orig_id}#{global_idx}"
            global_idx += 1

            lsh.insert(key, m)
            mhashes[key] = m
            meta[key] = (orig_id, text, score, source)
            keys_this_shard.append(key)

        for key in keys_this_shard:
            if key in seen_keys:
                continue
            neigh = [k for k in lsh.query(mhashes[key]) if k not in seen_keys]

            cluster = []
            for nk in neigh:
                cluster.append(nk)
                seen_keys.add(nk)

            rep_key = max(cluster, key=lambda k: meta[k][2])
            rep_id, rep_text, rep_score, rep_src = meta[rep_key]
            keep_rows.append(
                {
                    "doc_id": rep_id,
                    "text": rep_text,
                    "length": len(rep_text),
                    "score": rep_score,
                    "source": rep_src,
                    "cluster_id": cluster_id,
                }
            )
            cluster_id += 1

    out_path = out_dir / "clean_dedup.parquet"
    write_parquet(keep_rows, schema, out_path)
    print(f"[dedup] wrote {len(keep_rows)} unique docs -> {out_path}")


def add_subparser(subparsers):
    ap_dd = subparsers.add_parser("dedup", help="Near-dup removal -> clean_dedup.parquet")
    ap_dd.add_argument("--in_glob", type=str, required=True, help="e.g., data/clean/clean_*.parquet")
    ap_dd.add_argument("--out_dir", type=str, required=True)
    ap_dd.add_argument("--num_perm", type=int, default=128)
    ap_dd.add_argument("--shingle_k", type=int, default=5)
    ap_dd.add_argument("--threshold", type=float, default=0.82)
    ap_dd.set_defaults(func=cmd_dedup)
    return ap_dd
