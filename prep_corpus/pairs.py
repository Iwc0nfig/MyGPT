"""
Pairs subcommand: create (prompt, target) rows from cleaned documents.
"""

import hashlib
import math
from pathlib import Path
from typing import Optional, Tuple

import pyarrow as pa

from .utils import paragraphize, read_parquet_iter, sent_split, write_parquet


def first40_rest60_pair(paragraph: str, min_tgt: int = 300, max_tgt: int = 800) -> Optional[Tuple[str, str]]:
    if len(paragraph) < min_tgt + 50:
        return None
    cut = int(0.4 * len(paragraph))
    sentences = sent_split(paragraph)
    acc = 0
    prompt_builder = ""
    for sent in sentences:
        if acc + len(sent) >= cut:
            break
        prompt_builder += sent + " "
        acc += len(sent) + 1
    prompt = prompt_builder.strip()
    target = paragraph[len(prompt) :].strip()
    if len(target) < min_tgt:
        return None
    target = target[:max_tgt]
    return prompt, target


def cmd_pairs(args) -> None:
    in_path = args.in_path
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            ("pair_id", pa.string()),
            ("doc_id", pa.string()),
            ("prompt_text", pa.string()),
            ("target_text", pa.string()),
            ("char_len", pa.int32()),
            ("est_K", pa.int32()),
            ("source", pa.string()),
        ]
    )
    buf, shard_id, count = [], 0, 0
    for df in read_parquet_iter(in_path):
        for _, row in df.iterrows():
            doc_id, text = row["doc_id"], row["text"]
            source = row.get("source", "unknown")
            for para in paragraphize(text):
                pair = first40_rest60_pair(para, args.min_target, args.max_target)
                if not pair:
                    continue
                prompt, target = pair
                length = len(target)
                est_k = math.ceil(length / args.chars_per_code)
                if est_k > args.max_codes:
                    cap = args.max_codes * args.chars_per_code
                    target = target[:cap]
                    length = len(target)
                    est_k = math.ceil(length / args.chars_per_code)
                pid = hashlib.blake2b((doc_id + "|" + str(count)).encode(), digest_size=12).hexdigest()
                buf.append(
                    {
                        "pair_id": pid,
                        "doc_id": doc_id,
                        "prompt_text": prompt,
                        "target_text": target,
                        "char_len": length,
                        "est_K": est_k,
                        "source": source if isinstance(source, str) else "unknown",
                    }
                )
                count += 1
                if len(buf) >= args.shard_size:
                    out_path = out_dir / f"pairs_{shard_id:05d}.parquet"
                    write_parquet(buf, schema, out_path)
                    buf.clear()
                    shard_id += 1
                if args.max_pairs and count >= args.max_pairs:
                    break
        if args.max_pairs and count >= args.max_pairs:
            break
    if buf:
        out_path = out_dir / f"pairs_{shard_id:05d}.parquet"
        write_parquet(buf, schema, out_path)
    print(f"[pairs] wrote {count} pairs -> {out_dir}")


def add_subparser(subparsers):
    ap_pr = subparsers.add_parser("pairs", help="Make (prompt,target) -> pairs_*.parquet")
    ap_pr.add_argument("--in_path", type=str, required=True, help="clean_dedup.parquet or glob")
    ap_pr.add_argument("--out_dir", type=str, required=True)
    ap_pr.add_argument("--min_target", type=int, default=300)
    ap_pr.add_argument("--max_target", type=int, default=800)
    ap_pr.add_argument("--chars_per_code", type=int, default=48)
    ap_pr.add_argument("--max_codes", type=int, default=32)
    ap_pr.add_argument("--shard_size", type=int, default=100_000)
    ap_pr.add_argument("--max_pairs", type=int, default=0)
    ap_pr.set_defaults(func=cmd_pairs)
    return ap_pr
