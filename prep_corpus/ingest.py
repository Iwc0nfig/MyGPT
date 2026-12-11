"""
Ingest subcommand: download + clean shards.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, List

import pyarrow as pa
from tqdm import tqdm

from .utils import (
    basic_quality_ok,
    content_score,
    hash_doc,
    is_englishish,
    normalize_text,
    write_parquet,
)


def _process_chunk(chunk: Iterable[dict], args_dict: dict) -> List[dict]:
    out = []
    text_field = args_dict["text_field"]
    min_chars = args_dict["min_chars"]
    max_chars = args_dict["max_chars"]
    lang = args_dict["lang"]
    dataset_name = args_dict["dataset"]
    name = args_dict["name"]
    for ex in chunk:
        raw = ex.get(text_field, None)
        if not raw:
            continue
        txt = normalize_text(raw)
        if lang == "en" and not is_englishish(txt):
            continue
        if not basic_quality_ok(txt, min_chars, max_chars):
            continue
        docid = ex.get("id") or ex.get("doc_id") or hash_doc(txt)
        out.append(
            {
                "doc_id": str(docid),
                "text": txt,
                "length": len(txt),
                "score": float(content_score(txt)),
                "source": f"{dataset_name}/{name}",
            }
        )
    return out


def cmd_ingest(args) -> None:
    from datasets import load_dataset

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(args.dataset, name=args.name, split=args.split, streaming=False)

    schema = pa.schema(
        [
            ("doc_id", pa.string()),
            ("text", pa.string()),
            ("length", pa.int32()),
            ("score", pa.float32()),
            ("source", pa.string()),
        ]
    )

    shard_size = args.shard_size
    num_workers = max(1, args.num_workers)
    chunk_size = max(1000, args.chunk_size)

    args_dict = dict(
        text_field=args.text_field or "text",
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        lang=args.lang,
        dataset=args.dataset,
        name=args.name,
    )

    buf, shard_id, count = [], 0, 0
    total = len(ds) if hasattr(ds, "__len__") else None

    def chunks(iterable, n):
        chunk = []
        for _, ex in enumerate(iterable, 1):
            chunk.append(ex)
            if len(chunk) >= n:
                yield chunk
                chunk = []
        if chunk:
            yield chunk

    pbar = tqdm(total=total, desc=f"Ingest/clean (workers={num_workers})")

    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        futures = []
        for i, ch in enumerate(chunks(ds, chunk_size)):
            futures.append(pool.submit(_process_chunk, ch, args_dict))
            if args.max_docs and i * chunk_size >= args.max_docs:
                break

        for fut in as_completed(futures):
            results = fut.result()
            buf.extend(results)
            count += len(results)
            pbar.update(chunk_size)

            while len(buf) >= shard_size:
                part = buf[:shard_size]
                buf = buf[shard_size:]
                out_path = out_dir / f"clean_{shard_id:05d}.parquet"
                write_parquet(part, schema, out_path)
                shard_id += 1

    if buf:
        out_path = out_dir / f"clean_{shard_id:05d}.parquet"
        write_parquet(buf, schema, out_path)

    pbar.close()
    print(f"[ingest] wrote shards to {out_dir} | kept docs={count} | shards={shard_id+1}")


def add_subparser(subparsers):
    ap_ing = subparsers.add_parser("ingest", help="Download + clean -> clean_*.parquet")
    ap_ing.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb", help="HF dataset path")
    ap_ing.add_argument("--name", type=str, default="ccnet", help="HF dataset config/name")
    ap_ing.add_argument("--split", type=str, default="train")
    ap_ing.add_argument("--text_field", type=str, default="text")
    ap_ing.add_argument("--lang", type=str, default="en")
    ap_ing.add_argument("--min_chars", type=int, default=256)
    ap_ing.add_argument("--max_chars", type=int, default=6000)
    ap_ing.add_argument("--shard_size", type=int, default=50_000)
    ap_ing.add_argument("--max_docs", type=int, default=0, help="0 = all")
    ap_ing.add_argument("--out_dir", type=str, required=True)
    ap_ing.add_argument("--num_workers", type=int, default=10)
    ap_ing.add_argument("--chunk_size", type=int, default=5000)
    ap_ing.set_defaults(func=cmd_ingest)
    return ap_ing
