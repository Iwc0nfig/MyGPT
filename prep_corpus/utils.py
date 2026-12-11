"""
Shared utilities for the prep_corpus pipeline.
"""

import hashlib
import math
import unicodedata
from pathlib import Path
from typing import Iterable, List

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import regex as rx

# Optional fast sentence splitter
try:
    import pysbd

    _SEG = pysbd.Segmenter(language="en", clean=True)

    def sent_split(text: str) -> List[str]:
        return _SEG.segment(text)

except Exception:

    def sent_split(text: str) -> List[str]:
        # simple fallback
        return rx.split(r"(?<=[.!?])\s+", text)


EN_STOP = set(
    """
the of and to in a is that for it on with as was are be by this from or at an
which also their have has his her not were but they one we you its can more
""".split()
)


def normalize_text(s: str) -> str:
    """Unicode cleanup + whitespace normalization."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = "".join(ch for ch in s if ch in {"\n", "\t"} or ord(ch) >= 32)
    s = rx.sub(r"[ \t]+", " ", s)
    s = rx.sub(r"\n{3,}", "\n\n", s).strip()
    return s


def is_englishish(s: str) -> bool:
    """Heuristic language filter; replace with fastText/etc. when available."""
    letters = sum(ch.isalpha() for ch in s)
    ratio = letters / max(1, len(s))
    sw = sum(1 for w in rx.findall(r"[A-Za-z]+", s.lower()) if w in EN_STOP)
    return ratio > 0.55 and sw >= 1


def basic_quality_ok(s: str, min_chars: int = 256, max_chars: int = 6000) -> bool:
    if s is None:
        return False
    length = len(s)
    if length < min_chars or length > max_chars:
        return False
    punct = sum(1 for ch in s if rx.match(r"\p{P}", ch))
    letters = sum(1 for ch in s if rx.match(r"\p{L}", ch))
    if letters < 100:
        return False
    if punct / max(1, length) > 0.20:
        return False
    lowered = s.lower()
    if "copyright" in lowered or "all rights reserved" in lowered:
        return False
    return True


def paragraphize(s: str) -> List[str]:
    return [p.strip() for p in s.split("\n\n") if p.strip()]


def shingle_tokens(text: str, k: int = 5) -> List[str]:
    toks = rx.findall(r"[A-Za-z0-9]+", text.lower())
    return [" ".join(toks[i : i + k]) for i in range(max(1, len(toks) - k + 1))]


def content_score(s: str) -> float:
    toks = set(rx.findall(r"[A-Za-z0-9]+", s.lower()))
    return math.log1p(len(s)) + 0.1 * len(toks)


def hash_doc(s: str) -> str:
    return hashlib.blake2b(s.encode("utf-8", errors="ignore"), digest_size=16).hexdigest()


def write_parquet(records: List[dict], schema: pa.schema, out_path: Path) -> None:
    if not records:
        return
    table = pa.Table.from_pylist(records, schema=schema)
    pq.write_table(table, out_path, compression="zstd")


def read_parquet_iter(glob_path: str) -> Iterable[pd.DataFrame]:
    for path in sorted(Path().glob(glob_path)):
        yield pd.read_parquet(path)
