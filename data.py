import hashlib
import random
from pathlib import Path
from typing import Dict, List

import pyarrow.dataset as pds
import torch
from torch.utils.data import IterableDataset

from config import Cfg
from tokenizers import BYTE, SubwordTok


def split_selector(pair_id: str, val_pct: int, seed: int) -> str:
    h = hashlib.blake2b((pair_id + str(seed)).encode(), digest_size=2).hexdigest()
    v = int(h, 16) % 100
    return "val" if v < val_pct else "train"


class PairsBucketed(IterableDataset):
    def __init__(self, cfg: Cfg, sp: SubwordTok, split: str, shuffle: bool = True):
        super().__init__()
        self.cfg = cfg
        self.sp = sp
        self.shuffle = shuffle
        self.split = split
        files = sorted([str(p) for p in Path().glob(cfg.pairs_glob)])
        if not files:
            raise FileNotFoundError(f"No Parquet files for {cfg.pairs_glob}")
        self.ds = pds.dataset(files, format="parquet")
        self.cols = ["prompt_text", "target_text", "char_len", "est_K", "pair_id"]
        # Prepare a scanner lazily per-iteration to allow multiple passes over the dataset
        self._scan = None

    def __iter__(self):
        # Recreate a fresh scanner/reader each time to avoid exhaustion across epochs/evals
        self._scan = self.ds.scanner(columns=self.cols).to_reader()
        B = self.cfg.batch_size
        buckets: Dict[int, List[Dict]] = {}
        for batch in self._scan:
            tbl = batch
            cols = {c: tbl.column(c).to_pylist() for c in self.cols}
            idxs = list(range(len(cols["prompt_text"])))
            if self.shuffle:
                random.shuffle(idxs)
            for i in idxs:
                pid = cols["pair_id"][i]
                if split_selector(pid, self.cfg.val_pct, self.cfg.split_seed) != self.split:
                    continue
                prompt = cols["prompt_text"][i]
                target = cols["target_text"][i]
                K = int(cols["est_K"][i])
                K = max(4, min(self.cfg.max_codes, K))
                max_T = min(self.cfg.max_chars_cap, K * self.cfg.chars_per_code)
                y_list = BYTE.encode(target)[:max_T]
                L = len(y_list)
                if L < 8:
                    continue
                prompt_ids = self.sp.encode(prompt, self.cfg.max_prompt_subwords)
                rec = {"prompt_ids": prompt_ids, "y": y_list, "K": K, "L": L}
                buckets.setdefault(K, []).append(rec)
                if len(buckets[K]) >= B:
                    batch = buckets[K][:B]
                    buckets[K] = buckets[K][B:]
                    T = max(r["L"] for r in batch)
                    p_ids = torch.tensor([r["prompt_ids"] for r in batch], dtype=torch.long)
                    y_bytes = torch.full((B, T), 0, dtype=torch.long)
                    lengths = torch.tensor([r["L"] for r in batch], dtype=torch.long)
                    for j, r in enumerate(batch):
                        y = r["y"]
                        y_bytes[j, : len(y)] = torch.tensor(y, dtype=torch.long)
                    yield {"prompt_ids": p_ids, "y_bytes": y_bytes, "lengths": lengths, "K": K}
        for K, buf in buckets.items():
            if not buf:
                continue
            B = len(buf)
            T = max(r["L"] for r in buf)
            p_ids = torch.tensor([r["prompt_ids"] for r in buf], dtype=torch.long)
            y_bytes = torch.full((B, T), 0, dtype=torch.long)
            lengths = torch.tensor([r["L"] for r in buf], dtype=torch.long)
            for j, r in enumerate(buf):
                y = r["y"]
                y_bytes[j, : len(y)] = torch.tensor(y, dtype=torch.long)
            yield {"prompt_ids": p_ids, "y_bytes": y_bytes, "lengths": lengths, "K": K}
