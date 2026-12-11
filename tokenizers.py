import os
from typing import List

import sentencepiece as spm


class ByteTok:
    vocab_size = 256

    @staticmethod
    def encode(s: str) -> List[int]:
        return list(s.encode("utf-8", errors="ignore"))

    @staticmethod
    def decode(ids: List[int]) -> str:
        return bytes(ids).decode("utf-8", errors="ignore")


BYTE = ByteTok()


class SubwordTok:
    def __init__(self, spm_path: str):
        if not os.path.exists(spm_path):
            raise FileNotFoundError(f"SentencePiece model not found: {spm_path}")
        self.spm = spm.SentencePieceProcessor(model_file=spm_path)
        self.pad_id = 0
        self.unk_id = 1
        self.vocab_size = self.spm.vocab_size()

    def encode(self, s: str, max_len: int) -> List[int]:
        ids = self.spm.encode(s, out_type=int)
        if len(ids) < max_len:
            return ids[:max_len] + [self.pad_id] * (max_len - len(ids))
        return ids[:max_len]

    def decode(self, ids: List[int]) -> str:
        return self.spm.decode(ids)
