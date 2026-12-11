"""
SentencePiece training subcommand.
"""

from pathlib import Path

from .utils import read_parquet_iter


def cmd_spm(args) -> None:
    import sentencepiece as spm

    prompts = []
    seen = 0
    for df in read_parquet_iter(args.pairs_glob):
        for text in df["prompt_text"].tolist():
            prompts.append(text.replace("\n", " ").strip())
            seen += 1
            if args.max_prompts and seen >= args.max_prompts:
                break
        if args.max_prompts and seen >= args.max_prompts:
            break
    tmp_txt = Path(args.out_dir) / "spm_train.txt"
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    with open(tmp_txt, "w", encoding="utf-8") as handle:
        for prompt in prompts:
            handle.write(prompt + "\n")
    model_prefix = str(Path(args.out_dir) / f"spm{args.vocab_size}")
    spm.SentencePieceTrainer.Train(
        input=str(tmp_txt),
        model_prefix=model_prefix,
        vocab_size=args.vocab_size,
        character_coverage=0.9995,
        model_type="unigram",
        input_sentence_size=min(len(prompts), args.max_prompts or len(prompts)),
        shuffle_input_sentence=True,
    )
    print(f"[spm] wrote {model_prefix}.model / .vocab")


def add_subparser(subparsers):
    ap_spm = subparsers.add_parser("spm", help="Train SentencePiece on prompts")
    ap_spm.add_argument("--pairs_glob", type=str, required=True, help="data/pairs/pairs_*.parquet")
    ap_spm.add_argument("--out_dir", type=str, required=True)
    ap_spm.add_argument("--vocab_size", type=int, default=16000)
    ap_spm.add_argument("--max_prompts", type=int, default=2_000_000)
    ap_spm.set_defaults(func=cmd_spm)
    return ap_spm
