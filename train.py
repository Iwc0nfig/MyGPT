#!/usr/bin/env python3
"""
End-to-end training script orchestrating staged optimization for Encoder (E),
Planner (A), and Realizer (B) models on preprocessed Parquet datasets.
"""

import argparse
from pathlib import Path

import torch
import torch._dynamo as dynamo
from torch.utils.data import DataLoader

from config import Cfg
from data import PairsBucketed
from models import EncoderE, PlannerA, RealizerB
from tokenizers import SubwordTok
from train_loops import TrainerState, train_stage_B, train_stage_C, train_stage_joint
from checkpoint import load_weights

defaults = Cfg()

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs_glob", type=str, required=True)
    parser.add_argument("--spm_path", type=str, required=True)
    parser.add_argument("--batch_size_b", type=int, default= defaults.batch_size_b)
    parser.add_argument("--batch_size_c", type=int, default= defaults.batch_size_c)
    parser.add_argument("--steps_b", type=int, default=10000)
    parser.add_argument("--steps_c", type=int, default=8000)
    parser.add_argument("--steps_joint", type=int, default=8000)
    parser.add_argument("--lr_b", type=float, default=2e-4)
    parser.add_argument("--lr_a", type=float, default=3e-4)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--val_pct", type=int, default=5)
    parser.add_argument("--eval_every_b", type=int, default=defaults.eval_every_b)
    parser.add_argument("--eval_every_c", type=int, default=defaults.eval_every_c)
    # Stage control
    parser.add_argument("--only_stage_c", action="store_true", help="Train only Stage C (Planner A)")
    parser.add_argument("--skip_stage_b", action="store_true", help="Skip Stage B training")
    parser.add_argument("--skip_joint", action="store_true", help="Skip Joint (Stage D) training")
    parser.add_argument(
        "--only_joint",
        action="store_true",
        help="Train only Joint (Stage D) using best checkpoints from Stage B and C",
    )
    # Checkpoint loading
    parser.add_argument("--load_E", type=str, default=None, help="Path to Encoder E checkpoint to load")
    parser.add_argument("--load_A", type=str, default=None, help="Path to Planner A checkpoint to load (resume)")
    parser.add_argument("--load_B", type=str, default=None, help="Path to Realizer B checkpoint to load")
    return parser.parse_args()


def build_cfg(args: argparse.Namespace) -> Cfg:
    return Cfg(
        pairs_glob=args.pairs_glob,
        spm_path=args.spm_path,
        batch_size_b=args.batch_size_b,
        batch_size_c=args.batch_size_c,
        steps_b=args.steps_b,
        steps_c=args.steps_c,
        steps_joint=args.steps_joint,
        lr_b=args.lr_b,
        lr_a=args.lr_a,
        bf16=args.bf16,
        val_pct=args.val_pct,
        eval_every_b=args.eval_every_b,
        eval_every_c=args.eval_every_c,
    )


def make_loaders(cfg: Cfg, sub: SubwordTok):
    """Construct DataLoaders using the current cfg.batch_size."""
    train_loader = DataLoader(
        PairsBucketed(cfg, sub, split="train", shuffle=True),
        batch_size=None,
        pin_memory=True,
        num_workers=4,
    )
    val_loader = DataLoader(
        PairsBucketed(cfg, sub, split="val", shuffle=False),
        batch_size=None,
        pin_memory=True,
        num_workers=4,
    )
    return train_loader, val_loader


def main():
    args = parse_args()
    cfg = build_cfg(args)

    torch.manual_seed(cfg.seed)
    torch.cuda.set_device(0)
    # Increase compile cache to reduce recompiles across schedules
    try:
        dynamo.config.cache_size_limit = 64
    except Exception:
        pass
    # Allow TF32 matmuls for better throughput on Ada
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)

    sub = SubwordTok(cfg.spm_path)
    encoder = EncoderE(cfg)
    realizer = RealizerB(cfg)
    planner = PlannerA(cfg, sub)

    # Optional checkpoint loading
    if args.load_E is not None:
        try:
            load_weights(encoder, args.load_E, device="cpu")
            print(f"Loaded Encoder E from {args.load_E}")
        except Exception as e:
            print(f"Warning: failed to load E from {args.load_E}: {e}")
    if args.load_A is not None:
        try:
            load_weights(planner, args.load_A, device="cpu")
            print(f"Loaded Planner A from {args.load_A}")
        except Exception as e:
            print(f"Warning: failed to load A from {args.load_A}: {e}")
    if args.load_B is not None:
        try:
            load_weights(realizer, args.load_B, device="cpu")
            print(f"Loaded Realizer B from {args.load_B}")
        except Exception as e:
            print(f"Warning: failed to load B from {args.load_B}: {e}")

    state = TrainerState()

    # Run only Joint (Stage D) using best checkpoints from Stage B and C
    if getattr(args, "only_joint", False):
        print("Running only Joint stage (Stage D) using best Stage-B/C checkpoints")
        # Use Stage C batch size for joint unless a separate flag is added
        cfg.batch_size = cfg.batch_size_c
        train_loader, val_loader = make_loaders(cfg, sub)
        print(f"Joint stage batch_size={cfg.batch_size}")

        # Load best snapshots produced by Stage B and Stage C
        try:
            best_E = Path("checkpoints/best_E_stageB.pt")
            if best_E.exists():
                load_weights(encoder, best_E, device="cpu")
                print(f"Loaded Encoder E from {best_E}")
            else:
                print("Warning: best_E_stageB.pt not found; proceeding with randomly initialized E")
        except Exception as e:
            print(f"Warning: failed to load best E for Joint stage: {e}")
        try:
            best_B = Path("checkpoints/best_B_stageB.pt")
            if best_B.exists():
                load_weights(realizer, best_B, device="cpu")
                print(f"Loaded Realizer B from {best_B}")
            else:
                print("Warning: best_B_stageB.pt not found; proceeding with randomly initialized B")
        except Exception as e:
            print(f"Warning: failed to load best B for Joint stage: {e}")
        try:
            best_A = Path("checkpoints/best_A_stageC.pt")
            if best_A.exists():
                load_weights(planner, best_A, device="cpu")
                print(f"Loaded Planner A from {best_A}")
            else:
                print("Warning: best_A_stageC.pt not found; proceeding with randomly initialized A")
        except Exception as e:
            print(f"Warning: failed to load best A for Joint stage: {e}")

        train_stage_joint(cfg, planner, realizer, encoder, train_loader, val_loader, steps=cfg.steps_joint, state=state)
        Path("checkpoints").mkdir(exist_ok=True, parents=True)
        torch.save(encoder.state_dict(), "checkpoints/final_E.pt")
        torch.save(realizer.state_dict(), "checkpoints/final_B.pt")
        torch.save(planner.state_dict(), "checkpoints/final_A.pt")
        print("Saved final checkpoints to ./checkpoints")
        return

    if args.only_stage_c:
        print("Running only Stage C (Planner A)")
        cfg.batch_size = cfg.batch_size_c
        train_loader, val_loader = make_loaders(cfg, sub)
        print(f"Stage C batch_size={cfg.batch_size}")
        train_stage_C(cfg, planner, encoder, train_loader, val_loader, steps=cfg.steps_c, state=state)
    else:
        if not args.skip_stage_b:
            cfg.batch_size = cfg.batch_size_b
            train_loader, val_loader = make_loaders(cfg, sub)
            print(f"Stage B batch_size={cfg.batch_size}")
            train_stage_B(cfg, encoder, realizer, train_loader, val_loader, steps=cfg.steps_b, state=state)
            # After Stage B, reload the best checkpoints if available to ensure Planner trains on the
            # strongest Encoder/Realizer snapshot (matches your --only_stage_c flow with --load_E)
            try:
                best_E = Path("checkpoints/best_E_stageB.pt")
                if best_E.exists():
                    load_weights(encoder, best_E, device="cpu")
                    print(f"Reloaded Encoder E from {best_E} for Stage C")
            except Exception as e:
                print(f"Warning: failed to reload best E after Stage B: {e}")
            try:
                best_B = Path("checkpoints/best_B_stageB.pt")
                if best_B.exists():
                    load_weights(realizer, best_B, device="cpu")
                    print(f"Reloaded Realizer B from {best_B} for Joint stage")
            except Exception as e:
                print(f"Warning: failed to reload best B after Stage B: {e}")
        else:
            print("Skipping Stage B as requested")
        cfg.batch_size = cfg.batch_size_c
        train_loader, val_loader = make_loaders(cfg, sub)
        print(f"Stage C batch_size={cfg.batch_size}")
        train_stage_C(cfg, planner, encoder, train_loader, val_loader, steps=cfg.steps_c, state=state)
        if not args.skip_joint:
            print(f"Joint stage batch_size={cfg.batch_size}")
            train_stage_joint(cfg, planner, realizer, encoder, train_loader, val_loader, steps=cfg.steps_joint, state=state)
        else:
            print("Skipping Joint (Stage D) as requested")

    Path("checkpoints").mkdir(exist_ok=True, parents=True)
    torch.save(encoder.state_dict(), "checkpoints/final_E.pt")
    torch.save(realizer.state_dict(), "checkpoints/final_B.pt")
    torch.save(planner.state_dict(), "checkpoints/final_A.pt")
    print("Saved final checkpoints to ./checkpoints")


if __name__ == "__main__":
    main()
