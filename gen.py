import torch, math, re
from pathlib import Path
from typing import Optional

# Import directly from modules to avoid fragile cross-imports
from config import Cfg
from tokenizers import SubwordTok, ByteTok
from models import EncoderE, RealizerB, PlannerA
from checkpoint import load_weights

# --- config & load ---
pairs_glob = 'data_wt103/pairs/pairs_*.parquet'
spm_path   = 'data_wt103/spm/spm8000.model'

cfg = Cfg(pairs_glob=pairs_glob, spm_path=spm_path)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

sub = SubwordTok(cfg.spm_path)
A = PlannerA(cfg, sub).to(device).eval()
B = RealizerB(cfg).to(device).eval()


def _load_weights(model, *paths) -> bool:
    for path in paths:
        if path is None:
            continue
        path = Path(path)
        if path.exists():
            try:
                load_weights(model, path, device=device)
                print(f"Loaded weights from {path}")
                return True
            except Exception as e:
                print(f"Warning: failed to load {path}: {e}")
    if paths:
        print(f"Warning: no checkpoints found at any of {', '.join(str(p) for p in paths if p)}; using random init.")
    return False


def _latest_checkpoint(pattern: str) -> Optional[Path]:
    """Return most recently modified checkpoint matching pattern under ./checkpoints."""
    ckpt_dir = Path("checkpoints")
    if not ckpt_dir.exists():
        return None
    matches = sorted(ckpt_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


# Attempt to hydrate models from checkpoints with sensible fallbacks:
# 1) best joint (if any during/after joint stage)
# 2) latest joint snapshot (if naming includes *joint*)
# 3) final (if full training finished)
# 4) best per-stage before joint: A from Stage C, B from Stage B
_load_weights(
    A,
    "checkpoints/best_A_joint.pt",
    str(_latest_checkpoint("*A_joint*.pt")) if _latest_checkpoint("*A_joint*.pt") else None,
    "checkpoints/final_A.pt",
    "checkpoints/best_A_stageC.pt",
    str(_latest_checkpoint("*A_stageC*.pt")) if _latest_checkpoint("*A_stageC*.pt") else None,
)
_load_weights(
    B,
    "checkpoints/best_B_joint.pt",
    str(_latest_checkpoint("*B_joint*.pt")) if _latest_checkpoint("*B_joint*.pt") else None,
    "checkpoints/final_B.pt",
    "checkpoints/best_B_stageB.pt",
    str(_latest_checkpoint("*B_stageB*.pt")) if _latest_checkpoint("*B_stageB*.pt") else None,
)

# (optional) small compile for faster inference on PyTorch 2.x
try:
    import torch._dynamo
    A = torch.compile(A)          # or A.compile() on 2.5+, same idea
    B = torch.compile(B)          # speeds up transformer layers with minimal code changes
except Exception:
    pass  # fine if not available
# docs: torch.compile speeds models with a one-line wrap. :contentReference[oaicite:1]{index=1}

def plan_codes(
    prompt: str,
    K: int = 12,
    *,
    sample: bool = False,
    code_temperature: float = 1.0,
    code_top_p: float = 1.0,
):
    p_ids = torch.tensor([sub.encode(prompt, cfg.max_prompt_subwords)], dtype=torch.long, device=device)
    with torch.no_grad():
        z_logits = A(p_ids, K)
        if not sample:
            z_idx = z_logits.argmax(dim=-1)
        else:
            logits = z_logits / max(1e-6, float(code_temperature))
            probs = torch.softmax(logits, dim=-1).squeeze(0)
            out = []
            for k in range(K):
                pk = probs[k]
                if code_top_p < 1.0:
                    sp, si = torch.sort(pk, descending=True)
                    cum = torch.cumsum(sp, dim=-1)
                    keep = cum <= code_top_p
                    keep[0] = True
                    sp = torch.where(keep, sp, torch.zeros_like(sp))
                    sp = sp / sp.sum()
                    idx = torch.multinomial(sp, 1)
                    z = si[idx]
                else:
                    z = torch.multinomial(pk, 1)
                out.append(z.squeeze(0))
            z_idx = torch.stack(out, dim=0).unsqueeze(0)
    return z_idx

# --- realizer: codes -> characters (greedy) ---
BYTE = ByteTok

def generate(
    A, B, sub, prompt: str,
    *,
    K: int = 12,
    max_len: int = 200,
    greedy: bool = True,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
    recent_window: int = 64,
    no_repeat_ngram_size: int = 0,
    stop_on_period: bool = True,
    min_len_for_stop: int = 64,
    device: str = "cuda",
    max_prompt_subwords: int = 256,
    sample_codes: bool = False,
    code_temperature: float = 1.0,
    code_top_p: float = 1.0,
) -> str:
    """
    Planner(A) -> codes, then Realizer(B) -> bytes, with conservative decoding.

    Args:
        A, B, sub: your PlannerA, RealizerB, and SubwordTok instances (already loaded to device & eval()).
        prompt: input text to plan on.
        K: number of plan codes to predict.
        max_len: max output bytes (characters) to generate.
        greedy: if True, use argmax; else, nucleus (top-p) sampling with temperature.
        temperature: softmax temperature for sampling mode.
        top_p: nucleus probability mass (sampling mode). Ignored if greedy=True.
        repetition_penalty: >1.0 lightly discourages recently emitted bytes (sampling mode).
        recent_window: how many recent bytes to consider for repetition penalty.
        stop_on_period: if True, stop after emitting '.' once min_len_for_stop is reached.
        min_len_for_stop: minimum length before allowing period-based stop.
        device: "cuda" or "cpu".
        max_prompt_subwords: prompt truncation for the planner tokenizer.
    Returns:
        UTF-8 decoded string (invalid bytes ignored).
    """
    A.eval(); B.eval()
    with torch.no_grad():
        # --- plan codes from prompt ---
        p_ids = torch.tensor([sub.encode(prompt, max_prompt_subwords)], dtype=torch.long, device=device)
        if not sample_codes:
            z_logits = A(p_ids, K)
            z_idx = z_logits.argmax(dim=-1)
        else:
            z_idx = plan_codes(
                prompt,
                K,
                sample=True,
                code_temperature=code_temperature,
                code_top_p=code_top_p,
            )

        # --- seed decoder with a SPACE byte (32), not NUL ---
        y = torch.tensor([[32]], dtype=torch.long, device=device)   # ' '
        out_bytes = []

        for _ in range(max_len):
            decoder_in = torch.cat([y, y[:, -1:]], dim=1)  # duplicate last byte as placeholder target
            logits, _ = B(decoder_in, z_idx)               # logits: [1, len(y), 256]; last step is next-byte dist
            step_logits = logits[:, -1, :]   # [1, 256]

            if greedy:
                next_id = step_logits.argmax(dim=-1)  # [1]
            else:
                # temperature
                step = step_logits / max(1e-6, float(temperature))
                # probs
                probs = torch.softmax(step, dim=-1)

                if no_repeat_ngram_size and no_repeat_ngram_size > 1 and y.size(1) >= no_repeat_ngram_size - 1:
                    recent = y[0, max(0, y.size(1) - recent_window):].tolist()
                    seen = set()
                    for i in range(len(recent) - no_repeat_ngram_size + 1):
                        seen.add(tuple(recent[i : i + no_repeat_ngram_size]))
                    prefix = y[0, - (no_repeat_ngram_size - 1):].tolist()
                    for tok in range(probs.size(-1)):
                        cand = tuple(prefix + [tok])
                        if cand in seen:
                            probs[0, tok] = 0.0
                    s = probs.sum(dim=-1, keepdim=True)
                    probs = torch.where(s > 0, probs / s, torch.ones_like(probs) / probs.size(-1))

                # light repetition penalty on recent bytes (divide & renorm)
                if repetition_penalty != 1.0 and y.numel() > 0:
                    recent = y[:, -recent_window:].unique(dim=None)
                    probs[:, recent] = probs[:, recent] / repetition_penalty
                    probs = probs / probs.sum(dim=-1, keepdim=True)

                # nucleus (top-p) filter
                if top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
                    cum = torch.cumsum(sorted_probs, dim=-1)
                    keep = cum <= top_p
                    keep[..., 0] = True  # always keep the top item
                    # zero out the tail and renormalize
                    sorted_probs = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                    # sample from filtered distribution
                    sampled = torch.multinomial(sorted_probs, 1)        # [1,1]
                    next_id = sorted_idx.gather(-1, sampled).squeeze(-1) # [1]
                else:
                    next_id = torch.multinomial(probs, 1).squeeze(-1)    # [1]

            y = torch.cat([y, next_id.unsqueeze(1)], dim=1)
            out_bytes.append(int(next_id))

            # optional early stop on '.', once we have enough context
            if stop_on_period and int(next_id) == 46 and y.size(1) > min_len_for_stop:
                break

        raw = bytes(out_bytes).decode("utf-8", errors="ignore")
        cleaned = re.sub(r"\s+([,.;:!?])", r"\1", raw)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        return cleaned

print("\n--- SAMPLE ---")
text = generate(
    A, B, sub,
    "Eiffel Tower is one of the most famous landmarks in .",
    greedy=False,
    max_len=300,
    K=16,
    sample_codes=True,
    code_temperature=0.8,
    code_top_p=0.95,
    no_repeat_ngram_size=3,
)
print(f"text : {text}")
