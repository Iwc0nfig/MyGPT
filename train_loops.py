import math
from collections import deque
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from config import Cfg
from checkpoint import safe_state_dict
from losses import (
    coverage_loss,
    infoNCE_codes_to_sent,
    mask_from_lengths,
    masked_char_ce,
    sentence_embed_dummy,
)
from models import EncoderE, PlannerA, RealizerB
from schedulers import WarmupCosine


def eval_stage_B(cfg: Cfg, E: EncoderE, B: RealizerB, val_loader, max_batches=200):
    device = cfg.device
    E.eval()
    B.eval()
    sum_loss = 0.0
    sum_tokens = 0.0
    sum_cov = 0.0
    n_batches = 0
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cfg.bf16):
        for batch in val_loader:
            y = batch["y_bytes"].to(device, non_blocking=True)
            lengths = batch["lengths"].to(device)
            K = int(batch["K"])
            _, z_idx, _, _ = E(y, K, training=False)
            logits, cov = B(y, z_idx)
            mask = mask_from_lengths(lengths, y.size(1))
            ce, loss_sum, tok = masked_char_ce(logits, y[:, 1:], mask)
            sum_loss += loss_sum.item()
            sum_tokens += tok.item()
            sum_cov += cov.mean().item()
            n_batches += 1
            if n_batches >= max_batches:
                break
    ce_avg = sum_loss / max(1e-8, sum_tokens)
    ppl = math.exp(ce_avg)
    return {"val_ce_teacher": ce_avg, "val_ppl_teacher": ppl, "val_cov": sum_cov / max(1, n_batches)}


def eval_stage_C(cfg: Cfg, A: PlannerA, E: EncoderE, val_loader, max_batches=200):
    device = cfg.device
    A.eval()
    E.eval()
    sum_ce = 0.0
    sum_acc = 0.0
    count = 0
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cfg.bf16):
        for batch in val_loader:
            p_ids = batch["prompt_ids"].to(device, non_blocking=True)
            y = batch["y_bytes"].to(device, non_blocking=True)
            K = int(batch["K"])
            _, z_idx, _, _ = E(y, K, training=False)
            z_logits = A(p_ids, K)
            ce = F.cross_entropy(z_logits.reshape(-1, cfg.codebook_size), z_idx.reshape(-1), reduction="mean")
            sum_ce += ce.item()
            pred = z_logits.argmax(dim=-1)
            sum_acc += (pred == z_idx).float().mean().item()
            count += 1
            if count >= max_batches:
                break
    return {"val_prior_ce": sum_ce / max(1, count), "val_prior_acc": sum_acc / max(1, count)}


def eval_joint(cfg: Cfg, A: PlannerA, B: RealizerB, E: EncoderE, val_loader, max_batches=200):
    device = cfg.device
    A.eval()
    B.eval()
    E.eval()

    sum_loss_t = sum_tok_t = 0.0
    sum_loss_s = sum_tok_s = 0.0
    sum_prior = 0.0
    n = 0
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cfg.bf16):
        for batch in val_loader:
            p_ids = batch["prompt_ids"].to(device, non_blocking=True)
            y = batch["y_bytes"].to(device, non_blocking=True)
            lengths = batch["lengths"].to(device)
            K = int(batch["K"])
            _, z_idx_t, _, _ = E(y, K, training=False)
            z_logits = A(p_ids, K)
            z_idx_s = z_logits.argmax(dim=-1)

            logits_t, _ = B(y, z_idx_t)
            mask = mask_from_lengths(lengths, y.size(1))
            ce_t, loss_sum_t, tok_t = masked_char_ce(logits_t, y[:, 1:], mask)
            sum_loss_t += loss_sum_t.item()
            sum_tok_t += tok_t.item()

            logits_s, _ = B(y, z_idx_s)
            ce_s, loss_sum_s, tok_s = masked_char_ce(logits_s, y[:, 1:], mask)
            sum_loss_s += loss_sum_s.item()
            sum_tok_s += tok_s.item()

            prior = F.cross_entropy(z_logits.reshape(-1, cfg.codebook_size), z_idx_t.reshape(-1), reduction="mean")
            sum_prior += prior.item()
            n += 1
            if n >= max_batches:
                break

    ce_t = sum_loss_t / max(1e-8, sum_tok_t)
    ce_s = sum_loss_s / max(1e-8, sum_tok_s)
    return {
        "val_ce_teacher": ce_t,
        "val_ppl_teacher": math.exp(ce_t),
        "val_ce_student": ce_s,
        "val_ppl_student": math.exp(ce_s),
        "val_prior_ce": sum_prior / max(1, n),
    }


class TrainerState:
    best_stageB_ppl = float("inf")
    best_prior_ce = float("inf")
    best_joint_ppl = float("inf")
    vq_init_done = False


def _make_code_mask(Bsz, K, device, p_drop=0.25):
    m = torch.ones(Bsz, K, dtype=torch.bool, device=device)
    drop = torch.rand(Bsz, K, device=device) < p_drop
    m &= ~drop
    dead = (m.sum(1) == 0)
    if dead.any(): 
        m[dead, 0] = True
    return m


def train_stage_B(cfg: Cfg, E: EncoderE, B: RealizerB, train_loader, val_loader, steps: int, state: TrainerState):
    device = cfg.device
    E.to(device)
    B.to(device)
    # Keep raw refs for attribute updates; use compiled for forward
    E_raw = E
    B_raw = B
    # Compile models with dynamic shapes for speedups
    E = torch.compile(E_raw, dynamic=True)
    B = torch.compile(B_raw, dynamic=True)
    opt = torch.optim.AdamW(
        list(E.parameters()) + list(B.parameters()),
        lr=cfg.lr_b,
        betas=cfg.betas,
        weight_decay=cfg.wd,
    )
    sched = WarmupCosine(opt, warmup=cfg.warmup, max_steps=steps, base_lr=cfg.lr_b)
    it = iter(train_loader)
    pbar = tqdm(range(1, steps + 1), desc="Stage B (E+B)")
    reservoir = deque(maxlen=128)

    for step in pbar:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)

        

        if step == cfg.vq_decay_warmup_steps:
            cfg.vq_refresh_every = 500
            cfg.w_usage = 0.01

        y = batch["y_bytes"].to(device, non_blocking=True)
        lengths = batch["lengths"].to(device)
        K = int(batch["K"])

        # schedule EMA decay and commitment strength (update tensor buffers to avoid recompiles)
        E_raw.vq.decay_t.fill_(cfg.vq_decay_initial if step <= cfg.vq_decay_warmup_steps else cfg.vq_decay_final)
        beta_ratio = min(1.0, step / max(1, cfg.vq_beta_warmup_steps))
        E_raw.vq.beta_t.fill_((1.0 - beta_ratio) * cfg.vq_beta_initial + beta_ratio * cfg.vq_beta)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cfg.bf16):
            z_q, z_idx, vq_loss, h_lat = E(y, K, training=True)
            reservoir.append(h_lat.detach().reshape(-1, h_lat.size(-1)))
            code_mask = _make_code_mask(y.size(0), K, device)
            logits, cov = B(y, z_idx, code_mask=code_mask)
            mask = mask_from_lengths(lengths, y.size(1))
            recon, loss_sum, tok = masked_char_ce(logits, y[:, 1:], mask)

            # differentiable usage regularizer via soft assignments
            flat = h_lat.reshape(-1, h_lat.size(-1))  # [B*K, D]
            emb = E_raw.vq.embed  # [C, D] buffer (no grad), grads flow to E via flat
            dist = (
                flat.pow(2).sum(1, keepdim=True)
                - 2 * flat @ emb.t()
                + emb.pow(2).sum(1, keepdim=True).t()
            )
            p_soft = F.softmax(-dist / max(1e-6, cfg.vq_temp), dim=1)  # [B*K, C]
            p_bar = p_soft.mean(dim=0)  # [C]
            usage_entropy = -(p_bar * (p_bar + 1e-12).log()).sum() / math.log(cfg.codebook_size)
            usage_loss = 1.0 - usage_entropy

            z_emb_mean = B.code_emb(z_idx).mean(dim=1)
            s_emb = sentence_embed_dummy(y, B.char_emb).to(device)
            mi = infoNCE_codes_to_sent(z_emb_mean, s_emb)
            cov_loss = coverage_loss(cov)
            loss = (
                cfg.w_recon * recon
                + cfg.w_vq * vq_loss
                + cfg.w_mi * mi
                + cfg.w_cov * cov_loss
                + cfg.w_usage * usage_loss
            )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(E.parameters()) + list(B.parameters()), 1.0)
        opt.step()
        sched.step()

        # Initialize codebook from available latents with minimal duplication
        if step == 1 and not state.vq_init_done:
            with torch.no_grad():
                lat = h_lat.detach().reshape(-1, h_lat.size(-1))
                n = lat.size(0)
                if n >= cfg.codebook_size:
                    perm = torch.randperm(n, device=lat.device)[: cfg.codebook_size]
                    init = lat[perm]
                else:
                    rep = cfg.codebook_size - n
                    extra = torch.randint(0, n, (rep,), device=lat.device)
                    init = torch.cat([lat, lat[extra]], dim=0)
                E_raw.vq.embed.copy_(init)
                E_raw.vq.embed_avg.copy_(init)
                E_raw.vq.cluster_size.fill_(1.0)
                state.vq_init_done = True

        # Booster window for refresh settings: use boost values until min(cfg.vq_booster_steps, total steps)
        is_boost = step <= min(cfg.vq_booster_steps, steps)
        refresh_every = cfg.vq_refresh_every_boost if is_boost else cfg.vq_refresh_every_base
        refresh_frac = cfg.vq_refresh_frac_boost if is_boost else cfg.vq_refresh_frac_base
        min_usage_ratio = cfg.vq_min_usage_ratio_boost if is_boost else cfg.vq_min_usage_ratio_base

        if (step % refresh_every) == 0 and len(reservoir) > 0:
            lat_bank = torch.cat(list(reservoir), dim=0)
            cap = max(1, int(cfg.codebook_size * refresh_frac))
            refreshed, dead_total = E_raw.vq.refresh_dead_codes(
                lat_bank,
                min_count=cfg.vq_min_count,
                n_to_refresh=cap,
                min_usage_ratio=min_usage_ratio,
            )
            if dead_total > 0 or refreshed > 0:
                mode = "boost" if is_boost else "base"
                print(f"[VQ] {dead_total} underused | refreshed {refreshed} codes @ step {step} ({mode})")

        with torch.no_grad():
            hist = torch.bincount(z_idx.view(-1), minlength=cfg.codebook_size).float()
            p = hist / hist.sum().clamp_min(1)
            H = -(p[p > 0] * p[p > 0].log()).sum().item()
            code_ppl = math.exp(H)

        pbar.set_postfix(
            loss=float(loss),
            recon=float(recon),
            vq=float(vq_loss),
            mi=float(mi),
            cov=float(cov_loss),
            code_ppl=float(code_ppl),
        )

        if step % cfg.eval_every_b == 0 or step == steps:
            metrics = eval_stage_B(cfg, E, B, val_loader)
            print(
                f"[VAL B] CE={metrics['val_ce_teacher']:.4f} | "
                f"PPL={metrics['val_ppl_teacher']:.2f} | cov={metrics['val_cov']:.3f}"
            )
            if metrics["val_ppl_teacher"] < state.best_stageB_ppl:
                state.best_stageB_ppl = metrics["val_ppl_teacher"]
                Path("checkpoints").mkdir(parents=True, exist_ok=True)
                # Save clean, wrapper-free state_dicts
                torch.save(safe_state_dict(E), "checkpoints/best_E_stageB.pt")
                torch.save(safe_state_dict(B), "checkpoints/best_B_stageB.pt")
                print("  -> saved best Stage-B checkpoints")


def _calibrate_planner_bias_from_teacher(cfg: Cfg, A: PlannerA, E: EncoderE, train_loader, max_batches: int = 64):
    """Estimate teacher code frequencies and initialize A.head.bias = log(freq).

    This improves early calibration and often reduces initial prior CE.
    """
    device = cfg.device
    A.to(device); E.to(device)
    counts = torch.zeros(cfg.codebook_size, device=device)
    it = iter(train_loader)
    with torch.no_grad():
        for i in range(max(1, int(max_batches))):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_loader)
                batch = next(it)
            y = batch["y_bytes"].to(device, non_blocking=True)
            K = int(batch["K"])
            _, z_idx, _, _ = E(y, K, training=False)
            flat = z_idx.reshape(-1)
            counts.index_add_(0, flat, torch.ones_like(flat, dtype=counts.dtype))
    # Convert to log-frequency bias (avoid -inf, zero-mean for stability)
    freq = (counts / counts.sum().clamp_min(1)).clamp_min(1e-8)
    bias = torch.log(freq)
    bias = bias - bias.mean()
    # Set bias
    with torch.no_grad():
        A.head.bias.copy_(bias.to(A.head.bias.dtype))


def train_stage_C(cfg: Cfg, A: PlannerA, E: EncoderE, train_loader, val_loader, steps: int, state: TrainerState):
    device = cfg.device
    A.to(device)
    E.to(device)
    # Keep raw refs; compile for forward
    A_raw = A
    E_raw = E
    A = torch.compile(A_raw, dynamic=True)
    E = torch.compile(E_raw, dynamic=True)
    for p in E.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(A.parameters(), lr=cfg.lr_a, betas=cfg.betas, weight_decay=cfg.wd)
    sched = WarmupCosine(opt, warmup=cfg.warmup, max_steps=steps, base_lr=cfg.lr_a)
    it = iter(train_loader)
    pbar = tqdm(range(1, steps + 1), desc="Stage C (Planner A)")

    # Optional one-time calibration of A.head.bias from teacher frequencies
    if cfg.prior_calibrate_bias:
        try:
            _calibrate_planner_bias_from_teacher(cfg, A_raw, E, train_loader, max_batches=cfg.prior_calibrate_batches)
            print("[Calib] Initialized Planner head bias from teacher code frequencies")
        except Exception as e:
            print(f"[Calib] Bias init skipped due to error: {e}")
    for step in pbar:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)
        p_ids = batch["prompt_ids"].to(device, non_blocking=True)
        y = batch["y_bytes"].to(device, non_blocking=True)
        K = int(batch["K"])
        with torch.no_grad():
            _, z_idx, _, _ = E(y, K, training=False)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cfg.bf16):
            z_logits = A(p_ids, K)
            # Hard CE target
            prior_ce = F.cross_entropy(
                z_logits.reshape(-1, cfg.codebook_size),
                z_idx.reshape(-1),
                reduction="mean",
                label_smoothing=float(getattr(cfg, "prior_label_smoothing", 0.0)),
            )
            prior = prior_ce
            # Optional KD with teacher soft distribution over codes
            kd_w = float(getattr(cfg, "prior_kd_weight", 0.0))
            if kd_w > 0.0:
                tau = float(getattr(cfg, "prior_kd_tau", 0.7))
                # Use E's pre-quantized latents to form distances to the codebook
                with torch.no_grad():
                    _, _, _, h_lat = E(y, K, training=False)
                    flat = h_lat.reshape(-1, h_lat.size(-1))  # [B*K, D]
                    emb = E_raw.vq.embed  # [C, D]
                    # Compute squared Euclidean distances
                    dist = (
                        flat.pow(2).sum(1, keepdim=True)
                        - 2 * flat @ emb.t()
                        + emb.pow(2).sum(1, keepdim=True).t()
                    )  # [B*K, C]
                    p_t = F.softmax(-dist / max(1e-6, tau), dim=1)  # teacher soft targets
                s_logprob = F.log_softmax(z_logits.reshape(-1, cfg.codebook_size) / max(1e-6, tau), dim=1)
                kd = F.kl_div(s_logprob, p_t, reduction="batchmean") * (tau * tau)
                prior = prior_ce + kd_w * kd
        opt.zero_grad(set_to_none=True)
        prior.backward()
        torch.nn.utils.clip_grad_norm_(A.parameters(), 1.0)
        opt.step()
        sched.step()
        pbar.set_postfix(prior=float(prior))

        if step % cfg.eval_every_c == 0 or step == steps:
            m = eval_stage_C(cfg, A, E, val_loader)
            print(f"[VAL C] prior_CE={m['val_prior_ce']:.4f} | acc={m['val_prior_acc']*100:.1f}%")
            if m["val_prior_ce"] < state.best_prior_ce:
                state.best_prior_ce = m["val_prior_ce"]
                Path("checkpoints").mkdir(parents=True, exist_ok=True)
                # Save planner without compile/DDP prefixes
                torch.save(safe_state_dict(A), "checkpoints/best_A_stageC.pt")
                print("  -> saved best Stage-C planner")


def train_stage_joint(cfg: Cfg, A: PlannerA, B: RealizerB, E: EncoderE, train_loader, val_loader, steps: int, state: TrainerState):
    device = cfg.device
    for p in E.parameters():
        p.requires_grad_(False)
    A.to(device)
    B.to(device)
    E.to(device)


    
    opt = torch.optim.AdamW(
        list(A.parameters()) + list(B.parameters()),
        lr=cfg.lr_b,
        betas=cfg.betas,
        weight_decay=cfg.wd,
    )
    sched = WarmupCosine(opt, warmup=cfg.warmup, max_steps=steps, base_lr=cfg.lr_b)
    it = iter(train_loader)
    pbar = tqdm(range(1, steps + 1), desc="Stage D (Joint)")
    for step in pbar:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)
        p_ids = batch["prompt_ids"].to(device, non_blocking=True)
        y = batch["y_bytes"].to(device, non_blocking=True)
        lengths = batch["lengths"].to(device)
        K = int(batch["K"])

        with torch.no_grad():
            _, z_idx_t, _, _ = E(y, K, training=False)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cfg.bf16):
            z_logits = A(p_ids, K)
            z_idx_s = z_logits.argmax(dim=-1)
            logits_s, cov_s = B(y, z_idx_s)
            mask = mask_from_lengths(lengths, y.size(1))
            recon_s, loss_sum_s, tok_s = masked_char_ce(logits_s, y[:, 1:], mask)
            logits_t, cov_t = B(y, z_idx_t)
            recon_t, loss_sum_t, tok_t = masked_char_ce(logits_t, y[:, 1:], mask)
            cov_loss = (coverage_loss(cov_s) + coverage_loss(cov_t)) * 0.5
            prior = F.cross_entropy(z_logits.reshape(-1, cfg.codebook_size), z_idx_t.reshape(-1))
            loss = (
                cfg.w_recon * (0.5 * recon_s + 0.5 * recon_t)
                + cfg.w_prior * prior
                + cfg.w_cov * cov_loss
            )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(A.parameters()) + list(B.parameters()), 1.0)
        opt.step()
        sched.step()
        pbar.set_postfix(
            loss=float(loss),
            recon_s=float(recon_s),
            recon_t=float(recon_t),
            prior=float(prior),
            cov=float(cov_loss),
        )

        if step % cfg.eval_every_b == 0 or step == steps:
            m = eval_joint(cfg, A, B, E, val_loader)
            print(
                "[VAL JOINT] PPL_teacher="
                f"{m['val_ppl_teacher']:.2f} | PPL_student={m['val_ppl_student']:.2f} | "
                f"prior_CE={m['val_prior_ce']:.4f}"
            )
            if m["val_ppl_student"] < state.best_joint_ppl:
                state.best_joint_ppl = m["val_ppl_student"]
                Path("checkpoints").mkdir(parents=True, exist_ok=True)
                torch.save(safe_state_dict(A), "checkpoints/best_A_joint.pt")
                torch.save(safe_state_dict(B), "checkpoints/best_B_joint.pt")
                print("  -> saved best Joint A/B")
