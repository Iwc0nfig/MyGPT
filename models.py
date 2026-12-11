import math
from contextlib import contextmanager
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from config import Cfg


@contextmanager
def flash_attn_context():
    # Prefer Flash & Efficient, but ALWAYS allow MATH fallback (works for FP32/CPU)
    with sdpa_kernel(
        [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    ):
        yield


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x, offset=0):
        return x + self.pe[:, offset : offset + x.size(1), :]


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0, is_decoder=True):
        super().__init__()
        self.is_decoder = is_decoder
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def attn(self, x, attn_mask=None):
        B, L, _ = x.shape
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        with flash_attn_context():
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=self.is_decoder)
        return self.o_proj(out.transpose(0, 1).contiguous())

    def forward(self, x, attn_mask=None):
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, attn_mask))
        h = self.ln2(x)
        x = x + self.drop(self.ff(h))
        return x


class VectorQuantEMA(nn.Module):
    def __init__(self, n_codes: int, d_model: int, decay: float = 0.99, eps: float = 1e-5, beta: float = 0.25):
        super().__init__()
        self.n_codes, self.d, self.decay, self.eps, self.beta = n_codes, d_model, decay, eps, beta
        self.register_buffer("beta_t", torch.tensor(beta, dtype=torch.float32))
        self.register_buffer("decay_t", torch.tensor(decay, dtype=torch.float32))
        self.register_buffer("embed", torch.randn(n_codes, d_model))
        self.register_buffer("cluster_size", torch.zeros(n_codes))
        self.register_buffer("embed_avg", torch.randn(n_codes, d_model))
        self.register_buffer("usage_window", torch.zeros(n_codes))

    @torch.no_grad()
    def underused_mask(self, min_count: float = 1.0, min_usage_ratio: Optional[float] = None):
        usage = self.usage_window
        mask = usage < min_count
        if min_usage_ratio is not None:
            total = usage.sum()
            if total > 0:
                ratio = usage / total.clamp_min(1.0)
                mask |= ratio < min_usage_ratio
        return mask

    @torch.no_grad()
    def refresh_dead_codes(
        self,
        latents: torch.Tensor,
        min_count: float = 1.0,
        n_to_refresh: int = None,
        min_usage_ratio: Optional[float] = None,
    ):
        """
        Reinitialize unused/rare code vectors to recent encoder latents.
        latents: [N, d] recent encoder outputs (detached)
        min_count: codes with usage counts below this are considered 'dead'
        n_to_refresh: optional cap on how many to refresh this call
        min_usage_ratio: codes with usage share below this are considered 'dead'
        """
        if latents.dim() > 2:
            latents = latents.reshape(-1, latents.size(-1))
        dead_mask = self.underused_mask(min_count=min_count, min_usage_ratio=min_usage_ratio)
        dead_all = dead_mask.nonzero(as_tuple=True)[0]
        total_dead = int(dead_all.numel())
        if total_dead == 0 or latents.numel() == 0:
            return 0, total_dead
        if n_to_refresh is not None and total_dead > n_to_refresh:
            perm = torch.randperm(total_dead, device=dead_all.device)
            dead = dead_all[perm[:n_to_refresh]]
        else:
            dead = dead_all
        if dead.numel() == 0:
            return 0, total_dead
        idx = torch.randint(0, latents.size(0), (dead.numel(),), device=latents.device)
        repl = latents[idx].to(self.embed.dtype)
        self.embed[dead] = repl
        self.embed_avg[dead] = repl
        self.cluster_size[dead].fill_(min_count)
        # Only bump usage for refreshed codes; do not reset global window
        self.usage_window[dead].fill_(min_count)
        refreshed = int(dead.numel())
        return refreshed, total_dead

    @torch.no_grad()
    def _ema_update(self, flat_x, codes):
        one_hot = F.one_hot(codes, self.n_codes).type_as(flat_x)
        cluster_size = one_hot.sum(0).to(self.cluster_size.dtype)
        embed_sum = (one_hot.t() @ flat_x).to(self.embed_avg.dtype)
        self.usage_window.add_(cluster_size)
        # Use tensor buffer decay_t to avoid Dynamo recompiles when decay changes
        self.cluster_size.mul_(self.decay_t).add_(cluster_size * (1.0 - self.decay_t))
        self.embed_avg.mul_(self.decay_t).add_(embed_sum * (1.0 - self.decay_t))
        n = self.cluster_size.sum()
        cluster_size = ((self.cluster_size + self.eps) / (n + self.n_codes * self.eps)) * n
        embed_normalized = self.embed_avg / cluster_size.unsqueeze(1)
        self.embed.data.copy_(embed_normalized)

    def forward(self, x: torch.Tensor, training: bool = True):
        B, K, D = x.shape
        flat = x.reshape(B * K, D)
        with torch.no_grad():
            dist = (
                flat.pow(2).sum(1, keepdim=True)
                - 2 * flat @ self.embed.t()
                + self.embed.pow(2).sum(1, keepdim=True).t()
            )
            codes = dist.argmin(dim=1)

        z_q = self.embed[codes].view(B, K, D)
        z_q_st = x + (z_q - x).detach()
        # **Only commitment to encoder; codebook updated by EMA**
        commit = self.beta_t * F.mse_loss(x, z_q.detach())

        if training:
            self._ema_update(flat, codes)

        return z_q_st, codes.view(B, K), commit


class DecoderBlockXAttn(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.d = d_model
        self.h = n_heads
        self.hd = d_model // n_heads

        # self-attn (chars->chars)
        self.q_proj_self = nn.Linear(d_model, d_model)
        self.k_proj_self = nn.Linear(d_model, d_model)
        self.v_proj_self = nn.Linear(d_model, d_model)
        self.o_proj_self = nn.Linear(d_model, d_model)

        # cross-attn (chars->codes)
        self.q_proj_cross = nn.Linear(d_model, d_model)
        self.k_proj_cross = nn.Linear(d_model, d_model)
        self.v_proj_cross = nn.Linear(d_model, d_model)
        self.o_proj_cross = nn.Linear(d_model, d_model)

        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def _sdpa(self, q, k, v, is_causal: bool, attn_mask=None):
        with flash_attn_context():
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        return out

    def cross_attn_with_weights(self, q, k, v, attn_mask_bool):
        B, Lq, d = q.shape
        Lk = k.size(1)
        h = self.h
        hd = d // h

        def split(x, L):
            return x.view(B, L, h, hd).transpose(1, 2)

        qh = split(q, Lq)
        kh = split(k, Lk)
        vh = split(v, Lk)
        scores = (qh @ kh.transpose(-2, -1)) / math.sqrt(hd)
        if attn_mask_bool is not None:
            scores = scores.masked_fill(attn_mask_bool, float("-inf"))
        attn = scores.softmax(dim=-1)
        out = attn @ vh
        out = out.transpose(1, 2).reshape(B, Lq, d)
        return out, attn.mean(dim=1)

    def forward(
        self,
        x_chars,
        z_codes,
        code_pad_mask: Optional[torch.Tensor] = None,
        return_cross_attn=False,
    ):
        B, T, _ = x_chars.shape
        K = z_codes.size(1)

        # Self-attn (causal) on chars
        h = self.ln1(x_chars)
        sa = self._sdpa(self.q_proj_self(h), self.k_proj_self(h), self.v_proj_self(h), is_causal=True, attn_mask=None)
        x = x_chars + self.drop(self.o_proj_self(sa))

        # Cross-attn (chars query -> code memory)
        h2 = self.ln2(x)
        q, k, v = self.q_proj_cross(h2), self.k_proj_cross(z_codes), self.v_proj_cross(z_codes)

        attn_mask_sdpa = None
        attn_mask_weights = None
        if code_pad_mask is not None:
            base_mask = (~code_pad_mask.bool()).unsqueeze(1)
            attn_mask_sdpa = base_mask.expand(B, T, K)
            attn_mask_weights = attn_mask_sdpa.unsqueeze(1)

        if return_cross_attn:
            ca, attn_mean = self.cross_attn_with_weights(q, k, v, attn_mask_weights)
        else:
            ca = self._sdpa(q, k, v, is_causal=False, attn_mask=attn_mask_sdpa)
            attn_mean = None

        x = x + self.drop(self.o_proj_cross(ca))
        x = x + self.drop(self.ff(self.ln3(x)))
        return x, attn_mean


class RealizerB(nn.Module):
    """
    Char-level decoder conditioned on plan codes via CROSS-ATTENTION.
    forward(y_bytes, code_idx[, code_mask]) -> logits, coverage_scalar
    """

    def __init__(self, cfg: Cfg):
        super().__init__()
        d = cfg.d_model_B
        self.char_emb = nn.Embedding(256, d)
        self.code_emb = nn.Embedding(cfg.codebook_size, d)
        self.pos_chars = PositionalEncoding(d, max_len=cfg.max_chars_cap + 32)
        self.pos_codes = PositionalEncoding(d, max_len=cfg.max_codes + 8)
        self.blocks = nn.ModuleList(
            [DecoderBlockXAttn(d, cfg.n_heads_B, cfg.d_ff_B) for _ in range(cfg.n_layers_B)]
        )
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, 256)
        self.cfg = cfg

    def forward(
        self,
        y_bytes: torch.LongTensor,
        code_idx: torch.LongTensor,
        code_mask: Optional[torch.Tensor] = None,
    ):
        B, _ = y_bytes.shape
        # chars (teacher-forced, shifted)
        x = self.char_emb(y_bytes[:, :-1])
        x = self.pos_chars(x)
        # codes (memory)
        z = self.code_emb(code_idx)
        z = self.pos_codes(z)

        cross_attn_last = None
        for li, blk in enumerate(self.blocks):
            x, attn_mean = blk(x, z, code_pad_mask=code_mask, return_cross_attn=(li == len(self.blocks) - 1))
            if attn_mean is not None:
                cross_attn_last = attn_mean

        x = self.ln(x)
        logits = self.head(x)

        # coverage: mean attention over time to codes
        if cross_attn_last is not None:
            if code_mask is not None:
                denom = code_mask.sum(dim=1).clamp_min(1).unsqueeze(1)
                cov_per_code = (cross_attn_last.mean(dim=1) * code_mask.float()) / denom
            else:
                cov_per_code = cross_attn_last.mean(dim=1)
            cov_scalar = cov_per_code.mean(dim=1)
        else:
            cov_scalar = x.new_ones(B) * 0.5
        return logits, cov_scalar

class AttentionPool(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads=1, batch_first=True)
        self.ln_out = nn.LayerNorm(d_model)

    def forward(
        self,
        queries: torch.Tensor,              # [B, K, D]
        context: torch.Tensor,              # [B, T, D]
        key_padding_mask: Optional[torch.Tensor] = None,  # [B, T] (True = pad)
        attn_mask: Optional[torch.Tensor] = None,         # [K, T] or [B, K, T] (True = mask out)
    ) -> torch.Tensor:
        q = self.ln_q(queries)
        if attn_mask is not None and attn_mask.dim() == 3:
            # Per-sample masks: loop over batch (B is small in test)
            B = q.size(0)
            outs = []
            for b in range(B):
                qb = q[b : b + 1]
                cb = context[b : b + 1]
                kpm_b = None if key_padding_mask is None else key_padding_mask[b : b + 1]
                am_b = attn_mask[b]
                hb, _ = self.attn(
                    qb, cb, cb, key_padding_mask=kpm_b, attn_mask=am_b, need_weights=False
                )
                outs.append(hb)
            h = torch.cat(outs, dim=0)
        else:
            h, _ = self.attn(
                q,
                context,
                context,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                need_weights=False,
            )
        return self.ln_out(queries + h)
    

class EncoderE(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        d = cfg.d_model_B
        self.char_emb = nn.Embedding(256, d)
        self.pos = PositionalEncoding(d, max_len=cfg.max_chars_cap + 32)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d, cfg.n_heads_B, cfg.d_ff_B, is_decoder=False) for _ in range(4)]
        )
        # Pooling module: refines crude per-window queries via cross-attention to full context
        self.pool = AttentionPool(d)
        # Token scorer for per-window attentive pooling (no new hyperparams)
        self.pool_score = nn.Linear(d, 1)
        # Slot bias to break symmetry across K slots
        self.slot_bias = nn.Parameter(torch.zeros(1, cfg.max_codes, d))
        self.proj_latent = nn.Linear(d, d)
        self.vq = VectorQuantEMA(cfg.codebook_size, d, decay=cfg.vq_decay_final, beta=cfg.vq_beta)
        self.cfg = cfg

    def forward(self, y_bytes: torch.LongTensor, K: int, training: bool = True):
        B, T = y_bytes.shape
        x = self.pos(self.char_emb(y_bytes))
        for blk in self.blocks:
            x = blk(x, attn_mask=None)

        # Build key padding mask from padded bytes (0). Shape [B, T], True = ignore
        key_pad = (y_bytes == 0)

        # Create crude local queries via per-sample attentive pooling over K windows
        lengths = (y_bytes != 0).sum(dim=1)  # [B]
        Bsz, D = B, x.size(-1)
        crude_queries = x.new_empty(Bsz, K, D)
        attn_mask3d = torch.ones(Bsz, K, T, dtype=torch.bool, device=x.device)
        for bi in range(Bsz):
            Lb = int(lengths[bi].item())
            Lb = max(1, min(Lb, T))
            seg_b = torch.linspace(0, Lb, steps=K + 1, device=x.device).long()
            for ki in range(K):
                a = int(seg_b[ki].item())
                b_end = int(seg_b[ki + 1].item())
                if b_end <= a:
                    b_end = min(a + 1, Lb)
                chunk = x[bi, a:b_end, :]  # [l, D]
                if chunk.numel() == 0:
                    # fallback to zero if truly empty (should be rare)
                    crude_queries[bi, ki] = 0.0
                else:
                    scores = self.pool_score(chunk).squeeze(-1)  # [l]
                    alpha = torch.softmax(scores, dim=0)
                    crude_queries[bi, ki] = (alpha.unsqueeze(-1) * chunk).sum(dim=0)
                attn_mask3d[bi, ki, a:b_end] = False

        # Add per-slot bias to break symmetry
        crude_queries = crude_queries + self.slot_bias[:, :K, :]

        # Refine queries by attending to full context with pad + per-sample locality masks
        h = self.pool(crude_queries, x, key_padding_mask=key_pad, attn_mask=attn_mask3d)

        h = self.proj_latent(h)
        z_q, z_idx, vq_loss = self.vq(h, training=training)
        return z_q, z_idx, vq_loss, h


class PlannerA(nn.Module):
    def __init__(self, cfg: Cfg, sub):
        super().__init__()
        d = cfg.d_model_A
        self.emb = nn.Embedding(sub.vocab_size, d)
        self.pos = PositionalEncoding(d, max_len=cfg.max_prompt_subwords + 64)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d, cfg.n_heads_A, cfg.d_ff_A, is_decoder=True) for _ in range(cfg.n_layers_A)]
        )
        # Cross-attend K learnable slot queries to prompt features (DETR-style)
        self.pool = AttentionPool(d)
        # Lightweight slot decoder over K with causal self-attn to model inter-slot dependencies
        # Keeps Planner non-autoregressive at inference while capturing order structure
        self.slot_blocks = nn.ModuleList(
            [TransformerBlock(d, cfg.n_heads_A, cfg.d_ff_A, is_decoder=True) for _ in range(2)]
        )
        # Learnable queries for up to max_codes slots
        self.slot_queries = nn.Parameter(torch.randn(cfg.max_codes, d) * 0.01)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, cfg.codebook_size)
        self.cfg = cfg

    def forward(self, prompt_ids: torch.LongTensor, K: int):
        # Encode prompt tokens
        x = self.pos(self.emb(prompt_ids))
        for blk in self.blocks:
            x = blk(x)
        key_pad = (prompt_ids == 0)
        # Build per-slot queries and cross-attend to prompt representations
        B = x.size(0)
        q = self.slot_queries[:K].unsqueeze(0).expand(B, K, -1)
        h = self.pool(q, x, key_padding_mask=key_pad)
        # Causal self-attention across slots to encode sequential dependencies
        for blk in self.slot_blocks:
            h = blk(h)
        h = self.ln(h)
        logits = self.head(h)
        return logits
