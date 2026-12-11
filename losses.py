import torch
import torch.nn as nn
import torch.nn.functional as F


def mask_from_lengths(lengths: torch.Tensor, T: int):
    # lengths = actual char lengths per sample
    # output mask for y[:,1:] of shape [B, T-1]
    B = lengths.size(0)
    ids = torch.arange(T - 1, device=lengths.device).unsqueeze(0).expand(B, -1)
    return (ids < (lengths.unsqueeze(1) - 1)).float()


def masked_char_ce(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor):
    # logits: [B,T-1,256]; targets: [B,T-1]; mask: [B,T-1] in {0,1}
    loss_flat = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1), reduction="none")
    mask_flat = mask.reshape(-1)
    loss_sum = (loss_flat * mask_flat).sum()
    tok = mask_flat.sum().clamp_min(1.0)
    return loss_sum / tok, loss_sum.detach(), tok.detach()


def coverage_loss(coverage_scores: torch.Tensor):
    return ((1.0 - coverage_scores.clamp(0, 1)) ** 2).mean()


def infoNCE_codes_to_sent(z_emb_mean: torch.Tensor, s_emb: torch.Tensor, temp: float = 0.07):
    z = F.normalize(z_emb_mean, dim=-1)
    s = F.normalize(s_emb, dim=-1)
    logits = z @ s.t() / temp
    labels = torch.arange(z.size(0), device=z.device)
    return F.cross_entropy(logits, labels)


def sentence_embed_dummy(y_bytes: torch.LongTensor, emb: nn.Embedding):
    with torch.no_grad():
        return emb(y_bytes).mean(dim=1)
