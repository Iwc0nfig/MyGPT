# diagnostics.py
import math, glob, torch, pyarrow.parquet as pq
from train import Cfg, SubwordTok, EncoderE, RealizerB, PlannerA
from checkpoint import load_weights

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
cfg = Cfg(pairs_glob='data_wt103/pairs/pairs_*.parquet', spm_path='data_wt103/spm/spm8000.model')
sub = SubwordTok(cfg.spm_path)

E = EncoderE(cfg).to(DEVICE).eval()
B = RealizerB(cfg).to(DEVICE).eval() 
A = PlannerA(cfg, sub).to(DEVICE).eval()

load_weights(E, 'checkpoints/best_E_stageB.pt', device=DEVICE)
load_weights(B, 'checkpoints/best_B_joint.pt', device=DEVICE)
load_weights(A, 'checkpoints/best_A_joint.pt', device=DEVICE)

def iter_pairs(n=512):
    files = sorted(glob.glob(cfg.pairs_glob))
    for f in files:
        t = pq.read_table(f, columns=['prompt_text','target_text']).to_pydict()
        for p,tg in zip(t['prompt_text'], t['target_text']):
            y = torch.tensor([list(tg.encode('utf-8'))], dtype=torch.long, device=DEVICE)
            p_ids = torch.tensor([sub.encode(p, cfg.max_prompt_subwords)], dtype=torch.long, device=DEVICE)
            yield p_ids, y

# 1) Teacher PPL (B with E’s codes)
def teacher_ppl(max_batches=64, K=12):
    tot_nll=0; tot_tok=0
    with torch.no_grad():
        for i,(p_ids,y) in enumerate(iter_pairs()):
            if i>=max_batches: break
            _, z_idx, _ = E(y, K, training=False)
            logits,_ = B(y, z_idx)                   # [1,T-1,256]
            tgt = y[:,1:]
            nll = torch.nn.functional.cross_entropy(
                logits.reshape(-1,256), tgt.reshape(-1), reduction='sum'
            )
            tot_nll += nll.item(); tot_tok += tgt.numel()
    bpc = (tot_nll / tot_tok) / math.log(2); ppl = math.exp(tot_nll / tot_tok)
    return bpc, ppl

# 3) Planner alignment (CE + top-1 acc)
def planner_metrics(max_batches=64, K=12):
    import torch.nn.functional as F
    tot_ce=0; tot_pos=0; correct=0
    with torch.no_grad():
        for i,(p_ids,y) in enumerate(iter_pairs()):
            if i>=max_batches: break
            _, z_idx_T, _ = E(y, K, training=False)
            z_logits = A(p_ids, K)                   # [1,K,C]
            ce = F.cross_entropy(z_logits.view(-1, cfg.codebook_size),
                                 z_idx_T.view(-1), reduction='sum')
            tot_ce += ce.item(); tot_pos += K
            correct += (z_logits.argmax(-1) == z_idx_T).sum().item()
    return (tot_ce/tot_pos, correct/(tot_pos))

# 4) Student PPL (A→B) and gap ratio
def student_ppl(max_batches=64, K=12):
    tot_nll=0; tot_tok=0
    with torch.no_grad():
        for i,(p_ids,y) in enumerate(iter_pairs()):
            if i>=max_batches: break
            z_idx_S = A(p_ids, K).argmax(-1)
            logits,_ = B(y, z_idx_S)
            tgt = y[:,1:]
            nll = torch.nn.functional.cross_entropy(
                logits.reshape(-1,256), tgt.reshape(-1), reduction='sum'
            )
            tot_nll += nll.item(); tot_tok += tgt.numel()
    bpc = (tot_nll / tot_tok) / math.log(2); ppl = math.exp(tot_nll / tot_tok)
    return bpc, ppl

# 5) Codebook usage (dead-code rate & perplexity over E’s assignments)
def codebook_stats(max_batches=256, K=12):
    import numpy as np
    counts = torch.zeros(cfg.codebook_size, dtype=torch.long)
    with torch.no_grad():
        for i,(_,y) in enumerate(iter_pairs()):
            if i>=max_batches: break
            _, z_idx, _ = E(y, K, training=False)
            for c in z_idx.view(-1).tolist():
                counts[c]+=1
    used = (counts>0).sum().item()/cfg.codebook_size
    p = (counts / counts.sum().clamp_min(1)).float()
    H = -(p[p>0]*p[p>0].log()).sum().item()
    ppl = math.exp(H)
    return {"utilization": used, "code_perplexity": ppl}

if __name__ == "__main__":
    b_bpc, b_ppl = teacher_ppl(); s_bpc, s_ppl = student_ppl()
    ce, acc = planner_metrics(); stats = codebook_stats()
    print(f"Teacher  BPC={b_bpc:.3f}  PPL={b_ppl:.2f}")
    print(f"Student  BPC={s_bpc:.3f}  PPL={s_ppl:.2f}  (gap x{(s_ppl/max(1e-9,b_ppl)):.2f})")
    print(f"Planner  prior_CE={ce:.3f}  top1_acc={acc*100:.1f}%")
    print(f"Codebook utilization={stats['utilization']*100:.1f}%  perplexity={stats['code_perplexity']:.1f}")
