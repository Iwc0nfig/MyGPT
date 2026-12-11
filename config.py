from dataclasses import dataclass
from typing import Tuple


@dataclass
class Cfg:
    pairs_glob: str = "data/pairs/pairs_*.parquet"
    spm_path: str = "data/spm/spm16000.model"

    # split
    val_pct: int = 10                  # % of pairs for validation
    split_seed: int = 17              # seed for hashing split
    eval_every_b: int = 1000            # steps between evals
    eval_every_c: int = 1000            # steps between evals

    # sequence / codes
    max_prompt_subwords: int = 512
    max_codes: int = 16 #32
    chars_per_code: int = 64
    max_chars_cap: int = 1024

    # model sizes small/medium
    d_model_B: int = 512 #768
    n_layers_B: int = 6 #12 
    n_heads_B: int = 8 #12
    d_ff_B: int = 2048 #3072
    d_model_A: int = 512 # 640
    n_layers_A: int = 4 #8
    n_heads_A: int = 8 #10
    d_ff_A: int = 2048 #2560
    codebook_size: int = 256 #1024

    # training
    batch_size_b: int = 24 #with have an ada rtx 4000 sff 20bg
    batch_size_c: int = 32
    steps_b: int = 10000
    steps_c: int = 8000
    steps_joint: int = 8000
    lr_b: float = 2e-4
    lr_a: float = 4e-4
    wd: float = 0.001
    betas: Tuple[float, float] = (0.9, 0.95)
    warmup: int = 1000
    bf16: bool = True
    device: str = "cuda"
    seed: int = 42

    # loss weights
    w_recon: float = 1.0
    w_vq: float = 1.0
    w_prior: float = 0.5
    w_cov: float = 0.05
    w_mi: float = 0.5
    w_usage: float = 1.0          # entropy nudge weight


    # VQ anti-collapse knobs
    vq_decay_initial: float = 0.90     # warmup decay
    vq_decay_final: float = 0.995       # steady-state decay
    vq_decay_warmup_steps: int = 3000  # steps to use initial decay
    vq_refresh_every: int = 100        # how often to refresh dead codes (temporary booster)
    vq_refresh_frac: float = 0.25      # cap fraction of codebook refreshed per sweep (temporary booster)
    vq_beta: float = 0.12
    vq_beta_initial: float = 0.05      # commit warmup start value
    vq_beta_warmup_steps: int = 2000   # steps to ramp beta to vq_beta
    vq_min_count: float = 2.0          # usage threshold for 'dead'
    vq_min_usage_ratio: float = 0.0    # min share of assignments before a code is 'dead' (temporary booster)
    vq_temp: float = 1.0               # temperature for soft assignment in usage loss
    
    # Booster window (auto-revert)
    vq_booster_steps: int = 1500    # steps to apply boosted refresh settings (full Stage-B default)
    vq_refresh_every_base: int = 200
    vq_refresh_frac_base: float = 0.125
    vq_min_usage_ratio_base: float = 1e-4
    vq_refresh_every_boost: int = 100
    vq_refresh_frac_boost: float = 0.25
    vq_min_usage_ratio_boost: float = 0.0

    # Stage-C (Planner) helpers
    prior_calibrate_bias: bool = True        # initialize A.head.bias from teacher code frequencies
    prior_calibrate_batches: int = 256        # how many train batches to estimate frequencies
    prior_label_smoothing: float = 0.05       # label smoothing in prior CE (e.g., 0.05)
    prior_kd_weight: float = 0.5           # optional KD weight to match teacher soft distribution over codes
    prior_kd_tau: float = 0.7               # KD temperature for teacher/student (0.5-1.0 typical)
