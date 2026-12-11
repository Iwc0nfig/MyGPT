<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=200&section=header&text=my_gpt&fontSize=64&fontColor=ffffff&fontAlignY=38&desc=Plan%20first.%20Then%20write.&descAlignY=60&descSize=20" alt="my_gpt" width="100%"/>

**A two-stage language model: a _Planner_ sketches the idea as discrete codes, and a byte-level _Realizer_ writes the text.**

<p>
  <img src="https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.5+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/CUDA-bf16-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA"/>
  <img src="https://img.shields.io/badge/Data-Parquet-50ABF1?style=for-the-badge&logo=apacheparquet&logoColor=white" alt="Parquet"/>
  <img src="https://img.shields.io/badge/Status-Research-8A2BE2?style=for-the-badge" alt="Status"/>
</p>

[Idea](#-the-idea) •
[Architecture](#-architecture) •
[Pipeline](#-pipeline) •
[Quick start](#-quick-start) •
[Training](#-training-stages) •
[Generation](#-generation) •
[Diagnostics](#-diagnostics)

</div>

---

## 💡 The idea

Most language models decide the _what_ and the _how_ in the same token-by-token loop. **MyGPT** splits them:

<table>
<tr>
<td width="33%" align="center">

### 🧭 Plan
The **Planner (A)** reads the prompt and predicts **K discrete codes** in one shot, a compact outline of what comes next.

</td>
<td width="33%" align="center">

### 📖 Codebook
An **Encoder (E)** learns a **VQ codebook** from real text: each code summarises roughly 64 characters of target text.

</td>
<td width="33%" align="center">

### ✍️ Realize
The **Realizer (B)** writes the output **byte by byte**, cross-attending to the plan codes the whole way.

</td>
</tr>
</table>

> The Encoder is the **teacher**: it shows what good plans look like. The Planner is the **student**: it learns to predict those plans from the prompt alone, so at inference time the Encoder isn't needed.

---

## 🏗 Architecture

```mermaid
flowchart LR
    subgraph TRAIN["🎓 Training only"]
        direction TB
        T["Target text<br/><i>bytes</i>"] --> E["Encoder E<br/>4 × Transformer<br/>+ attention pooling"]
        E --> VQ[("VQ-EMA codebook<br/>256 codes")]
    end

    P["Prompt<br/><i>SentencePiece</i>"] --> A["Planner A<br/>Transformer + slot queries<br/>(non-autoregressive)"]
    A -->|"K plan codes"| B["Realizer B<br/>byte decoder<br/>+ cross-attention to codes"]
    VQ -. "teacher codes" .-> A
    VQ -. "teacher codes" .-> B
    B --> O["Generated text<br/><i>UTF-8 bytes</i>"]

    classDef model fill:#203a43,stroke:#2c5364,color:#fff;
    classDef io fill:#f4f4f4,stroke:#999,color:#222;
    class E,A,B model;
    class T,P,O io;
```

| Module | Input | Output | Key details |
|:--|:--|:--|:--|
| **Encoder E** | target bytes | K quantized codes | 4 Transformer blocks, per-window attentive pooling, slot bias, `VectorQuantEMA` with dead-code refresh |
| **Planner A** | prompt subwords | K × codebook logits | Learnable slot queries (DETR-style) + 2 causal slot blocks; predicts all K codes at once |
| **Realizer B** | bytes + codes | next-byte logits (256) | Causal self-attention on bytes, cross-attention to codes, coverage score from the last layer |

<details>
<summary><b>📐 Default model sizes</b> (from <code>config.py</code>)</summary>

| | `d_model` | layers | heads | `d_ff` |
|:--|:-:|:-:|:-:|:-:|
| **Realizer B / Encoder E** | 512 | 6 (E: 4) | 8 | 2048 |
| **Planner A** | 512 | 4 + 2 slot | 8 | 2048 |
| **Codebook** | 256 codes | | | |
| **Sequence** | ≤ 512 prompt subwords · ≤ 16 codes · 64 chars/code · ≤ 1024 bytes | | | |

Bigger settings (768 / 12 layers / 1024 codes) are left as comments next to each value.
</details>

---

## 🔄 Pipeline

```mermaid
flowchart LR
    HF[("🤗 HF dataset")] --> I["<b>ingest</b><br/>clean + filter"]
    I --> D["<b>dedup</b><br/>MinHash LSH"]
    D --> PR["<b>pairs</b><br/>prompt → target"]
    PR --> S["<b>spm</b><br/>SentencePiece"]
    PR --> ST["<b>stats</b>"]
    S --> TR["<b>train.py</b><br/>B → C → Joint"]
    PR --> TR
    TR --> G["<b>gen.py</b><br/>generate"]
    TR --> DG["<b>diagnostics.py</b>"]
```

Each paragraph is split roughly **40 / 60** at a sentence boundary: the first 40% becomes the **prompt**, the rest becomes the **target** (300–800 chars). The number of plan codes `K` is estimated from the target length.

---

## 🚀 Quick start

### 1 · Install

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch pyarrow pandas sentencepiece datasets datasketch regex tqdm numpy pysbd
```

> [!NOTE]
> Requires **PyTorch ≥ 2.5** (uses `torch.nn.attention.sdpa_kernel` and `torch.compile`). Training expects a CUDA GPU; defaults were tuned on a 20 GB RTX 4000 Ada SFF.

### 2 · Build the corpus

```powershell
# Download and clean (FineWeb by default; --max_docs keeps it small)
python prep_corpus.py ingest --out_dir data/clean --max_docs 200000

# Remove near-duplicates
python prep_corpus.py dedup --in_glob "data/clean/clean_*.parquet" --out_dir data/dedup

# Make (prompt, target) pairs
python prep_corpus.py pairs --in_path data/dedup/clean_dedup.parquet --out_dir data/pairs --chars_per_code 64 --max_codes 16

# Train the prompt tokenizer
python prep_corpus.py spm --pairs_glob "data/pairs/pairs_*.parquet" --out_dir data/spm --vocab_size 16000

# Sanity-check lengths and K
python prep_corpus.py stats --pairs_glob "data/pairs/pairs_*.parquet"
```

<details>
<summary><b>🧹 What the cleaning step filters</b></summary>

- Unicode NFKC normalisation and whitespace cleanup
- English heuristic (letter ratio + stop-word check)
- Length window (`--min_chars 256`, `--max_chars 6000`)
- At least 100 letters, punctuation ≤ 20%
- Drops pages containing “copyright” / “all rights reserved”
- Near-duplicate removal with MinHash LSH (`--threshold 0.82`, 5-word shingles); keeps the highest-scoring doc per cluster
</details>

### 3 · Train

```powershell
python train.py --pairs_glob "data/pairs/pairs_*.parquet" --spm_path data/spm/spm16000.model --bf16
```

### 4 · Generate

```powershell
python gen.py
```

---

## 🎓 Training stages

```mermaid
flowchart LR
    B["<b>Stage B</b><br/>Encoder E + Realizer B<br/><i>learn the codebook</i>"]
    C["<b>Stage C</b><br/>Planner A<br/><i>predict the teacher's codes</i>"]
    J["<b>Joint</b><br/>A + B together<br/><i>close the student gap</i>"]
    B -->|"best_E/B_stageB.pt"| C -->|"best_A_stageC.pt"| J -->|"final_*.pt"| Done(("✅"))
```

| Stage | Trains | Objective | Default steps |
|:--|:--|:--|:-:|
| **B** | E + B | Byte reconstruction from E's codes + VQ commitment + codebook-usage entropy + coverage | 10 000 |
| **C** | A (E frozen) | Cross-entropy to teacher codes, label smoothing, KD to the teacher's soft code distribution; head bias calibrated from code frequencies | 8 000 |
| **Joint** | A + B | Reconstruction from **both** student and teacher codes + prior loss + coverage | 8 000 |

<details>
<summary><b>🛡 Codebook anti-collapse tricks</b></summary>

VQ codebooks like to collapse onto a few codes. Stage B fights that with:

- **EMA decay warm-up**: `0.90` for the first 3 000 steps, then `0.995`
- **Commitment warm-up**: β ramps from `0.05` to `0.12` over 2 000 steps
- **Dead-code refresh**: underused codes are re-seeded from recent encoder latents, with a short "booster" window that refreshes more aggressively
- **Usage entropy loss**: a differentiable nudge towards using the whole codebook
- **Random code dropout** in the Realizer, so it can't rely on any single code
</details>

<details>
<summary><b>⚙️ Run a single stage</b></summary>

| Flag | Effect |
|:--|:--|
| `--skip_stage_b` | Start from Stage C |
| `--only_stage_c` | Train only the Planner (pair with `--load_E`) |
| `--skip_joint` | Stop after Stage C |
| `--only_joint` | Load the best Stage B/C checkpoints and run Joint only |
| `--load_E` / `--load_A` / `--load_B` | Resume from specific checkpoints |
| `--steps_b` / `--steps_c` / `--steps_joint` | Steps per stage |
| `--batch_size_b` / `--batch_size_c` | Batch size per stage |

```powershell
# Example: retrain only the Planner on top of an existing Encoder
python train.py --pairs_glob "data/pairs/pairs_*.parquet" --spm_path data/spm/spm16000.model --bf16 --only_stage_c --load_E checkpoints/best_E_stageB.pt
```
</details>

---

## ✨ Generation

`gen.py` loads the best available checkpoints (joint → final → per-stage), plans `K` codes from the prompt, then decodes bytes.

```python
text = generate(
    A, B, sub,
    "Eiffel Tower is one of the most famous landmarks in .",
    K=16,
    greedy=False,             # nucleus sampling over bytes
    temperature=0.7, top_p=0.9,
    repetition_penalty=1.15,
    no_repeat_ngram_size=3,
    sample_codes=True,        # sample the plan too, for variety
    code_temperature=0.8, code_top_p=0.95,
    max_len=300,
)
```

| Knob | Controls |
|:--|:--|
| `K` | How many plan codes, so roughly how long and detailed the output is |
| `sample_codes`, `code_temperature`, `code_top_p` | How creative the **plan** is |
| `greedy`, `temperature`, `top_p` | How creative the **wording** is |
| `repetition_penalty`, `no_repeat_ngram_size` | Loop and repetition control |
| `stop_on_period`, `min_len_for_stop` | Stop at the first `.` after a minimum length |

> [!TIP]
> `gen.py` and `diagnostics.py` have their data paths at the top of the file. Point `pairs_glob` and `spm_path` at your own data before running them.

---

## 📊 Diagnostics

```powershell
python diagnostics.py
```

Reports how well each part is doing:

| Metric | Meaning |
|:--|:--|
| **Teacher BPC / PPL** | Realizer quality with the Encoder's _ideal_ codes |
| **Student BPC / PPL** | Realizer quality with the Planner's _predicted_ codes |
| **Gap ×** | Student PPL ÷ teacher PPL: how much the plan costs you (1.0 = perfect planner) |
| **Planner CE / top-1 acc** | How often the Planner picks the teacher's code |
| **Codebook utilisation / perplexity** | How much of the codebook is actually used |

---

## 📁 Project layout

```text
my_gpt/
├── 📄 config.py          # all hyperparameters (Cfg dataclass)
├── 🧠 models.py          # EncoderE, PlannerA, RealizerB, VectorQuantEMA
├── 🔁 train.py           # CLI entry point: stage orchestration
├── 🏋️ train_loops.py     # Stage B / C / Joint loops + eval
├── 📦 data.py            # bucketed Parquet loader (batches by K)
├── 🔤 tokenizers.py      # byte tokenizer + SentencePiece wrapper
├── 📉 losses.py          # masked byte CE, coverage, InfoNCE
├── 📈 schedulers.py      # warm-up + cosine LR
├── 💾 checkpoint.py      # load/save that handles torch.compile prefixes
├── ✨ gen.py             # generation script
├── 📊 diagnostics.py     # teacher/student/codebook metrics
├── 🛠 prep_corpus.py      # data CLI entry point
└── 📂 prep_corpus/
    ├── ingest.py          # download + clean
    ├── dedup.py           # MinHash LSH dedup
    ├── pairs.py           # prompt/target pairs
    ├── spm.py             # SentencePiece training
    ├── stats.py           # dataset stats
    └── utils.py           # shared text helpers
```

---

<div align="center">

**Built with 🔥 PyTorch on a single GPU.**

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2c5364,50:203a43,100:0f2027&height=100&section=footer" width="100%" alt=""/>

</div>
