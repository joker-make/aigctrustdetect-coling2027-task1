# AIGCTrustDetect @ COLING 2027 Shared Task 1 — Reproducibility Package

Official reproducibility repository for **Shared Task 1: Multilingual LLM-Generated Text Detection** (3-way classification: `0` = Human-Written Text [HWT], `1` = LLM-Generated Text [LGT], `2` = Human-Written Text Subsequently Refined by an LLM [HLT]) at **AIGCTrustDetect @ COLING 2027**.

## Method Overview

Our system is a **multi-family frozen-embedding high-layer LoRA ensemble** designed specifically for zero-shot cross-lingual and out-of-distribution (OOD) generalization using **only the official `train.json` dataset** and augmentations derived from it:

1. **Group-Disjoint Official Split & Cleaning**: Splits the 19,200 official groups (57,600 texts across Arabic, Chinese, English, French, German, and Portuguese) strictly by `group_id` into 80% train (15,068 cleaned triples), 10% dev (1,920 triples / 5,760 texts), and 10% holdout (1,920 triples / 5,760 texts).
2. **Frozen-Embedding High-Layer LoRA + Top-4 L2-Normalized Mean Pooling**:
   - Freezes all token embeddings and the lower ~60% of transformer layers to preserve pretrained multilingual alignment across unseen scripts and domains.
   - Injects low-rank LoRA adapters into the top ~40% of transformer layers across complementary pretrained model families:
     - **Qwen2.5-7B** (7.6B causal decoder, per-channel INT8 weight-only frozen layers + BF16 LoRA)
     - **Qwen3-4B** (4.0B causal decoder, both 384-token and 640-token Attn+MLP long-context variants)
     - **EuroLLM-1.7B** (1.7B multilingual European causal decoder)
     - **EuroBERT-2.1B** (2.1B bidirectional multilingual encoder, 512-token context)
   - Uses L2-normalized masked mean pooling over the top 4 transformer layers with learnable softmax layer weights.
3. **OOD-Aware Multi-Objective Training (v3)**:
   - Language-balanced matched-triple mini-batches (`HWT`, `LGT`, `HLT` from the same `group_id`).
   - Synchronous de-ecommerce template normalization (50%), synchronous Markdown/list formatting removal (30%), and synchronous relative-position / short-excerpt window cropping (20%).
   - Joint objective: length-aware label-smoothed 3-class cross-entropy (`1 + 2/sqrt(L)`), group-internal `HWT`-vs-`HLT` pairwise margin ranking loss, auxiliary edit-share regression head (`0.0` for HWT, exact `HWT`/`HLT` edit ratio for HLT, `1.0` for LGT), V-REx cross-language risk variance penalty, and cross-language edit-midpoint zero-centering alignment.
4. **Strict Single-Document Multi-Window Inference & Source-Dev Calibration**:
   - Up to 4 deterministic windows (`head`, `1/3`, `2/3`, `tail`) per input text, covering up to 2,560 tokens with zero cross-sample interaction.
   - Source-dev-only edit-axis midpoint centering (`z_2 - z_0`) and standard-deviation scaling followed by family-balanced equal-weight logit averaging.

## Official Datasets (Not Included in Repo)

Per competition rules, dataset copies are not uploaded here. Download the official uncompressed UTF-8 JSON files directly from the task GitHub Releases:

- **Training set (`train.json`)**: https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-training-v1/train.json
- **Phase 1 test set (`testp1.json`)**: https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase1-v1/testp1.json
- **Phase 2 test set (`testp2.json`)**: https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase2-v1/testp2.json

Place the downloaded files under `./data/` (e.g., `./data/train.json`, `./data/testp2.json`).

## Environment Setup

Tested on Python 3.11.15, CUDA 12.x, single NVIDIA RTX 4070 Ti SUPER (16 GB VRAM):

```bash
conda create -n aigctrustdetect python=3.11 -y
conda activate aigctrustdetect
pip install -r requirements.txt
```

## Reproduction Steps

### 1. Prepare Group-Disjoint Official Splits & Training-Only Augmentation
```bash
python src/prepare_data.py --train-json data/train.json --out-dir work/splits
```

### 2. Train Multi-Family Frozen-Embedding LoRA Models
```bash
# 7.6B Qwen2.5-7B (INT8-frozen base + BF16 LoRA r=16)
python src/train_lora.py --backbone qwen25-7b --splits-dir work/splits --out-dir work/checkpoints --epochs 1.5 --r 16 --seed 202731

# 4.0B Qwen3-4B standard window (384 tok, Attn LoRA r=12)
python src/train_lora.py --backbone qwen3-4b-long --splits-dir work/splits --out-dir work/checkpoints --epochs 2.0 --r 12 --seed 202721

# 4.0B Qwen3-4B v3 long window (640 tok, Attn+MLP LoRA r=12, edit-share + format-strip + length-weight)
python src/train_lora.py --backbone qwen3-4b-v3 --splits-dir work/splits --out-dir work/checkpoints --epochs 2.0 --r 12 --seed 202751

# 1.7B EuroLLM-1.7B (384 tok, Attn LoRA r=12)
python src/train_lora.py --backbone eurollm-1.7b --splits-dir work/splits --out-dir work/checkpoints --epochs 2.0 --r 12 --seed 202711

# 2.1B EuroBERT-2.1B bidirectional encoder (512 tok, Attn+MLP LoRA r=12, edit-share + format-strip)
python src/train_lora.py --backbone eurobert-2.1b --splits-dir work/splits --out-dir work/checkpoints --epochs 2.0 --r 12 --seed 202761
```

### 3. Run Phase 2 Single-Document Inference & Packaging
```bash
python src/infer_phase2.py \
  --test-json data/testp2.json \
  --splits-dir work/splits \
  --checkpoints-dir work/checkpoints \
  --report-pdf technical_report.pdf \
  --github-url https://github.com/joker-make/aigctrustdetect-coling2027-task1 \
  --out-dir work/phase2_submission
```

This script verifies:
- Exact single-document vs. batched determinism (`argmax` 100% identical across spot-checked inputs),
- Exact 1,000 ID preservation and integer `{0, 1, 2}` label schema,
- Exact 3-file root structure inside `submission.zip` (`prediction.json`, `technical_report.pdf`, `github_url.txt`).

## Compliance Statement

- **Official training data only**: All models, augmentations, and edit-axis calibration constants are derived strictly from the official `train.json`. No external labeled or unlabeled training datasets were introduced.
- **One text per prediction**: Every Phase 2 prediction is produced independently from its single input text. No test-set statistics, cross-test comparison, group reconstruction, retrieval, or test-time adaptation are used.

## Repository Contents

- `technical_report.pdf` — System technical report (identical to the copy included in Phase 2 `submission.zip`).
- `src/` — Standalone data preparation, training, ensemble evaluation, and Phase 2 inference/verification scripts.
- `scripts/` — End-to-end reproduction scripts (`run_all.sh` and `run_all.ps1`).
- `requirements.txt` — Python package requirements.
