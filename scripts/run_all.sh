#!/usr/bin/env bash
set -euo pipefail

# 1. Prepare strict group-disjoint official splits from official train.json
python src/prepare_data.py --train-json data/train.json --out-dir work/splits

# 2. Train multi-family frozen-embedding high-layer LoRA / top-layer FT models
python src/train_lora.py --backbone qwen25-7b       --splits-dir work/splits --out-dir work/checkpoints --epochs 1.5 --r 16 --seed 202731
python src/train_lora.py --backbone qwen3-4b-long   --splits-dir work/splits --out-dir work/checkpoints --epochs 2.0 --r 12 --seed 202721
python src/train_lora.py --backbone qwen3-4b-v3     --splits-dir work/splits --out-dir work/checkpoints --epochs 2.0 --r 12 --seed 202751
python src/train_lora.py --backbone eurollm-1.7b    --splits-dir work/splits --out-dir work/checkpoints --epochs 2.0 --r 12 --seed 202711
python src/train_lora.py --backbone eurollm-1.7b-v3 --splits-dir work/splits --out-dir work/checkpoints --epochs 1.5 --r 12 --seed 202781
python src/train_lora.py --backbone eurobert-2.1b   --splits-dir work/splits --out-dir work/checkpoints --epochs 2.0 --r 12 --seed 202761
python src/train_lora.py --backbone xlmr-large-v3   --splits-dir work/splits --out-dir work/checkpoints --epochs 2.0 --r 12 --seed 202771

# Optional: Unseen-script LOLO proxy experiment (Arabic held out)
python src/train_lora.py --backbone xlmr-large --holdout ar --splits-dir work/splits --out-dir work/checkpoints --epochs 1.5 --r 8 --seed 202709

# 3. Evaluate source-dev-calibrated 7-model 5-family ensemble on official dev/holdout
python src/eval_ensemble.py \
  --splits-dir work/splits \
  --checkpoints-dir work/checkpoints \
  --models qwen3-4b-v3 eurollm-1.7b-v3 qwen25-7b qwen3-4b-long eurollm-1.7b xlmr-large-v3 eurobert-2.1b

# 4. Run strict single-document Phase 2 inference & build 3-file submission.zip
python src/infer_phase2.py \
  --test-json data/testp2.json \
  --splits-dir work/splits \
  --checkpoints-dir work/checkpoints \
  --models qwen3-4b-v3 eurollm-1.7b-v3 qwen25-7b qwen3-4b-long eurollm-1.7b xlmr-large-v3 eurobert-2.1b \
  --weights 0.22 0.16 0.14 0.14 0.10 0.14 0.10 \
  --report-pdf technical_report.pdf \
  --github-url https://github.com/joker-make/aigctrustdetect-coling2027-task1 \
  --out-dir work/phase2_submission

# 5. Verify submission archive
python src/verify_submission.py \
  --zip work/phase2_submission/submission.zip \
  --test-json data/testp2.json
