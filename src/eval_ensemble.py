"""Evaluate source-dev-calibrated multi-family ensembles strictly on official dev and holdout splits."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from common import SOURCES, read_jsonl


def source_dev_calib(dv: np.ndarray, dv_y: np.ndarray) -> tuple[float, float]:
    ed = dv[:, 2] - dv[:, 0]
    eb = 0.5 * (float(np.median(ed[dv_y == 0])) + float(np.median(ed[dv_y == 2])))
    adj = dv.copy()
    adj[:, 2] -= 0.5 * eb
    adj[:, 0] += 0.5 * eb
    return eb, float(np.std(adj))


def apply_calib(raw: np.ndarray, eb: float, sd: float) -> np.ndarray:
    adj = raw.copy()
    adj[:, 2] -= 0.5 * eb
    adj[:, 0] += 0.5 * eb
    return adj / sd


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0))


def main():
    parser = argparse.ArgumentParser(description="Evaluate official dev/holdout scores for multi-family ensemble.")
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--checkpoints-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    args = parser.parse_args()

    dev_recs = read_jsonl(args.splits_dir / "dev.jsonl")
    ho_recs = read_jsonl(args.splits_dir / "holdout.jsonl")
    dv_y = np.tile(np.arange(3), len(dev_recs))
    ho_y = np.tile(np.arange(3), len(ho_recs))
    ho_lg = np.repeat([r["lang"] for r in ho_recs], 3)

    dv_cal, ho_cal = [], []
    print("=== Individual Models (Official Dev / Holdout) ===")
    for m in args.models:
        d = args.checkpoints_dir / f"{m}_none"
        dv = np.load(d / "dev_scores.npz")["scores"]
        ho = np.load(d / "holdout_scores.npz")["scores"]
        eb, sd = source_dev_calib(dv, dv_y)
        dv_cal.append(apply_calib(dv, eb, sd))
        ho_cal.append(apply_calib(ho, eb, sd))
        per_lg = " ".join(f"{lg}:{macro_f1(ho_y[ho_lg == lg], ho[ho_lg == lg].argmax(1))*100:.1f}" for lg in SOURCES)
        print(f"  {m:16s} | Dev={macro_f1(dv_y, dv.argmax(1))*100:.2f}% | Holdout={macro_f1(ho_y, ho.argmax(1))*100:.2f}% | {per_lg}")

    dv_ens = np.mean(dv_cal, axis=0)
    ho_ens = np.mean(ho_cal, axis=0)
    per_lg = " ".join(f"{lg}:{macro_f1(ho_y[ho_lg == lg], ho_ens[ho_lg == lg].argmax(1))*100:.1f}" for lg in SOURCES)
    print("\n=== Equal-Weight Source-Dev-Calibrated Ensemble ===")
    print(f"  Ensemble ({len(args.models)} models) | Dev={macro_f1(dv_y, dv_ens.argmax(1))*100:.2f}% | Holdout={macro_f1(ho_y, ho_ens.argmax(1))*100:.2f}% | {per_lg}")


if __name__ == "__main__":
    main()
