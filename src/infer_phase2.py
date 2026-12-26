"""Strict single-document Phase 2 inference, determinism verification, and 3-file ZIP packaging."""
import argparse
import gc
import json
import shutil
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from common import read_jsonl, repair_text, sha256_file, write_json
from eval_ensemble import apply_calib, source_dev_calib
from modeling import BACKBONE_SPECS, CrossLingualLoRAModel, load_tokenizer, score_texts_multiwin

DEFAULT_MODEL_HPARAMS = {
    "qwen25-7b": {"r": 16, "pool": "mean"},
    "qwen3-4b-v3": {"r": 12, "pool": "mean"},
    "qwen3-4b-long": {"r": 12, "pool": "mean"},
    "eurollm-1.7b": {"r": 12, "pool": "mean"},
    "eurollm-1.7b-v2": {"r": 16, "pool": "mean_std"},
    "eurollm-1.7b-v3": {"r": 12, "pool": "mean"},
    "eurobert-2.1b": {"r": 12, "pool": "mean"},
    "qwen25-1.5b": {"r": 12, "pool": "mean"},
    "xlmr-large": {"r": 8, "pool": "mean"},
    "xlmr-large-v3": {"r": 12, "pool": "mean"},
}


def score_model_with_determinism(
    name: str,
    ckpt_dir: Path,
    texts: list[str],
    model_path: str | None = None,
    max_windows: int = 4,
):
    hp = DEFAULT_MODEL_HPARAMS[name]
    ckpt = ckpt_dir / f"{name}_none" / "lora.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
    ckpt_sha = sha256_file(ckpt)
    tok = load_tokenizer(name, model_path)
    model = CrossLingualLoRAModel(name, model_path=model_path, r=hp["r"], pool_mode=hp["pool"]).to("cuda")
    model.load_trainable_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()
    try:
        scores = score_texts_multiwin(model, tok, texts, name, max_windows=max_windows, fixed_batch=True)
        max_diff = 0.0
        for idx in (0, len(texts) // 3, (2 * len(texts)) // 3, len(texts) - 1):
            single = score_texts_multiwin(model, tok, [texts[idx]], name, max_windows=max_windows, fixed_batch=True)
            diff = float(np.max(np.abs(single[0] - scores[idx])))
            max_diff = max(max_diff, diff)
            if diff > 0.05 or int(single[0].argmax()) != int(scores[idx].argmax()):
                raise ValueError(f"Single-doc determinism failed on {name}[{idx}]: diff={diff}")
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return scores, max_diff, ckpt_sha


def main():
    parser = argparse.ArgumentParser(description="Generate verified Phase 2 submission.zip (3 root files).")
    parser.add_argument("--test-json", type=Path, required=True)
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--checkpoints-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True, choices=tuple(BACKBONE_SPECS.keys()))
    parser.add_argument("--weights", nargs="+", type=float, default=None)
    parser.add_argument("--report-pdf", type=Path, required=True)
    parser.add_argument("--github-url", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-windows", type=int, default=4)
    args = parser.parse_args()

    started = time.perf_counter()
    rows = json.loads(args.test_json.read_text(encoding="utf-8-sig"))
    cleaned = [repair_text(r["text"]) for r in rows]

    weights = args.weights if args.weights is not None else [1.0 / len(args.models)] * len(args.models)
    if len(weights) != len(args.models):
        raise ValueError("weights length must match models length")
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]

    dev_recs = read_jsonl(args.splits_dir / "dev.jsonl")
    dv_y = np.tile(np.arange(3), len(dev_recs))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fused = np.zeros((len(rows), 3), dtype=np.float64)
    raw_dict, calib_info, max_diffs, ckpt_shas = {}, {}, {}, {}

    for m, w in zip(args.models, weights):
        print(f"Scoring {len(cleaned)} test texts with {m} (weight={w:.4f}, {args.max_windows}-win)...", flush=True)
        sc, md, csha = score_model_with_determinism(m, args.checkpoints_dir, cleaned, max_windows=args.max_windows)
        dv = np.load(args.checkpoints_dir / f"{m}_none" / "dev_scores.npz")["scores"]
        eb, sd = source_dev_calib(dv, dv_y)
        fused += w * apply_calib(sc, eb, sd)
        raw_dict[m] = sc
        calib_info[m] = {"edit_bias": eb, "std": sd, "weight": w}
        max_diffs[m] = md
        ckpt_shas[m] = csha

    np.savez_compressed(args.out_dir / "phase2_raw_scores.npz", **raw_dict)
    pred_labels = fused.argmax(1).astype(np.int64)
    prediction = [{"id": r["id"], "label": int(y)} for r, y in zip(rows, pred_labels)]

    pred_path = args.out_dir / "prediction.json"
    pred_path.write_text(json.dumps(prediction, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pdf_path = args.out_dir / "technical_report.pdf"
    shutil.copy2(args.report_pdf, pdf_path)

    url_path = args.out_dir / "github_url.txt"
    url_path.write_text(args.github_url.strip() + "\n", encoding="utf-8")

    zip_path = args.out_dir / "submission.zip"
    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as zf:
        zf.write(pred_path, arcname="prediction.json")
        zf.write(pdf_path, arcname="technical_report.pdf")
        zf.write(url_path, arcname="github_url.txt")

    write_json(args.out_dir / "validation.json", {
        "phase": "phase2",
        "records": len(rows),
        "models": args.models,
        "calibration": calib_info,
        "checkpoint_sha256": ckpt_shas,
        "single_doc_max_abs_diff": max_diffs,
        "prediction_counts": np.bincount(pred_labels, minlength=3).tolist(),
        "prediction_sha256": sha256_file(pred_path),
        "report_pdf_sha256": sha256_file(pdf_path),
        "github_url": args.github_url.strip(),
        "submission_zip_sha256": sha256_file(zip_path),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    })
    print(f"Packaged verified Phase 2 submission at {zip_path}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        main()
