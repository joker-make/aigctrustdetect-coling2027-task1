"""Train a frozen-embedding high-layer LoRA model strictly on official train.json splits."""
import argparse
import gc
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from torch import nn

from common import (
    SOURCES,
    TEXT_KEYS,
    compute_edit_share,
    read_jsonl,
    strip_formatting,
    write_json,
)
from losses import compute_ood_loss
from modeling import (
    BACKBONE_SPECS,
    CrossLingualLoRAModel,
    collate_ids,
    encode_window,
    load_tokenizer,
    score_texts_multiwin,
)


def evaluate_split(model, tok, records, backbone_name: str, held_lang: str, max_windows: int):
    texts = [r[k] for r in records for k in TEXT_KEYS]
    y = np.tile(np.arange(3), len(records))
    langs = np.repeat([r["lang"] for r in records], 3)
    scores = score_texts_multiwin(model, tok, texts, backbone_name, max_windows=max_windows, fixed_batch=False)
    pred = scores.argmax(1)
    by_lang = {}
    for lg in SOURCES:
        m = langs == lg
        if not m.any():
            continue
        f1 = float(f1_score(y[m], pred[m], labels=[0, 1, 2], average="macro", zero_division=0))
        em = scores[m, 2] - scores[m, 0]
        mid = float(0.5 * (np.median(em[y[m] == 0]) + np.median(em[y[m] == 2])))
        by_lang[lg] = {"macro_f1": f1, "midpoint": mid}
    if held_lang != "none" and held_lang in by_lang:
        key_metric = by_lang[held_lang]["macro_f1"]
    else:
        vals = [v["macro_f1"] for v in by_lang.values()]
        key_metric = float(np.mean(vals) + 0.25 * np.min(vals))
    return key_metric, by_lang, scores


def main():
    parser = argparse.ArgumentParser(description="Train frozen-embedding high-layer LoRA on official train.json.")
    parser.add_argument("--backbone", choices=tuple(BACKBONE_SPECS.keys()), required=True)
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=str, default=None, help="Optional local path overriding HF repo ID.")
    parser.add_argument("--holdout", default="none", help="Optional held-out language for LOLO proxy (e.g., ar).")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--r", type=int, default=12)
    parser.add_argument("--pool", choices=("mean", "mean_std"), default="mean")
    parser.add_argument("--seed", type=int, default=202751)
    args = parser.parse_args()

    spec = BACKBONE_SPECS[args.backbone]
    is_v3 = spec.get("v3_recipe", False)
    eval_win = 4 if is_v3 else 2

    save_dir = args.out_dir / f"{args.backbone}_{args.holdout}"
    save_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    train_base = read_jsonl(args.splits_dir / "train.jsonl")
    aug_by_gid = {row["group_id"]: row for row in read_jsonl(args.splits_dir / "aug.jsonl")}
    dev_records = read_jsonl(args.splits_dir / "dev.jsonl")
    holdout_records = read_jsonl(args.splits_dir / "holdout.jsonl")

    if args.holdout != "none":
        train_base = [row for row in train_base if row["lang"] != args.holdout]

    edit_shares = {}
    if is_v3:
        edit_shares = {
            row["group_id"]: compute_edit_share(row["human_written_text"], row["llm_refined_text"])
            for row in train_base
        }

    lang_to_id = {lg: i for i, lg in enumerate(SOURCES)}
    tok = load_tokenizer(args.backbone, args.model_path)
    model = CrossLingualLoRAModel(args.backbone, model_path=args.model_path, r=args.r, pool_mode=args.pool).to("cuda")
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Training {args.backbone} (holdout={args.holdout}, v3={is_v3}) | trainable={trainable_params:,}", flush=True)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "head" not in n and "layer_weights" not in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and ("head" in n or "layer_weights" in n)]
    optimizer = torch.optim.AdamW([
        {"params": lora_params, "lr": spec["lr"], "weight_decay": 0.02},
        {"params": head_params, "lr": spec["head_lr"], "weight_decay": 0.02},
    ])

    gb, accum = spec["group_batch"], spec["accum"]
    steps_per_epoch = max(1, len(train_base) // (gb * accum))
    total_steps = max(1, int(round(steps_per_epoch * args.epochs)))
    eval_every = max(1, steps_per_epoch // 2)
    warmup = max(10, int(0.08 * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    by_lg_idx = defaultdict(list)
    for i, row in enumerate(train_base):
        by_lg_idx[row["lang"]].append(i)
    active_langs = sorted(by_lg_idx.keys())
    cursors = {lg: 0 for lg in active_langs}
    for lg in active_langs:
        rng.shuffle(by_lg_idx[lg])
    step_counter = [0]

    def next_group_batch(size):
        picked = []
        for k in range(size):
            lg = active_langs[(step_counter[0] * size + k) % len(active_langs)]
            pool = by_lg_idx[lg]
            if cursors[lg] >= len(pool):
                rng.shuffle(pool)
                cursors[lg] = 0
            picked.append(train_base[pool[cursors[lg]]])
            cursors[lg] += 1
        return picked

    started = time.perf_counter()
    best_metric, best_state, best_by_lang = -1.0, None, None
    history = []
    pad_id = tok.pad_token_id
    max_tokens = spec["max_tokens"]

    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    for step in range(1, total_steps + 1):
        model.train()
        step_loss = 0.0
        for _ in range(accum):
            batch_groups = next_group_batch(gb)
            step_counter[0] += 1
            seqs, labels, lang_ids, edit_t, seq_lens = [], [], [], [], []
            for row in batch_groups:
                use_row = aug_by_gid.get(row["group_id"], row) if (rng.random() < 0.5) else row
                do_strip = is_v3 and (rng.random() < 0.30)
                crop_lim = int(rng.integers(128, max_tokens)) if (is_v3 and rng.random() < 0.20) else 0
                rel_pos = float(rng.random())
                lg_id = lang_to_id[row["lang"]]
                es_map = (0.0, 1.0, edit_shares[row["group_id"]]) if is_v3 else (0.0, 1.0, 0.5)
                for c, key in enumerate(TEXT_KEYS):
                    txt = strip_formatting(use_row[key]) if do_strip else use_row[key]
                    enc = encode_window(tok, txt, max_tokens, rel_pos, spec, crop_limit=crop_lim)
                    seqs.append(enc)
                    labels.append(c)
                    lang_ids.append(lg_id)
                    edit_t.append(es_map[c])
                    seq_lens.append(len(enc))

            input_ids, attn_mask = collate_ids(seqs, pad_id, max_tokens, fixed_len=False)
            y_t = torch.tensor(labels, dtype=torch.long, device="cuda")
            l_t = torch.tensor(lang_ids, dtype=torch.long, device="cuda")
            e_t = torch.tensor(edit_t, dtype=torch.float32, device="cuda") if is_v3 else None
            s_t = torch.tensor(seq_lens, dtype=torch.float32, device="cuda") if is_v3 else None

            with torch.autocast("cuda", dtype=torch.bfloat16):
                if is_v3:
                    logits, edit_pred = model(input_ids, attn_mask, return_edit=True)
                else:
                    logits, edit_pred = model(input_ids, attn_mask, return_edit=False), None
                loss = compute_ood_loss(
                    logits, y_t, l_t, edit_pred=edit_pred, edit_targets=e_t,
                    seq_lens=s_t, use_len_weight=is_v3,
                ) / accum
            loss.backward()
            step_loss += float(loss.item())

        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        running_loss += step_loss

        if step % 100 == 0 or step == total_steps:
            print(f"  step {step}/{total_steps} | loss={running_loss/min(100, step):.4f} | {time.perf_counter()-started:.0f}s", flush=True)
            running_loss = 0.0

        if step % eval_every == 0 or step == total_steps:
            metric, by_lang, dev_scores = evaluate_split(model, tok, dev_records, args.backbone, args.holdout, eval_win)
            summary = " ".join(f"{lg}:{by_lang[lg]['macro_f1']*100:.1f}" for lg in sorted(by_lang))
            print(f"  [EVAL step {step}] key={metric*100:.2f}% | {summary}", flush=True)
            history.append({"step": step, "key_metric": metric, "by_lang": by_lang})
            if metric > best_metric:
                best_metric = metric
                best_state = model.trainable_state_dict()
                best_by_lang = by_lang
                torch.save(best_state, save_dir / "lora.pt")
                np.savez_compressed(save_dir / "dev_scores.npz", scores=dev_scores)

    model.load_trainable_state_dict(best_state)
    _, ho_by_lang, ho_scores = evaluate_split(model, tok, holdout_records, args.backbone, args.holdout, eval_win)
    np.savez_compressed(save_dir / "holdout_scores.npz", scores=ho_scores)

    write_json(save_dir / "training.json", {
        "backbone": args.backbone,
        "held_lang": args.holdout,
        "epochs": args.epochs,
        "lora_r": args.r,
        "pool_mode": args.pool,
        "trainable_params": trainable_params,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "best_dev_key_metric": best_metric,
        "best_dev_by_lang": best_by_lang,
        "holdout_by_lang": ho_by_lang,
        "history": history,
    })
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        main()
