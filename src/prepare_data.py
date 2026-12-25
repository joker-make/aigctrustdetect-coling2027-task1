"""Prepare strict group-disjoint official train/dev/holdout splits from official train.json."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from common import TEXT_KEYS, de_ecommerce, detect_source_lang, repair_text, write_jsonl


def bucket_for_group(group_id: str) -> str:
    h = int(hashlib.md5(group_id.encode("utf-8")).hexdigest()[:8], 16) % 10
    if h == 0:
        return "dev"
    if h == 1:
        return "holdout"
    return "train"


def main():
    parser = argparse.ArgumentParser(description="Create group-disjoint splits from official train.json.")
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw = json.loads(args.train_json.read_text(encoding="utf-8-sig"))
    splits = defaultdict(list)
    seen_hwt = set()

    for r in raw:
        gid = str(r["group_id"])
        rec = {"group_id": gid}
        for k in TEXT_KEYS:
            rec[k] = repair_text(r[k])
        rec["lang"] = detect_source_lang(rec["human_written_text"])
        b = bucket_for_group(gid)
        if b == "train":
            sig = hashlib.sha1(rec["human_written_text"].encode("utf-8")).hexdigest()
            if sig in seen_hwt or any(not rec[k] for k in TEXT_KEYS):
                continue
            seen_hwt.add(sig)
        splits[b].append(rec)

    aug_rows = []
    for rec in splits["train"]:
        aug = {"group_id": rec["group_id"], "lang": rec["lang"]}
        for k in TEXT_KEYS:
            aug[k] = de_ecommerce(rec[k])
        aug_rows.append(aug)

    write_jsonl(args.out_dir / "train.jsonl", splits["train"])
    write_jsonl(args.out_dir / "aug.jsonl", aug_rows)
    write_jsonl(args.out_dir / "dev.jsonl", splits["dev"])
    write_jsonl(args.out_dir / "holdout.jsonl", splits["holdout"])
    print(
        f"Prepared official group-disjoint splits in {args.out_dir}: "
        f"train={len(splits['train'])}, dev={len(splits['dev'])}, holdout={len(splits['holdout'])}"
    )


if __name__ == "__main__":
    main()
