"""Standalone verifier for COLING 2027 AIGCTrustDetect Task 1 Phase 2 submission.zip."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description="Verify Phase 2 submission.zip against official schema.")
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--test-json", type=Path, required=True)
    args = parser.parse_args()

    test_rows = json.loads(args.test_json.read_text(encoding="utf-8-sig"))
    expected_ids = [r["id"] for r in test_rows]

    with ZipFile(args.zip, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise ValueError(f"Corrupt ZIP entry: {bad}")
        names = sorted(zf.namelist())
        expected_files = ["github_url.txt", "prediction.json", "technical_report.pdf"]
        if names != expected_files:
            raise ValueError(f"ZIP root must contain exactly {expected_files}, found {names}")

        pred_bytes = zf.read("prediction.json")
        pdf_bytes = zf.read("technical_report.pdf")
        url_text = zf.read("github_url.txt").decode("utf-8").strip()

    preds = json.loads(pred_bytes.decode("utf-8"))
    if len(preds) != len(expected_ids):
        raise ValueError(f"Record count mismatch: {len(preds)} vs {len(expected_ids)}")
    if [p["id"] for p in preds] != expected_ids:
        raise ValueError("Prediction IDs do not match testp2.json order")
    for i, p in enumerate(preds):
        if set(p.keys()) != {"id", "label"} or type(p["label"]) is not int or p["label"] not in (0, 1, 2):
            raise ValueError(f"Invalid record at index {i}: {p}")
    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("technical_report.pdf is not a valid PDF file")
    if not url_text.startswith("https://github.com/"):
        raise ValueError(f"Invalid github_url.txt content: {url_text!r}")

    counts = [sum(1 for p in preds if p["label"] == c) for c in (0, 1, 2)]
    print("PASS: Phase 2 submission.zip verified!")
    print(f"  Records        : {len(preds)} (counts={counts})")
    print(f"  GitHub URL     : {url_text}")
    print(f"  Report PDF     : {len(pdf_bytes):,} bytes")
    print(f"  ZIP SHA-256    : {hashlib.sha256(args.zip.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
