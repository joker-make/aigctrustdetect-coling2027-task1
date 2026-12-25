"""Shared utilities, text normalization, and official-train-only augmentations."""
import hashlib
import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

TEXT_KEYS = ("human_written_text", "llm_generated_text", "llm_refined_text")
SOURCES = ("ar", "de", "en", "fr", "pt", "zh")

_RE_WS = re.compile(r"[ \t]+")
_RE_NL = re.compile(r"\n{3,}")
_RE_ECOM = re.compile(r"(?im)^(rating|stars|verified purchase|pros|cons|summary|title)\s*[:\-]\s*")
_RE_MD_BOLD = re.compile(r"(\*\*|__)(.*?)\1")
_RE_MD_HEAD = re.compile(r"(?m)^\s*#{1,6}\s+")
_RE_MD_BULLET = re.compile(r"(?m)^\s*([-*•]|\d+\.)\s+")
_RE_MULTI_NL = re.compile(r"\n{2,}")


def repair_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    t = _RE_WS.sub(" ", t)
    t = _RE_NL.sub("\n\n", t)
    return t.strip()


def de_ecommerce(text: str) -> str:
    t = _RE_ECOM.sub("", text)
    return repair_text(t) or text


def strip_formatting(text: str) -> str:
    t = _RE_MD_BOLD.sub(r"\2", text)
    t = _RE_MD_HEAD.sub("", t)
    t = _RE_MD_BULLET.sub("", t)
    t = _RE_MULTI_NL.sub("\n", t)
    return t.strip() or text


def compute_edit_share(hwt: str, hlt: str) -> float:
    a = hwt[:2400]
    b = hlt[:2400]
    if not a or not b:
        return 0.5
    sim = SequenceMatcher(None, a, b).quick_ratio()
    return float(max(0.05, min(0.95, 1.0 - sim)))


def detect_source_lang(text: str) -> str:
    """Deterministic script/function-word heuristic for balancing the 6 official training languages."""
    if not text:
        return "en"
    ar = sum(1 for c in text if "\u0600" <= c <= "\u06ff")
    zh = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    n = max(1, len(text))
    if ar / n > 0.15:
        return "ar"
    if zh / n > 0.15:
        return "zh"
    low = f" {text.lower()} "
    scores = {
        "de": sum(low.count(w) for w in (" der ", " die ", " und ", " ist ", " nicht ", " das ", " ein ")),
        "fr": sum(low.count(w) for w in (" le ", " la ", " les ", " des ", " est ", " dans ", " une ")),
        "pt": sum(low.count(w) for w in (" que ", " não ", " com ", " para ", " uma ", " dos ", " por ")),
        "en": sum(low.count(w) for w in (" the ", " and ", " that ", " with ", " this ", " for ", " are ")),
    }
    return max(scores, key=scores.get)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
