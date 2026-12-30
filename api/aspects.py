"""Rule-based clause splitter, 7-aspect lecturer analyzer, and non-review inquiry detector."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
ASPECTS_CONFIG_PATH = ROOT_DIR / "configs" / "aspects.json"

_INQ_FLAGS = re.IGNORECASE | re.UNICODE
_SUBJECT_NOUN_RE = re.compile(r"(?<!\w)(?:giảng\s+viên|giáo\s+viên)(?!\w)", _INQ_FLAGS)
_READ_SLIDE_RE = re.compile(r"(?<!\w)đọc\s+(?:lướt\s+(?:qua\s+)?)?slide(?!\w)", _INQ_FLAGS)
_DELIVER_KNOWLEDGE_RE = re.compile(r"(?<!\w)truyền\s+(?:đạt|tải)\s+kiến\s+thức(?!\w)", _INQ_FLAGS)

_INQUIRY_PATTERNS = [
    re.compile(r"\bxin\s+(?:ít\s+)?(?:review|rv|ý\s+kiến|nhận\s+xét|đánh\s+giá|kinh\s+nghiệm)\b", _INQ_FLAGS),
    re.compile(r"\b(?:cho|nhờ)\s+(?:em|mình|tôi|mk|ad)\s+hỏi\b", _INQ_FLAGS),
    re.compile(r"\b(?:có\s+)?ai\s+(?:đã\s+)?học\b.*\b(?:chưa|không|ko|k|kh|nhỉ|ạ)\b", _INQ_FLAGS),
    re.compile(r"\b(?:ổn\s+(?:không|ko|k|kh)|như\s+thế\s+nào|thế\s+nào|ra\s+sao)\b", _INQ_FLAGS),
    re.compile(r"\b(?:dễ|khó|gắt)\s+(?:không|ko|k|kh)\b", _INQ_FLAGS),
    re.compile(r"\b(?:có\s+nên|nên)\s+(?:học|đăng\s+ký|đk|chọn)\b", _INQ_FLAGS),
    re.compile(r"\breview\s+(?:về\s+)?(?:thầy|cô|giảng\s+viên)\b", _INQ_FLAGS),
]

_STRONG_OPINION_CUES = (
    "dạy hay", "dễ hiểu", "khó hiểu", "nhiệt tình", "tận tâm", "buồn ngủ",
    "chấm gắt", "chấm dễ", "chấm khó", "rất hay", "rất tốt", "quá tệ",
    "chán quá", "hơi gắt", "hơi nhanh", "hơi khó", "tuyệt vời", "thất vọng",
    "kiểu gì mà",
)


def is_inquiry_question(text: str) -> bool:
    """Return True if text is asking for reviews/info rather than giving a review."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return False
    low = cleaned.lower()
    if any(cue in low for cue in _STRONG_OPINION_CUES):
        return False
    if any(pat.search(cleaned) for pat in _INQUIRY_PATTERNS):
        return True
    if cleaned.endswith("?") and len(cleaned.split()) <= 24:
        if re.search(r"\b(?:không|ko|k|chưa|sao|nào|đâu|ai|gì|ổn|review|rv)\b", low, flags=re.UNICODE):
            return True
    return False


@lru_cache(maxsize=4)
def load_aspects_config(config_path: str | Path = ASPECTS_CONFIG_PATH) -> dict[str, Any]:
    return json.loads(Path(config_path).read_text(encoding="utf-8"))


def get_aspect_definitions(config_path: str | Path = ASPECTS_CONFIG_PATH) -> list[dict[str, Any]]:
    return list(load_aspects_config(config_path)["aspects"])


def split_contrast_clauses(text: str, contrast_markers: list[str]) -> list[str]:
    """Split feedback along punctuation (including commas) and Vietnamese contrast conjunctions."""
    sorted_markers = sorted(contrast_markers, key=len, reverse=True)
    marker_alt = "|".join(re.escape(m) for m in sorted_markers)
    pattern = re.compile(
        rf"(?:[.!?\n;,]+|\s*(?<!\w)(?:{marker_alt})(?!\w)\s*)",
        flags=_INQ_FLAGS,
    )
    raw_clauses = pattern.split(text)
    clauses = [c.strip(" ,:-–—") for c in raw_clauses if c and c.strip(" ,:-–—")]
    return clauses or ([text.strip()] if text.strip() else [])


def _prepare_clause_for_aspect(clause: str, aspect_id: str) -> str:
    """Remove subject nouns ('giảng viên') and resolve known cross-aspect phrase collisions."""
    clean = _SUBJECT_NOUN_RE.sub(" ", clause.lower())
    if aspect_id == "materials":
        # 'đọc slide' / 'đọc lướt qua slide' critiques teaching delivery, not material availability
        clean = _READ_SLIDE_RE.sub(" ", clean)
    elif aspect_id == "knowledge":
        # 'truyền đạt kiến thức' critiques teaching delivery, not the lecturer's subject mastery
        clean = _DELIVER_KNOWLEDGE_RE.sub(" ", clean)
    return f" {clean} "


def match_clause_aspects(clause: str, aspects: list[dict[str, Any]]) -> list[str]:
    """Return all specific aspect IDs whose keywords appear in the clause."""
    matched: list[str] = []
    for aspect in aspects:
        aid = aspect["id"]
        prepared = _prepare_clause_for_aspect(clause, aid)
        for kw in aspect.get("keywords") or []:
            if re.search(rf"(?<!\w){re.escape(kw.lower())}(?!\w)", prepared, flags=re.UNICODE):
                matched.append(aid)
                break
    return matched


def analyze_aspects(
    text: str,
    hub: Any,
    model_id: str,
    *,
    config_path: str | Path = ASPECTS_CONFIG_PATH,
) -> list[dict[str, Any]]:
    """Split text on commas/contrast markers, match 7 lecturer aspects, and score each matched clause."""
    cfg = load_aspects_config(config_path)
    aspects = cfg["aspects"]
    label_map = {a["id"]: a["label_vi"] for a in aspects}

    clauses = split_contrast_clauses(text, cfg.get("contrast_markers", []))
    assignments = [(aid, cl) for cl in clauses for aid in match_clause_aspects(cl, aspects)]
    if not assignments:
        return []

    clause_cache: dict[str, dict[str, Any]] = {}
    seen_aspect_sentiment: set[tuple[str, int]] = set()
    results: list[dict[str, Any]] = []

    for aspect_id, clause in assignments:
        if clause not in clause_cache:
            clause_cache[clause] = hub.predict_one(clause, model_id, explain=False)["prediction"]
        pred = clause_cache[clause]
        label_id = int(pred["label_id"])
        if (aspect_id, label_id) in seen_aspect_sentiment:
            continue
        seen_aspect_sentiment.add((aspect_id, label_id))
        results.append(
            {
                "aspect_id": aspect_id,
                "label_vi": label_map.get(aspect_id, aspect_id),
                "clause": clause,
                "label_id": label_id,
                "sentiment_vi": str(pred["label_vi"]),
                "confidence": float(pred["confidence"]),
            }
        )
    return results
