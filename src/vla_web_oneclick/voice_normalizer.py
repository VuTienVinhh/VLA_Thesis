"""Voice command normalizer (Vietnamese / English) for LightNav-0.

Converts raw speech transcripts into short, single-target English navigation
prompts optimized for LightNav-0 (avoiding multi-obstacle relational phrasing),
with highest priority given to emergency stop commands.
"""
from __future__ import annotations

import re

# Trailing stop clauses that belong to a navigation command (e.g. "... rồi dừng lại")
_TRAILING_NAV_STOP_RE = re.compile(
    r"(?:[\s,.;:!?]+)(?:"
    r"(?:xong\s+rồi|rồi|xong|và)\s+(?:dừng\s+lại|dừng|đứng\s+lại|ngưng)"
    r"|(?:and|then)\s+stop"
    r")[\s,.;:!?]*$",
    re.IGNORECASE,
)

# Standalone / emergency stop keywords (checked after stripping trailing nav-stop)
_STOP_KEYWORDS_RE = re.compile(
    r"(?<!\w)(?:"
    r"emergency\s+stop"
    r"|dừng\s+lại"
    r"|dừng\s+xe(?:\s+lại)?"
    r"|đứng\s+lại"
    r"|dừng"
    r"|ngưng(?:\s+lại)?"
    r"|hủy(?:\s+lệnh)?"
    r"|stop"
    r"|halt"
    r"|cancel"
    r")(?!\w)",
    re.IGNORECASE,
)

# Multi-obstacle relational avoidance prefixes to strip so LightNav-0 gets only
# a single clean target (Phase 6.5/6.6 ablation finding).
_AVOIDANCE_PREFIX_RE = re.compile(
    r"^(?:.*?\b(?:vòng\s+qua|né|tránh)\b.+?\b(?:rồi\s+|để\s+)?"
    r"(?:đi\s+tới|đi\s+đến|chạy\s+tới|chạy\s+đến|tiến\s+tới|lại\s+chỗ|tới|đến)\s+"
    r"|.*?\b(?:go\s+around|avoid)\b.+?\b(?:to\s+reach|to\s+go\s+to|and\s+go\s+to|then\s+go\s+to|to)\s+)",
    re.IGNORECASE,
)

_LEADING_POLITE_RE = re.compile(
    r"^(?:(?:robot|xe|máy|trợ\s+lý)\s+ơi|ơi|này|ê|hey\s+robot|robot|please|can\s+you|could\s+you|"
    r"hãy|làm\s+ơn|vui\s+lòng|giúp\s+tôi|giúp\s+mình|cho\s+tôi|cho\s+mình)[\s,]+",
    re.IGNORECASE,
)

_LEADING_NAV_RE = re.compile(
    r"^(?:"
    r"đi\s+lại\s+chỗ|đi\s+lại\s+gần|di\s+chuyển\s+tới|di\s+chuyển\s+đến|"
    r"đi\s+tới\s+chỗ|đi\s+đến\s+chỗ|chạy\s+tới\s+chỗ|chạy\s+đến\s+chỗ|"
    r"đi\s+tới|đi\s+đến|chạy\s+tới|chạy\s+đến|tiến\s+tới|tiến\s+đến|"
    r"lại\s+chỗ|lại\s+gần|qua\s+chỗ|tới\s+chỗ|đến\s+chỗ|tới\s+gần|đến\s+gần|"
    r"tới|đến|tìm|kiếm|"
    r"navigate\s+to|move\s+to|walk\s+to|drive\s+to|head\s+to|go\s+to|approach|find"
    r")(?=\s|$)",
    re.IGNORECASE,
)

_LEADING_ARTICLE_RE = re.compile(
    r"^(?:một\s+cái|một\s+chiếc|một|cái|chiếc|chỗ|con|bộ|the|a|an)(?=\s|$)",
    re.IGNORECASE,
)

_TRAILING_FILLER_RE = re.compile(
    r"(?:[\s,]+)(?:giúp\s+tôi|giúp\s+mình|giùm\s+tôi|giùm\s+mình|giùm|"
    r"nhé|nha|đi|nào|với|please|now)[\s,.;:!?]*$",
    re.IGNORECASE,
)

# Objects: ordered longest-first. Tuple = (vi_phrase, inherent_material, en_noun)
_VI_OBJECTS: tuple[tuple[str, str | None, str], ...] = (
    ("màn hình máy tính", None, "monitor"),
    ("máy tính xách tay", None, "laptop"),
    ("nồi cơm điện", None, "rice cooker"),
    ("bàn làm việc", None, "desk"),
    ("cửa ra vào", None, "door"),
    ("thùng carton", "cardboard", "box"),
    ("nồi cơm", None, "rice cooker"),
    ("ghế nhựa", "plastic", "chair"),
    ("ghế gỗ", "wooden", "chair"),
    ("ghế sofa", None, "sofa"),
    ("ghế sô pha", None, "sofa"),
    ("ghế xoay", None, "office chair"),
    ("bàn học", None, "desk"),
    ("bàn ăn", None, "dining table"),
    ("chai nước", None, "water bottle"),
    ("bình nước", None, "water bottle"),
    ("cặp sách", None, "backpack"),
    ("túi xách", None, "bag"),
    ("cửa chính", None, "door"),
    ("cánh cửa", None, "door"),
    ("giường ngủ", None, "bed"),
    ("quạt điện", None, "fan"),
    ("quạt máy", None, "fan"),
    ("quạt đứng", None, "fan"),
    ("thùng rác", None, "trash can"),
    ("sọt rác", None, "trash can"),
    ("thùng giấy", "cardboard", "box"),
    ("hộp giấy", "cardboard", "box"),
    ("tủ lạnh", None, "refrigerator"),
    ("màn hình", None, "monitor"),
    ("gối ôm", None, "pillow"),
    ("ba lô", None, "backpack"),
    ("ti vi", None, "TV"),
    ("balo", None, "backpack"),
    ("sofa", None, "sofa"),
    ("tivi", None, "TV"),
    ("laptop", None, "laptop"),
    ("ghế", None, "chair"),
    ("bàn", None, "table"),
    ("túi", None, "bag"),
    ("cửa", None, "door"),
    ("giường", None, "bed"),
    ("quạt", None, "fan"),
    ("thùng", None, "box"),
    ("hộp", None, "box"),
    ("gối", None, "pillow"),
)

# Colors: ordered longest-first
_VI_COLORS: tuple[tuple[str, str], ...] = (
    ("xanh nước biển", "blue"),
    ("xanh da trời", "blue"),
    ("xanh lá cây", "green"),
    ("xanh dương", "blue"),
    ("xanh biển", "blue"),
    ("xanh lam", "blue"),
    ("xanh lá", "green"),
    ("xanh lục", "green"),
    ("xanh", "blue"),
    ("trắng", "white"),
    ("vàng", "yellow"),
    ("hồng", "pink"),
    ("xám", "gray"),
    ("ghi", "gray"),
    ("nâu", "brown"),
    ("đen", "black"),
    ("cam", "orange"),
    ("tím", "purple"),
    ("đỏ", "red"),
)

# Materials: ordered longest-first
_VI_MATERIALS: tuple[tuple[str, str], ...] = (
    ("kim loại", "metal"),
    ("thủy tinh", "glass"),
    ("nhựa", "plastic"),
    ("inox", "metal"),
    ("nhôm", "metal"),
    ("thép", "metal"),
    ("sắt", "metal"),
    ("kính", "glass"),
    ("vải", "fabric"),
    ("gỗ", "wooden"),
    ("da", "leather"),
)


def _clean_punctuation(text: str) -> str:
    cleaned = re.sub(r"[.,!?;:\"'`~()\[\]{}<>/\\|@#$%^&*+=_-]+", " ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _strip_affixes(text: str) -> str:
    cur = text.strip()
    # Strip multi-obstacle avoidance clauses first
    cur = _AVOIDANCE_PREFIX_RE.sub("", cur).strip()
    # Iteratively strip leading polite / nav / article tokens
    for _ in range(6):
        prev = cur
        cur = _LEADING_POLITE_RE.sub("", cur).strip()
        cur = _LEADING_NAV_RE.sub("", cur).strip()
        cur = _LEADING_ARTICLE_RE.sub("", cur).strip()
        if cur == prev:
            break
    # Iteratively strip trailing fillers
    for _ in range(4):
        prev = cur
        cur = _TRAILING_FILLER_RE.sub("", cur).strip()
        if cur == prev:
            break
    return cur.strip()


def _extract_phrase(text: str, phrase: str, optional_prefix: str = "") -> tuple[bool, str]:
    prefix = f"(?:{optional_prefix}\\s+)?" if optional_prefix else ""
    pattern = re.compile(rf"(?<!\w){prefix}{re.escape(phrase)}(?!\w)", re.IGNORECASE)
    if pattern.search(text):
        rest = pattern.sub(" ", text, count=1)
        rest = re.sub(r"\s+", " ", rest).strip()
        return True, rest
    return False, text


def _translate_target(target_phrase: str) -> str:
    working = target_phrase.strip()
    if not working:
        return ""

    colors: list[str] = []
    materials: list[str] = []
    noun: str | None = None

    # 1. Extract Vietnamese colors (with optional preceding "màu")
    for vi_color, en_color in _VI_COLORS:
        found, working = _extract_phrase(working, vi_color, optional_prefix="màu")
        if found and en_color not in colors:
            colors.append(en_color)

    # 2. Extract Vietnamese object (longest match first)
    for vi_obj, inherent_mat, en_noun in _VI_OBJECTS:
        found, working = _extract_phrase(working, vi_obj)
        if found:
            noun = en_noun
            if inherent_mat and inherent_mat not in materials:
                materials.append(inherent_mat)
            break

    # 3. Extract standalone Vietnamese materials (with optional preceding "bằng")
    for vi_mat, en_mat in _VI_MATERIALS:
        found, working = _extract_phrase(working, vi_mat, optional_prefix="bằng")
        if found and en_mat not in materials:
            materials.append(en_mat)

    # Remove dangling filler words ("màu", "bằng", "cái", "chiếc")
    working = re.sub(r"(?<!\w)(?:màu|bằng|cái|chiếc|chỗ)(?!\w)", " ", working, flags=re.IGNORECASE)
    working = re.sub(r"\s+", " ", working).strip()

    if noun is not None:
        parts = [*colors, *materials, noun]
        return " ".join(parts)

    # Unknown noun fallback: preserve remaining target words cleanly
    if colors or materials:
        parts = [*colors, *materials]
        if working:
            parts.append(working)
        return " ".join(parts)

    # Strip leading English article if any remained
    working = re.sub(r"^(?:the|a|an)\s+", "", working, flags=re.IGNORECASE).strip()
    return working


def normalize_voice_command(transcript: str, lang: str = "vi-VN") -> dict:
    """Normalize a raw voice transcript into a structured LightNav-0 command.

    Returns:
        dict with keys: raw, normalized, action ("navigate" | "stop" | "empty"), lang.
    """
    raw = transcript if isinstance(transcript, str) else ""
    lang_out = lang if isinstance(lang, str) and lang.strip() else "vi-VN"

    cleaned = _clean_punctuation(raw)
    if not cleaned:
        return {"raw": raw, "normalized": "", "action": "empty", "lang": lang_out}

    # Check if there is a trailing navigation stop clause ("... rồi dừng lại" / "... and stop")
    # Strip it before checking for emergency stop, provided meaningful text precedes it.
    candidate = cleaned
    trailing_match = _TRAILING_NAV_STOP_RE.search(candidate)
    if trailing_match:
        before = candidate[: trailing_match.start()].strip()
        if before and not _STOP_KEYWORDS_RE.search(before):
            candidate = before

    # Highest priority: emergency stop command
    if _STOP_KEYWORDS_RE.search(candidate):
        return {"raw": raw, "normalized": "", "action": "stop", "lang": lang_out}

    target_raw = _strip_affixes(candidate)
    if not target_raw:
        return {"raw": raw, "normalized": "", "action": "empty", "lang": lang_out}

    target_en = _translate_target(target_raw)
    if not target_en:
        return {"raw": raw, "normalized": "", "action": "empty", "lang": lang_out}

    normalized = f"Go to the {target_en} and stop."
    return {
        "raw": raw,
        "normalized": normalized,
        "action": "navigate",
        "lang": lang_out,
    }
