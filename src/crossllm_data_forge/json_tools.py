from __future__ import annotations

import json
import re
from typing import Any


FENCE_PATTERN = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _clean_text(text: str) -> str:
    return FENCE_PATTERN.sub("", text.strip()).strip()


def extract_json_candidates(text: str) -> list[Any]:
    """Return every decodable JSON object/array candidate from the text."""
    cleaned = _clean_text(text)
    candidates: list[tuple[int, int, Any]] = []
    decoder = json.JSONDecoder()
    for match in re.finditer(r"[\{\[]", cleaned):
        try:
            value, length = decoder.raw_decode(cleaned[match.start() :])
        except json.JSONDecodeError:
            continue
        candidates.append((match.start(), match.start() + length, value))
    if not candidates:
        return []
    filtered: list[tuple[int, int, Any]] = []
    for start, end, value in candidates:
        if any(
            other_start < start and other_end >= end
            for other_start, other_end, _ in candidates
        ):
            continue
        filtered.append((start, end, value))
    return [item[2] for item in sorted(filtered, key=lambda item: (item[1], -item[0]))]


def extract_json(text: str) -> Any:
    """Parse JSON even when a provider wraps it in a Markdown fence."""
    cleaned = _clean_text(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as first_error:
        candidates = extract_json_candidates(cleaned)
        if not candidates:
            raise ValueError("Model response contains no JSON object or array") from first_error
        return candidates[-1]
