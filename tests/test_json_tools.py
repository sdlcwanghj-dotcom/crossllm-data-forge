import pytest

from crossllm_data_forge.json_tools import extract_json, extract_json_candidates


def test_extract_json_from_fence() -> None:
    assert extract_json('```json\n{"ok": true}\n```') == {"ok": True}


def test_extract_json_from_surrounding_text() -> None:
    assert extract_json('result: {"items": [1, 2]} done') == {"items": [1, 2]}


def test_extract_json_uses_last_complete_value() -> None:
    text = 'Example: {"ok": false}. Final answer: {"ok": true}'
    assert extract_json(text) == {"ok": True}


def test_extract_json_candidates_returns_multiple_values() -> None:
    text = '{"items":[1,2]}\n{"ok": true}'
    assert extract_json_candidates(text) == [{"items": [1, 2]}, {"ok": True}]


def test_extract_json_rejects_plain_text() -> None:
    with pytest.raises(ValueError, match="no JSON"):
        extract_json("not json")
