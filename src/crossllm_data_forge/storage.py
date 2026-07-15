from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable


class RunStore:
    def __init__(self, root: Path, run_id: str) -> None:
        self.run_id = run_id
        self.path = root / "data" / "runs" / run_id
        self.path.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, filename: str, record: dict[str, Any]) -> None:
        path = self.path / filename
        enriched = {"recorded_at": datetime.now(UTC).isoformat(), **record}
        line = json.dumps(enriched, ensure_ascii=False)
        with self._lock, path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()

    def write_json(self, filename: str, value: Any) -> None:
        path = self.path / filename
        temporary = path.with_suffix(path.suffix + ".tmp")
        with self._lock:
            temporary.write_text(
                json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            temporary.replace(path)

    def write_jsonl(self, filename: str, records: Iterable[dict[str, Any]]) -> None:
        path = self.path / filename
        temporary = path.with_suffix(path.suffix + ".tmp")
        with self._lock:
            with temporary.open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
            temporary.replace(path)

    def read_jsonl(self, filename: str) -> list[dict[str, Any]]:
        path = self.path / filename
        if not path.exists():
            return []
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
        return records

    def processed_ids(self, filenames: Iterable[str]) -> set[str]:
        ids: set[str] = set()
        for filename in filenames:
            for record in self.read_jsonl(filename):
                if sample_id := record.get("sample_id"):
                    ids.add(sample_id)
        return ids
