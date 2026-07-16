from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .schemas import CandidateQuestion
from .validators import normalized_text


GramVector = Counter[str]


@dataclass(slots=True)
class NoveltyWarning:
    warning_code: str
    severity: str
    structure_key: str
    count: int
    total: int
    ratio: float
    threshold: float
    sample_id: str
    source_run_id: str


@dataclass(slots=True)
class NoveltyDecision:
    accepted: bool
    reason: str | None = None
    top_similarity: float = 0.0
    matched_sample_id: str | None = None
    matched_source_run_id: str | None = None
    matched_scenario: str | None = None
    matched_user_input: str | None = None
    exact_key: str | None = None
    structure_key: str | None = None
    warnings: tuple[NoveltyWarning, ...] = ()


@dataclass(slots=True)
class NoveltyRecord:
    sample_id: str
    source_run_id: str
    source_type: str
    scenario: str
    user_input: str
    exact_key: str
    structure_key: str
    vector: GramVector
    vector_norm: float


def candidate_exact_key(candidate: CandidateQuestion) -> str:
    return f"{candidate.scenario}|{normalized_text(candidate.user_input)}"


def candidate_structure_key(candidate: CandidateQuestion) -> str:
    rules = ",".join(sorted(candidate.rule_ids))
    return f"{candidate.scenario}|{candidate.expected_intent}|{rules}"


def candidate_vector_text(candidate: CandidateQuestion) -> str:
    return (
        f"scenario:{candidate.scenario}\n"
        f"intent:{candidate.expected_intent}\n"
        f"rules:{','.join(sorted(candidate.rule_ids))}\n"
        f"difficulty:{candidate.difficulty}\n"
        f"risk_tags:{','.join(sorted(candidate.risk_tags))}\n"
        f"user_input:{candidate.user_input}"
    )


def vectorize_text(value: str) -> GramVector:
    normalized = normalized_text(value)
    if not normalized:
        return Counter()
    grams: GramVector = Counter()
    widths = (2, 3)
    for width in widths:
        if len(normalized) < width:
            continue
        for index in range(len(normalized) - width + 1):
            grams[normalized[index : index + width]] += 1
    if not grams:
        grams[normalized] += 1
    return grams


def cosine_similarity(
    left: GramVector,
    right: GramVector,
    right_norm: float | None = None,
    left_norm: float | None = None,
) -> float:
    if not left or not right:
        return 0.0
    if left_norm is None:
        left_norm = math.sqrt(sum(value * value for value in left.values()))
    if left_norm == 0:
        return 0.0
    if right_norm is None:
        right_norm = math.sqrt(sum(value * value for value in right.values()))
    if right_norm == 0:
        return 0.0
    overlap = set(left).intersection(right)
    dot = sum(left[key] * right[key] for key in overlap)
    return dot / (left_norm * right_norm)


class NoveltyIndex:
    def __init__(
        self,
        *,
        structure_cap_per_run: int,
        structure_cap_recent: int,
        similarity_reject: float,
        similarity_structure_reject: float,
        structure_policy: str = "warn",
        structure_run_warn_ratio: float = 0.15,
        structure_run_critical_ratio: float = 0.25,
        structure_recent_warn_ratio: float = 0.15,
        structure_recent_critical_ratio: float = 0.20,
        structure_min_observations: int = 20,
    ) -> None:
        self.structure_cap_per_run = structure_cap_per_run
        self.structure_cap_recent = structure_cap_recent
        self.similarity_reject = similarity_reject
        self.similarity_structure_reject = similarity_structure_reject
        self.structure_policy = structure_policy
        self.structure_run_warn_ratio = structure_run_warn_ratio
        self.structure_run_critical_ratio = structure_run_critical_ratio
        self.structure_recent_warn_ratio = structure_recent_warn_ratio
        self.structure_recent_critical_ratio = structure_recent_critical_ratio
        self.structure_min_observations = structure_min_observations
        self.records: list[NoveltyRecord] = []
        self.exact_keys: set[str] = set()
        self.current_run_structure_counts: Counter[str] = Counter()
        self.historical_structure_counts: Counter[str] = Counter()
        self.current_run_total = 0
        self.historical_total = 0

    def load_library(self, path: Path, recent_window: int) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Novelty library file not found: {path}")
        records: list[dict] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
        window = records[-recent_window:] if recent_window > 0 else records
        for record in window:
            candidate = CandidateQuestion.model_validate(record["candidate"])
            source_run_id = record.get("source_run_id") or (
                (record.get("metadata") or {}).get("source_run_id") or "library"
            )
            self._add_record(candidate, source_run_id=source_run_id, source_type="library")

    def seed_current_run(self, candidates: list[CandidateQuestion], run_id: str) -> None:
        for candidate in candidates:
            self._add_record(candidate, source_run_id=run_id, source_type="current_run")

    def evaluate(self, candidate: CandidateQuestion, source_run_id: str = "current_run") -> NoveltyDecision:
        exact_key = candidate_exact_key(candidate)
        structure_key = candidate_structure_key(candidate)
        if exact_key in self.exact_keys:
            matched = self._first_record(exact_key=exact_key)
            return NoveltyDecision(
                accepted=False,
                reason="exact_duplicate",
                matched_sample_id=matched.sample_id if matched else None,
                matched_source_run_id=matched.source_run_id if matched else None,
                matched_scenario=matched.scenario if matched else None,
                matched_user_input=matched.user_input if matched else None,
                exact_key=exact_key,
                structure_key=structure_key,
            )
        vector = vectorize_text(candidate_vector_text(candidate))
        # The candidate vector is fixed across the whole record loop, so compute its
        # norm once and reuse it (records already carry a precomputed vector_norm).
        vector_norm = math.sqrt(sum(value * value for value in vector.values()))
        best_match: NoveltyRecord | None = None
        best_similarity = 0.0
        for record in self.records:
            similarity = cosine_similarity(
                vector, record.vector, record.vector_norm, vector_norm
            )
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = record

        if best_match and best_similarity >= self.similarity_reject:
            return NoveltyDecision(
                accepted=False,
                reason="similarity_reject",
                top_similarity=best_similarity,
                matched_sample_id=best_match.sample_id,
                matched_source_run_id=best_match.source_run_id,
                matched_scenario=best_match.scenario,
                matched_user_input=best_match.user_input,
                exact_key=exact_key,
                structure_key=structure_key,
            )
        if (
            best_match
            and best_match.structure_key == structure_key
            and best_similarity >= self.similarity_structure_reject
        ):
            return NoveltyDecision(
                accepted=False,
                reason="similarity_structure_reject",
                top_similarity=best_similarity,
                matched_sample_id=best_match.sample_id,
                matched_source_run_id=best_match.source_run_id,
                matched_scenario=best_match.scenario,
                matched_user_input=best_match.user_input,
                exact_key=exact_key,
                structure_key=structure_key,
            )

        if (
            self.structure_policy == "legacy_reject"
            and self.current_run_structure_counts[structure_key] >= self.structure_cap_per_run
        ):
            matched = self._first_record(structure_key=structure_key, source_type="current_run")
            return NoveltyDecision(
                accepted=False,
                reason="structure_cap_per_run",
                matched_sample_id=matched.sample_id if matched else None,
                matched_source_run_id=matched.source_run_id if matched else None,
                matched_scenario=matched.scenario if matched else None,
                matched_user_input=matched.user_input if matched else None,
                exact_key=exact_key,
                structure_key=structure_key,
            )
        if (
            self.structure_policy == "legacy_reject"
            and self.historical_structure_counts[structure_key] >= self.structure_cap_recent
        ):
            matched = self._first_record(structure_key=structure_key, source_type="library")
            return NoveltyDecision(
                accepted=False,
                reason="structure_cap_recent",
                matched_sample_id=matched.sample_id if matched else None,
                matched_source_run_id=matched.source_run_id if matched else None,
                matched_scenario=matched.scenario if matched else None,
                matched_user_input=matched.user_input if matched else None,
                exact_key=exact_key,
                structure_key=structure_key,
            )

        warnings = (
            self._structure_warnings(candidate, structure_key, source_run_id)
            if self.structure_policy == "warn"
            else ()
        )
        return NoveltyDecision(
            accepted=True,
            top_similarity=best_similarity,
            matched_sample_id=best_match.sample_id if best_match else None,
            matched_source_run_id=best_match.source_run_id if best_match else None,
            matched_scenario=best_match.scenario if best_match else None,
            matched_user_input=best_match.user_input if best_match else None,
            exact_key=exact_key,
            structure_key=structure_key,
            warnings=warnings,
        )

    def _structure_warnings(
        self, candidate: CandidateQuestion, structure_key: str, source_run_id: str
    ) -> tuple[NoveltyWarning, ...]:
        warnings: list[NoveltyWarning] = []
        run_count = self.current_run_structure_counts[structure_key] + 1
        run_total = self.current_run_total + 1
        run_ratio = run_count / run_total
        run_severity, run_threshold = self._severity_and_threshold(
            run_ratio,
            self.structure_run_warn_ratio,
            self.structure_run_critical_ratio,
        )
        if run_severity:
            warnings.append(
                NoveltyWarning(
                    warning_code="structure_run_ratio",
                    severity=run_severity,
                    structure_key=structure_key,
                    count=run_count,
                    total=run_total,
                    ratio=run_ratio,
                    threshold=run_threshold,
                    sample_id=candidate.sample_id,
                    source_run_id=source_run_id,
                )
            )

        recent_count = self.historical_structure_counts[structure_key] + run_count
        recent_total = self.historical_total + run_total
        if recent_total >= self.structure_min_observations:
            recent_ratio = recent_count / recent_total
            recent_severity, recent_threshold = self._severity_and_threshold(
                recent_ratio,
                self.structure_recent_warn_ratio,
                self.structure_recent_critical_ratio,
            )
            if recent_severity:
                warnings.append(
                    NoveltyWarning(
                        warning_code="structure_recent_ratio",
                        severity=recent_severity,
                        structure_key=structure_key,
                        count=recent_count,
                        total=recent_total,
                        ratio=recent_ratio,
                        threshold=recent_threshold,
                        sample_id=candidate.sample_id,
                        source_run_id=source_run_id,
                    )
                )
        return tuple(warnings)

    @staticmethod
    def _severity_and_threshold(
        ratio: float, warn_threshold: float, critical_threshold: float
    ) -> tuple[str | None, float]:
        if ratio > critical_threshold:
            return "critical", critical_threshold
        if ratio > warn_threshold:
            return "warning", warn_threshold
        return None, warn_threshold

    def add_candidate(self, candidate: CandidateQuestion, run_id: str) -> None:
        self._add_record(candidate, source_run_id=run_id, source_type="current_run")

    def _add_record(
        self,
        candidate: CandidateQuestion,
        *,
        source_run_id: str,
        source_type: str,
    ) -> None:
        exact_key = candidate_exact_key(candidate)
        structure_key = candidate_structure_key(candidate)
        vector = vectorize_text(candidate_vector_text(candidate))
        norm = math.sqrt(sum(value * value for value in vector.values()))
        record = NoveltyRecord(
            sample_id=candidate.sample_id,
            source_run_id=source_run_id,
            source_type=source_type,
            scenario=candidate.scenario,
            user_input=candidate.user_input,
            exact_key=exact_key,
            structure_key=structure_key,
            vector=vector,
            vector_norm=norm,
        )
        self.records.append(record)
        self.exact_keys.add(exact_key)
        if source_type == "library":
            self.historical_structure_counts[structure_key] += 1
            self.historical_total += 1
        else:
            self.current_run_structure_counts[structure_key] += 1
            self.current_run_total += 1

    def _first_record(
        self,
        *,
        exact_key: str | None = None,
        structure_key: str | None = None,
        source_type: str | None = None,
    ) -> NoveltyRecord | None:
        for record in self.records:
            if exact_key is not None and record.exact_key != exact_key:
                continue
            if structure_key is not None and record.structure_key != structure_key:
                continue
            if source_type is not None and record.source_type != source_type:
                continue
            return record
        return None
