from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel


RULE_ID_PATTERN = re.compile(r"^###\s+([A-Z][A-Z0-9_]+)：", re.MULTILINE)


class Taxonomy(BaseModel):
    version: str
    intents: list[str]
    decisions: list[str]
    difficulty_levels: list[str]


class DomainPack(BaseModel):
    name: str
    rules_markdown: str
    rubric_markdown: str
    taxonomy: Taxonomy
    scenario_plan: dict
    output_schema: dict
    rule_ids: set[str]

    @classmethod
    def load(cls, root: Path, name: str) -> "DomainPack":
        domain_root = root / "domain" / name
        rules = (domain_root / "business_rules.md").read_text(encoding="utf-8")
        rubric = (domain_root / "quality_rubric.md").read_text(encoding="utf-8")
        taxonomy = Taxonomy.model_validate_json(
            (domain_root / "taxonomy.json").read_text(encoding="utf-8")
        )
        scenario_plan = json.loads(
            (domain_root / "scenario_plan.json").read_text(encoding="utf-8")
        )
        output_schema = json.loads(
            (domain_root / "output_schema.json").read_text(encoding="utf-8")
        )
        rule_ids = set(RULE_ID_PATTERN.findall(rules))
        if not rule_ids:
            raise ValueError("No rule IDs found in business_rules.md")
        return cls(
            name=name,
            rules_markdown=rules,
            rubric_markdown=rubric,
            taxonomy=taxonomy,
            scenario_plan=scenario_plan,
            output_schema=output_schema,
            rule_ids=rule_ids,
        )

