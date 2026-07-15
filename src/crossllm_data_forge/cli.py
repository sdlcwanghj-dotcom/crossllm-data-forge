from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from .clients import build_clients
from .config import load_config, missing_environment
from .domain import DomainPack
from .pipeline import DataForgePipeline
from .storage import RunStore


RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def print_json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def load_app(root: Path):
    config = load_config(root)
    domain = DomainPack.load(root, config.domain)
    return config, domain


def validate_domain(root: Path) -> int:
    config, domain = load_app(root)
    result = {
        "valid": True,
        "domain": domain.name,
        "rules": sorted(domain.rule_ids),
        "intents": domain.taxonomy.intents,
        "decisions": domain.taxonomy.decisions,
        "configured_roles": list(config.roles),
    }
    print_json(result)
    return 0


def check_env(root: Path) -> int:
    config, _ = load_app(root)
    missing = missing_environment(config)
    print_json({"ready": not missing, "missing": missing})
    return 0 if not missing else 2


def run_pipeline(root: Path, count: int, run_id: str | None) -> int:
    config, domain = load_app(root)
    missing = missing_environment(config)
    if missing:
        print_json({"error": "missing_environment", "missing": missing})
        return 2
    run_id = run_id or datetime.now().strftime("run-%Y%m%d-%H%M%S")
    if not RUN_ID_PATTERN.fullmatch(run_id):
        print("run-id 只能包含字母、数字、点、下划线和连字符", file=sys.stderr)
        return 2
    clients = build_clients(config)
    pipeline = DataForgePipeline(root, config, domain, clients, run_id)
    report = asyncio.run(pipeline.run(count))
    print_json(report)
    return 0


def show_report(root: Path, run_id: str) -> int:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        print("非法 run-id", file=sys.stderr)
        return 2
    store = RunStore(root, run_id)
    path = store.path / "report.json"
    if not path.exists():
        print(f"报告不存在：{path}", file=sys.stderr)
        return 2
    print(path.read_text(encoding="utf-8"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="crossllm-data-forge",
        description="多模型合成训练数据生产与交叉质检系统",
    )
    parser.add_argument("--root", type=Path, default=project_root(), help=argparse.SUPPRESS)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate-domain", help="离线验证领域规则和数据契约")
    subparsers.add_parser("check-env", help="只检查环境变量名，不显示密钥")
    run_parser = subparsers.add_parser("run", help="生成并质检一批训练数据")
    run_parser.add_argument("--count", type=int, default=100)
    run_parser.add_argument("--run-id")
    report_parser = subparsers.add_parser("report", help="查看已有运行报告")
    report_parser.add_argument("--run-id", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    root = args.root.resolve()
    if args.command == "validate-domain":
        code = validate_domain(root)
    elif args.command == "check-env":
        code = check_env(root)
    elif args.command == "run":
        if args.count < 1:
            print("count 必须大于 0", file=sys.stderr)
            code = 2
        else:
            code = run_pipeline(root, args.count, args.run_id)
    else:
        code = show_report(root, args.run_id)
    raise SystemExit(code)


if __name__ == "__main__":
    main()

