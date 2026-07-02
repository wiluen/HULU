#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple


AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from prompts.config_utils import load_config  # noqa: E402
from run import build_model_runner, normalize_system, run_single_case  # noqa: E402
from runtime.symptom_dag import SymptomDagRegistry  # noqa: E402


DEFAULT_CONFIG = AGENT_ROOT / "configs/model_configs.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample root-cause cases and test the lightweight symptom/atom DAG runtime."
    )
    parser.add_argument("--fault-type", required=True)
    parser.add_argument("--root-causes", required=True, help="Comma-separated root-cause names.")
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--sample-size", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cases", default="", help="Manual comma-separated case IDs; bypasses split sampling.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--case-split-file", default="")
    parser.add_argument("--save-root", default="")
    parser.add_argument("--max-iterations", type=int, default=0)
    parser.add_argument("--no-random", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def parse_csv(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def load_split_cases(
    split_file: Path,
    root_cause: str,
    split: str,
    system_name: str,
) -> List[Tuple[str, str]]:
    data = json.loads(split_file.read_text(encoding="utf-8"))
    matched: List[Tuple[str, str]] = []
    for system_entry in data.get("splits", []):
        try:
            entry_system = normalize_system(system_entry.get("system"))
        except ValueError:
            continue
        if entry_system != system_name:
            continue
        for item in system_entry.get("root_cause_splits", []):
            if str(item.get("root_cause") or "").strip() != root_cause:
                continue
            for identifier in item.get(split, []):
                parts = str(identifier).strip().split("/")
                if len(parts) != 3 or normalize_system(parts[0]) != system_name:
                    raise ValueError(f"Invalid {system_name} case identifier: {identifier}")
                matched.append((parts[1], parts[2]))
    if not matched:
        raise ValueError(f"No {split} cases found for root cause {root_cause!r}")
    return sorted(set(matched), key=lambda item: (item[0], int(item[1])))


def sample_cases(
    cases: List[Tuple[str, str]], sample_size: int, seed: int, no_random: bool
) -> List[Tuple[str, str]]:
    if sample_size <= 0 or sample_size >= len(cases):
        return list(cases)
    if no_random:
        return cases[:sample_size]
    return sorted(random.Random(seed).sample(cases, sample_size))


def result_summary(case_dir: Path, case_id: str) -> Dict[str, Any]:
    result_path = case_dir / "result_raw.json"
    value: Dict[str, Any] = {}
    if result_path.exists():
        value = json.loads(result_path.read_text(encoding="utf-8"))
    return {
        "case": case_id,
        "finished": value.get("finished"),
        "stop_reason": value.get("stop_reason"),
        "steps": value.get("steps_used"),
        "final": bool(str(value.get("Completed") or "").strip()),
        "trace": str(case_dir / f"{case_id}.json"),
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    diagnosis = dict(config.diagnosis)
    system_name = normalize_system(diagnosis.get("system") or "boutique")

    root_causes = parse_csv(args.root_causes)
    if not root_causes:
        raise ValueError("--root-causes must contain at least one root cause.")
    split_file = Path(
        args.case_split_file or diagnosis.get("case_split_file") or ""
    ).expanduser()
    if not split_file.exists() and not args.cases:
        raise FileNotFoundError(f"Case split file not found: {split_file}")

    cases_by_root: Dict[str, List[Tuple[str, str]]] = {}
    selected: List[Tuple[str, str]] = []
    if args.cases:
        manual = [(args.fault_type, case_id) for case_id in parse_csv(args.cases)]
        cases_by_root["manual"] = manual
        selected.extend(manual)
    else:
        for index, root_cause in enumerate(root_causes):
            cases = load_split_cases(split_file, root_cause, args.split, system_name)
            sampled = sample_cases(
                cases,
                sample_size=args.sample_size,
                seed=args.seed + index,
                no_random=args.no_random,
            )
            cases_by_root[root_cause] = sampled
            selected.extend(sampled)
    selected = sorted(set(selected), key=lambda item: (item[0], int(item[1])))

    dataset_root = Path(diagnosis["dataset_root"])
    save_root = Path(args.save_root or diagnosis["save_root"]) / system_name
    max_iterations = args.max_iterations or int(diagnosis.get("max_iterations") or 20)
    if max_iterations <= 4:
        raise ValueError("max_iterations must be greater than 4.")
    prompt_strategy = str(diagnosis.get("prompt_strategy") or "base")
    if prompt_strategy == "icl":
        raise ValueError("ICL is disabled because category-scoped examples leak fault_category.")
    model_name = str(config.model["model"])
    dag_dir = Path(
        diagnosis.get("symptom_dag_dir")
        or f"atom_cards/{system_name}/symptom_dags"
    )
    if not dag_dir.is_absolute():
        dag_dir = AGENT_ROOT / dag_dir

    print("=" * 80)
    print("Lightweight symptom/atom DAG category test")
    print("=" * 80)
    print(f"Fault type      : {args.fault_type} (sampling/output grouping only)")
    print(f"Root causes     : {', '.join(root_causes)}")
    print(f"Split           : {args.split}")
    print(f"Sample/root     : {args.sample_size}")
    print(f"Max iterations  : {max_iterations}")
    print(f"Save root       : {save_root}")
    for root_cause, cases in cases_by_root.items():
        print(f"  {root_cause}: {[f'{kind}/{case}' for kind, case in cases]}")
    print(f"Total unique cases: {len(selected)}")
    if args.dry_run:
        return

    registry = SymptomDagRegistry.load(dag_dir, expected_system=system_name)
    model_runner = build_model_runner(config.model)
    summaries: List[Dict[str, Any]] = []
    for index, (data_fault_type, case_id) in enumerate(selected, start=1):
        print(f"\n[RUN] ({index}/{len(selected)}) {data_fault_type}/case={case_id}")
        case_dir = (
            save_root
            / f"{model_name}_{prompt_strategy}"
            / args.fault_type
            / case_id
        )
        if args.overwrite and case_dir.exists():
            shutil.rmtree(case_dir)
        try:
            run_single_case(
                case_name=case_id,
                fault_root=dataset_root / "benchmark" / system_name / data_fault_type,
                save_root=save_root,
                fault_category=args.fault_type,
                max_iterations=max_iterations,
                prompt_strategy=prompt_strategy,
                model_name=model_name,
                model_runner=model_runner,
                symptom_registry=registry,
                system_name=system_name,
            )
        except Exception as exc:
            print(f"[ERROR] case={case_id}: {exc}")
        summaries.append(result_summary(case_dir, case_id))

    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    for item in summaries:
        print(
            f"case={item['case']} finished={item['finished']} "
            f"stop_reason={item['stop_reason']} steps={item['steps']} "
            f"final={item['final']} trace={item['trace']}"
        )


if __name__ == "__main__":
    main()
