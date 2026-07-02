#!/usr/bin/env python3
"""Validate extracted atoms and build a clean aggregate atom pool.

This is an implementation-level quality gate between extraction and merging.
It intentionally avoids root-cause-specific repair rules: the script only
revalidates schema/provenance, filters invalid/noisy atoms, and writes refined
per-case and aggregate YAML files.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hulu.config import (  # noqa: E402
    DEFAULT_CANDIDATE_FILE,
    REFINED_ALL_ATOMS_FILE,
    REFINED_CANDIDATE_FILE,
    output_root,
)
from hulu.io_utils import (  # noqa: E402
    default_model_dirs,
    diagnosis_status,
    load_json,
    load_train_case_ids,
    load_yaml,
    normalize_fault_type,
    process_path_for_case,
    source_case_for,
    write_yaml,
)
from hulu.validators import validate_candidate_atoms, validate_candidate_pool  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and normalize extracted candidate atoms.")
    parser.add_argument("--system", default="boutique", help="Benchmark system name, default: boutique.")
    parser.add_argument("--fault-type", default="service", help="Fault module, e.g. service, scheduling, codedefect.")
    parser.add_argument(
        "--model",
        action="append",
        default=None,
        help="Model directory name to process. Can be repeated. The _base suffix may be omitted for default models.",
    )
    parser.add_argument(
        "--include-noisy",
        action="store_true",
        help="Keep atoms marked noisy. By default, only clean atoms are kept.",
    )
    parser.add_argument(
        "--input-file",
        default=DEFAULT_CANDIDATE_FILE,
        help=f"Per-case extracted atom file, default: {DEFAULT_CANDIDATE_FILE}.",
    )
    parser.add_argument(
        "--case-output-file",
        default=REFINED_CANDIDATE_FILE,
        help=f"Per-case normalized output file, default: {REFINED_CANDIDATE_FILE}.",
    )
    parser.add_argument(
        "--aggregate-output-file",
        default=REFINED_ALL_ATOMS_FILE,
        help=f"Aggregate normalized output file, default: {REFINED_ALL_ATOMS_FILE}.",
    )
    return parser.parse_args()


def keep_atom(atom: dict[str, Any], *, include_noisy: bool) -> bool:
    quality = atom.get("quality")
    if quality == "invalid":
        return False
    if quality == "noisy" and not include_noisy:
        return False
    return quality == "clean" or (include_noisy and quality == "noisy")


def main() -> int:
    args = parse_args()
    fault_type = normalize_fault_type(args.fault_type)
    train_case_ids = load_train_case_ids(args.system, fault_type)
    model_dirs = default_model_dirs(args.system, fault_type, args.model)
    out_dir = output_root(args.system, fault_type)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not train_case_ids:
        print(f"error: no training cases found for system={args.system}, fault_type={fault_type}", file=sys.stderr)
        return 1

    all_atoms: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "system": args.system,
        "fault_type": fault_type,
        "input_file": args.input_file,
        "case_output_file": args.case_output_file,
        "aggregate_output_file": args.aggregate_output_file,
        "include_noisy": args.include_noisy,
        "models": {},
        "skipped_cases": [],
    }

    for model_dir in model_dirs:
        model_name = model_dir.parent.name
        model_report = Counter()
        print(f"\nmodel: {model_name} | fault_type: {fault_type}")

        for case_id in train_case_ids:
            process_path = process_path_for_case(model_dir, case_id)
            if not process_path.exists():
                report["skipped_cases"].append({"model": model_name, "case_id": case_id, "reason": "missing_process_json"})
                model_report["missing_process_json"] += 1
                continue

            data = load_json(process_path)
            status = diagnosis_status(data)
            if status != "success":
                report["skipped_cases"].append({"model": model_name, "case_id": case_id, "reason": status or "missing_status"})
                model_report[f"skipped_{status or 'missing_status'}"] += 1
                continue

            raw_path = model_dir / str(case_id) / args.input_file
            if not raw_path.exists():
                report["skipped_cases"].append({"model": model_name, "case_id": case_id, "reason": "missing_candidate_atoms"})
                model_report["missing_candidate_atoms"] += 1
                continue

            source_case = source_case_for(model_dir, case_id, fault_type)
            try:
                validated = validate_candidate_atoms(load_yaml(raw_path), data, source_case)
                kept_atoms = []
                quality_counts = Counter()
                for atom in validated["candidate_atoms"]:
                    quality_counts[str(atom.get("quality") or "unknown")] += 1
                    if keep_atom(atom, include_noisy=args.include_noisy):
                        kept_atoms.append(atom)

                write_yaml(model_dir / str(case_id) / args.case_output_file, {"candidate_atoms": kept_atoms})
                all_atoms.extend(kept_atoms)
                model_report["success_cases"] += 1
                model_report["input_atoms"] += len(validated["candidate_atoms"])
                model_report["kept_atoms"] += len(kept_atoms)
                for quality, count in quality_counts.items():
                    model_report[f"quality_{quality}"] += count
            except Exception as exc:
                report["skipped_cases"].append({"model": model_name, "case_id": case_id, "reason": f"error: {exc}"})
                model_report["errors"] += 1

        report["models"][model_name] = dict(model_report)
        print(f"  kept {model_report['kept_atoms']} / {model_report['input_atoms']} atoms")

    validate_candidate_pool(all_atoms)
    write_yaml(out_dir / args.aggregate_output_file, {"candidate_atoms": all_atoms})
    write_yaml(out_dir / "atom_validation_report.yaml", report)

    print("\nstage: validate_and_normalize_atoms")
    print(f"aggregate atoms: {len(all_atoms)}")
    print(f"output: {out_dir / args.aggregate_output_file}")
    print(f"report: {out_dir / 'atom_validation_report.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
