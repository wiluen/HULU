#!/usr/bin/env python3
"""Stage script: extract candidate atoms from successful training traces."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hulu.atom_extraction import collect_candidate_atoms  # noqa: E402
from hulu.config import output_root  # noqa: E402
from hulu.io_utils import default_model_dirs, load_train_case_ids, normalize_fault_type, write_yaml  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract candidate diagnostic atoms for one fault module.")
    parser.add_argument("--system", default="boutique", help="Benchmark system name, default: boutique.")
    parser.add_argument("--fault-type", default="service", help="Fault module, e.g. service, admission, scheduling, codedefect.")
    parser.add_argument(
        "--model",
        action="append",
        default=None,
        help=(
            "Model directory name to process. Can be repeated. "
            "Examples: qwen3.5-plus_base, gpt-5-ca_base, deepseek-v3.2_base. "
            "The _base suffix may be omitted for default models."
        ),
    )
    parser.add_argument("--force-llm", action="store_true", help="Ignore cached candidate_atoms_v3.yaml and re-run LLM annotation.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    fault_type = normalize_fault_type(args.fault_type)
    train_case_ids = load_train_case_ids(args.system, fault_type)
    model_dirs = default_model_dirs(args.system, fault_type, args.model)
    out_dir = output_root(args.system, fault_type)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not train_case_ids:
        print(f"error: no training cases found for system={args.system}, fault_type={fault_type}.", file=sys.stderr)
        return 1
    missing_model_dirs = [path for path in model_dirs if not path.exists()]
    if missing_model_dirs:
        print("error: missing model/fault directories:", file=sys.stderr)
        for path in missing_model_dirs:
            print(f"  - {path}", file=sys.stderr)
        return 1

    print(f"system: {args.system}  |  fault_type: {fault_type}")
    print(f"training cases: {len(train_case_ids)}  |  models: {len(model_dirs)}")
    print("model directories:")
    for model_dir in model_dirs:
        print(f"  - {model_dir}")
    print(f"max pairs: {len(model_dirs) * len(train_case_ids)}")
    print(f"force_llm: {args.force_llm}  |  output: {out_dir}")

    all_atoms, report = collect_candidate_atoms(model_dirs, train_case_ids, out_dir, args.force_llm, fault_type)
    write_yaml(out_dir / "atom_extraction_report.yaml", report)

    print(f"\n{'='*50}")
    print("stage: extract_candidate_atoms")
    print(f"system: {args.system}  |  fault_type: {fault_type}")
    print(f"training cases: {len(train_case_ids)}")
    print(f"atoms: {len(all_atoms)}")
    print(f"output: {out_dir / 'all_atoms.yaml'}")
    print(f"report: {out_dir / 'atom_extraction_report.yaml'}")
    print(f"{'='*50}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
