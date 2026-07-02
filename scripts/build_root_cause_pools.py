#!/usr/bin/env python3
"""Stage script: split all candidate atoms into root-cause-level pools."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hulu.atom_pool import split_atoms_by_root_cause  # noqa: E402
from hulu.config import DEFAULT_ALL_ATOMS_FILE, REFINED_ALL_ATOMS_FILE, output_root  # noqa: E402
from hulu.io_utils import load_yaml, normalize_fault_type, write_yaml  # noqa: E402
from hulu.validators import validate_candidate_pool  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build root-cause-level atom pools from all_atoms.yaml.")
    parser.add_argument("--system", default="boutique", help="Benchmark system name, default: boutique.")
    parser.add_argument("--fault-type", default="service", help="Fault module, e.g. service, admission, scheduling, codedefect.")
    parser.add_argument(
        "--input",
        choices=[DEFAULT_ALL_ATOMS_FILE, REFINED_ALL_ATOMS_FILE],
        default=None,
        help=f"Input aggregate atom file. Defaults to {REFINED_ALL_ATOMS_FILE} when present, else {DEFAULT_ALL_ATOMS_FILE}.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    fault_type = normalize_fault_type(args.fault_type)
    out_dir = output_root(args.system, fault_type)
    if args.input:
        all_atoms_path = out_dir / args.input
    else:
        refined_path = out_dir / REFINED_ALL_ATOMS_FILE
        all_atoms_path = refined_path if refined_path.exists() else out_dir / DEFAULT_ALL_ATOMS_FILE
    data = load_yaml(all_atoms_path)
    if not isinstance(data, dict) or not isinstance(data.get("candidate_atoms"), list):
        raise ValueError(f"Expected candidate_atoms list in {all_atoms_path}")

    atoms = data["candidate_atoms"]
    validate_candidate_pool(atoms)
    by_root = split_atoms_by_root_cause(atoms, out_dir)
    report = {
        "system": args.system,
        "fault_type": fault_type,
        "input": str(all_atoms_path),
        "input_kind": all_atoms_path.name,
        "root_causes": {root: {"atoms": len(root_atoms)} for root, root_atoms in by_root.items()},
    }
    write_yaml(out_dir / "root_cause_pool_report.yaml", report)

    print("stage: build_root_cause_pools")
    print(f"input: {all_atoms_path}")
    print("root_cause_counts:")
    for root, root_atoms in by_root.items():
        print(f"  {root}: {len(root_atoms)}")
    print(f"report: {out_dir / 'root_cause_pool_report.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
