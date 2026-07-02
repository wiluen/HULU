#!/usr/bin/env python3
"""Stage script: build and prune diagnostic DAG for each root cause."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hulu.config import output_root  # noqa: E402
from hulu.dag_builder import build_dag  # noqa: E402
from hulu.io_utils import (  # noqa: E402
    default_model_dirs,
    load_train_case_ids,
    load_yaml,
    normalize_fault_type,
    write_yaml,
)
from hulu.validators import validate_merged_atoms  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and prune diagnostic DAG for each root cause.")
    parser.add_argument("--system", default="boutique", help="Benchmark system name, default: boutique.")
    parser.add_argument("--fault-type", default="admission", help="Fault module.")
    parser.add_argument("--root-cause", default="", help="Optional single root cause to process.")
    parser.add_argument(
        "--use-source-cases",
        action="store_true",
        help="Recover each trace from the source_case recorded in merged atoms. Useful when one pool mixes traces from multiple fault modules.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    fault_type = normalize_fault_type(args.fault_type)
    out_dir = output_root(args.system, fault_type)
    train_case_ids = load_train_case_ids(args.system, fault_type)
    model_dirs = default_model_dirs(args.system, fault_type)

    root_dirs = sorted(path for path in out_dir.iterdir() if path.is_dir())
    if args.root_cause:
        root_dirs = [out_dir / args.root_cause]

    if not root_dirs:
        print(f"error: no root-cause directories found under {out_dir}.", file=sys.stderr)
        return 1

    print(f"system: {args.system}  |  fault_type: {fault_type}")
    print(f"root causes: {len(root_dirs)}  |  traces: {len(train_case_ids)}  |  models: {len(model_dirs)}")

    report = {"system": args.system, "fault_type": fault_type, "root_causes": {}}
    total_edges = 0

    for idx, root_dir in enumerate(root_dirs, start=1):
        root_cause = root_dir.name
        merged_path = root_dir / "merged_atoms_all_verbs.yaml"
        root_atoms_path = root_dir / "root_cause_atoms.yaml"

        if not merged_path.exists() or not root_atoms_path.exists():
            print(f"  [{idx}/{len(root_dirs)}] {root_cause}: skip (missing merged_atoms or root_cause_atoms)")
            continue

        # Load and validate merged atoms
        root_atoms_data = load_yaml(root_atoms_path)
        source_ids = {
            f"{atom['source_case']}_{atom['anchor_id']}"
            for atom in root_atoms_data.get("candidate_atoms", [])
            if isinstance(atom, dict) and atom.get("source_case") and atom.get("anchor_id")
        }
        merged_atoms = validate_merged_atoms(load_yaml(merged_path), source_ids, start_index=1, renumber=False)

        # Build DAG
        print(f"  [{idx}/{len(root_dirs)}] {root_cause}: {len(merged_atoms)} merged atoms -> building DAG...", end=" ", flush=True)
        result = build_dag(
            root_cause, merged_atoms, model_dirs, train_case_ids, out_dir,
            fault_type=fault_type,
            system=args.system,
            use_source_cases=args.use_source_cases,
        )
        stats = result["stats"]
        total_edges += stats["total_edges"]
        backbone_str = " -> ".join(result["backbone"]) if result["backbone"] else "(none)"
        print(f"ok: {stats['total_edges']} edges, backbone ({len(result['backbone'])}): {backbone_str}")

        report["root_causes"][root_cause] = stats

    write_yaml(out_dir / "dag_report.yaml", report)
    print(f"\n{'='*50}")
    print("stage: build_dag")
    print(f"total_edges: {total_edges}")
    for root, stats in report["root_causes"].items():
        print(f"  {root}: {stats['total_edges']} edges, backbone ({stats.get('backbone_length', 0)} nodes)")
    print(f"report: {out_dir / 'dag_report.yaml'}")
    print(f"{'='*50}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
