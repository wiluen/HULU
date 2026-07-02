#!/usr/bin/env python3
"""Stage script: recover candidate DAG edges from merged atoms and atom traces."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hulu.config import output_root  # noqa: E402
from hulu.edge_recovery import recover_candidate_edges, recover_candidate_edges_from_source_cases  # noqa: E402
from hulu.io_utils import default_model_dirs, load_train_case_ids, load_yaml, normalize_fault_type, write_yaml  # noqa: E402
from hulu.validators import validate_merged_atoms  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recover candidate dependency edges for one fault module.")
    parser.add_argument("--system", default="boutique", help="Benchmark system name, default: boutique.")
    parser.add_argument("--fault-type", default="service", help="Fault module, e.g. service, admission, scheduling, codedefect.")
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

    report = {"system": args.system, "fault_type": fault_type, "root_causes": {}}
    all_edges = []
    for root_dir in root_dirs:
        root_cause = root_dir.name
        merged_path = root_dir / "merged_atoms_all_verbs.yaml"
        root_atoms_path = root_dir / "root_cause_atoms.yaml"
        if not merged_path.exists() or not root_atoms_path.exists():
            continue
        root_atoms_data = load_yaml(root_atoms_path)
        source_ids = {
            f"{atom['source_case']}_{atom['anchor_id']}"
            for atom in root_atoms_data.get("candidate_atoms", [])
            if isinstance(atom, dict) and atom.get("source_case") and atom.get("anchor_id")
        }
        merged_atoms = validate_merged_atoms(load_yaml(merged_path), source_ids, start_index=1, renumber=False)
        if args.use_source_cases:
            edges, edge_report = recover_candidate_edges_from_source_cases(root_cause, merged_atoms, args.system, out_dir)
        else:
            edges, edge_report = recover_candidate_edges(root_cause, merged_atoms, model_dirs, train_case_ids, out_dir)
        all_edges.append({"root_cause": root_cause, "candidate_edges": edges})
        report["root_causes"][root_cause] = edge_report

    write_yaml(out_dir / "candidate_edges.yaml", all_edges)
    write_yaml(out_dir / "edge_recovery_report.yaml", report)
    print("stage: recover_candidate_edges")
    print(f"output: {out_dir / 'candidate_edges.yaml'}")
    print("root_cause_summary:")
    for root, stats in report["root_causes"].items():
        print(f"  {root}: traces={stats['traces']}, edges={stats['edges']}, transitions={stats['transitions']}")
    print(f"report: {out_dir / 'edge_recovery_report.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
