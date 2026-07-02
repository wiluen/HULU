#!/usr/bin/env python3
"""Stage script: merge atoms inside each root cause."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hulu.atom_merge import merge_root_cause_atoms  # noqa: E402
from hulu.config import DEFAULT_ALL_ATOMS_FILE, DEFAULT_MERGE_CHUNK_SIZE, REFINED_ALL_ATOMS_FILE, output_root  # noqa: E402
from hulu.io_utils import load_yaml, normalize_fault_type, write_yaml  # noqa: E402
from hulu.validators import validate_candidate_pool  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge diagnostic atoms for root causes in one fault module.")
    parser.add_argument("--system", default="boutique", help="Benchmark system name, default: boutique.")
    parser.add_argument("--fault-type", default="service", help="Fault module, e.g. service, admission, scheduling, codedefect.")
    parser.add_argument("--root-cause", default="", help="Optional single root cause to merge.")
    parser.add_argument("--force-llm", action="store_true", help="Rerun LLM merge stages.")
    parser.add_argument(
        "--merge-chunk-size",
        type=int,
        default=DEFAULT_MERGE_CHUNK_SIZE,
        help=f"Max raw atoms per verb-bucket LLM merge chunk. Default: {DEFAULT_MERGE_CHUNK_SIZE}. Use 0 to disable.",
    )
    parser.add_argument(
        "--input",
        choices=[DEFAULT_ALL_ATOMS_FILE, REFINED_ALL_ATOMS_FILE],
        default=None,
        help=f"Input aggregate atom file. Defaults to {REFINED_ALL_ATOMS_FILE} when present, else {DEFAULT_ALL_ATOMS_FILE}.",
    )
    return parser.parse_args()


def load_root_atoms(path: Path) -> list[dict]:
    data = load_yaml(path)
    if not isinstance(data, dict) or not isinstance(data.get("candidate_atoms"), list):
        raise ValueError(f"Expected candidate_atoms list in {path}")
    return data["candidate_atoms"]


def resolve_all_atoms_path(out_dir: Path, requested_input: str | None) -> Path:
    if requested_input:
        return out_dir / requested_input
    refined_path = out_dir / REFINED_ALL_ATOMS_FILE
    if refined_path.exists():
        return refined_path
    return out_dir / DEFAULT_ALL_ATOMS_FILE


def assert_atoms_have_index(root_cause: str, root_atoms: list[dict], atom_index: dict[str, dict]) -> None:
    missing = []
    for atom in root_atoms:
        source_case = atom.get("source_case")
        anchor_id = atom.get("anchor_id")
        if isinstance(source_case, str) and isinstance(anchor_id, str):
            atom_id = f"{source_case}_{anchor_id}"
        else:
            atom_id = str(atom)
        if atom_id not in atom_index:
            missing.append(atom_id)
    if missing:
        raise ValueError(
            f"{root_cause}: {len(missing)} root_cause_atoms are not present in the selected aggregate input. "
            f"First missing ids: {missing[:5]}. Rebuild root cause pools with the same input file."
        )


def main() -> int:
    args = parse_args()
    fault_type = normalize_fault_type(args.fault_type)
    out_dir = output_root(args.system, fault_type)
    all_atoms_path = resolve_all_atoms_path(out_dir, args.input)
    all_atoms = load_root_atoms(all_atoms_path)
    atom_index = validate_candidate_pool(all_atoms)
    if args.merge_chunk_size < 0:
        print("error: --merge-chunk-size must be non-negative.", file=sys.stderr)
        return 1

    root_dirs = sorted(path for path in out_dir.iterdir() if path.is_dir() and (path / "root_cause_atoms.yaml").exists())
    if args.root_cause:
        root_dirs = [out_dir / args.root_cause]

    if not root_dirs:
        print(f"error: no root-cause directories found under {out_dir}; run build_root_cause_pools.py first.",
              file=sys.stderr)
        return 1

    print(f"system: {args.system}  |  fault_type: {fault_type}")
    print(f"input: {all_atoms_path}")
    print(
        f"root causes: {len(root_dirs)}  |  final path recovery: enabled  |  "
        f"force_llm: {args.force_llm}  |  merge_chunk_size: {args.merge_chunk_size}"
    )
    print(f"atom_index size: {len(atom_index)}")

    report = {
        "system": args.system,
        "fault_type": fault_type,
        "input": str(all_atoms_path),
        "input_kind": all_atoms_path.name,
        "merge_chunk_size": args.merge_chunk_size,
        "root_causes": {},
    }
    total_input = 0
    total_output = 0
    for idx, root_dir in enumerate(root_dirs, start=1):
        root_cause = root_dir.name
        root_atoms_path = root_dir / "root_cause_atoms.yaml"
        if not root_atoms_path.exists():
            print(f"  [{idx}/{len(root_dirs)}] {root_cause}: skip (missing root_cause_atoms.yaml)")
            continue
        try:
            root_atoms = load_root_atoms(root_atoms_path)
            assert_atoms_have_index(root_cause, root_atoms, atom_index)
            print(f"  [{idx}/{len(root_dirs)}] {root_cause}: merging {len(root_atoms)} atoms...", end=" ", flush=True)
            merged_atoms, merge_report = merge_root_cause_atoms(
                root_cause,
                root_atoms,
                atom_index,
                out_dir,
                args.force_llm,
                args.merge_chunk_size,
            )
            report["root_causes"][root_cause] = {
                **merge_report,
                "output": str(root_dir / "merged_atoms_all_verbs.yaml"),
                "merged_atoms": len(merged_atoms),
            }
            total_input += merge_report["input_atoms"]
            total_output += len(merged_atoms)
            print(f"ok: {len(merged_atoms)} merged atoms")
        except Exception as e:
            print(f"error: {e}")
            report["root_causes"][root_cause] = {"error": str(e)}

    write_yaml(out_dir / "merge_report.yaml", report)
    print(f"\n{'='*50}")
    print("stage: merge_root_cause_atoms")
    print(f"output_dir: {out_dir}")
    print(f"root_cause summary: {total_input} atoms -> {total_output} merged atoms")
    for root, stats in report["root_causes"].items():
        if "error" in stats:
            print(f"  {root}: error: {stats['error']}")
        else:
            print(f"  {root}: {stats['input_atoms']} → {stats['final_merged_atoms']}")
    print(f"report: {out_dir / 'merge_report.yaml'}")
    print(f"{'='*50}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
