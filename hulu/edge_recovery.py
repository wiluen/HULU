#!/usr/bin/env python3
"""Stage 9: recover candidate dependency edges from trace atom sequences."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .config import DEFAULT_CANDIDATE_FILE, REFINED_CANDIDATE_FILE
from .io_utils import (
    anchor_sort_key,
    atom_global_id,
    candidate_path_for_case,
    load_yaml,
    model_dir_for_source_case,
    write_yaml,
)
from .validators import validate_edges


def compress_consecutive(sequence: list[str]) -> list[str]:
    compressed = []
    for item in sequence:
        if not compressed or compressed[-1] != item:
            compressed.append(item)
    return compressed


def existing_candidate_path(model_dir: Path, case_id: int) -> Path:
    refined_path = candidate_path_for_case(model_dir, case_id, REFINED_CANDIDATE_FILE)
    if refined_path.exists():
        return refined_path
    return candidate_path_for_case(model_dir, case_id, DEFAULT_CANDIDATE_FILE)


def recover_candidate_edges(
    root_cause: str,
    merged_atoms: list[dict[str, Any]],
    model_dirs: list[Path],
    train_case_ids: list[int],
    output_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    atom_to_merged = {
        source_id: atom["merged_id"]
        for atom in merged_atoms
        for source_id in atom["source_atom_ids"]
    }
    merged_ids = {atom["merged_id"] for atom in merged_atoms}
    edge_counts: Counter[tuple[str, str]] = Counter()
    trace_count = 0
    skipped_files = 0
    unmapped_atoms = 0

    for model_dir in model_dirs:
        for case_id in train_case_ids:
            candidate_path = existing_candidate_path(model_dir, case_id)
            if not candidate_path.exists():
                skipped_files += 1
                continue
            data = load_yaml(candidate_path)
            atoms = data.get("candidate_atoms") if isinstance(data, dict) else None
            if not isinstance(atoms, list):
                continue
            sequence: list[str] = []
            for atom in sorted(atoms, key=anchor_sort_key):
                atom_id = atom_global_id(atom)
                merged_id = atom_to_merged.get(atom_id)
                if merged_id is None:
                    unmapped_atoms += 1
                    continue
                sequence.append(merged_id)
            sequence = compress_consecutive(sequence)
            if sequence:
                trace_count += 1
            for left, right in zip(sequence, sequence[1:]):
                edge_counts[(left, right)] += 1

    edges = [
        {"from": left, "to": right, "frequency": frequency}
        for (left, right), frequency in sorted(edge_counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    ]
    validate_edges(edges, merged_ids)
    write_yaml(output_dir / root_cause / "candidate_edges.yaml", edges)
    return edges, {
        "traces": trace_count,
        "edges": len(edges),
        "transitions": sum(edge_counts.values()),
        "unmapped_atoms": unmapped_atoms,
        "skipped_candidate_files": skipped_files,
    }


def _source_cases_from_merged_atoms(merged_atoms: list[dict[str, Any]]) -> list[str]:
    source_cases = set()
    for atom in merged_atoms:
        for source_id in atom.get("source_atom_ids", []):
            if not isinstance(source_id, str) or "_" not in source_id:
                continue
            source_cases.add(source_id.rsplit("_", 1)[0])
    return sorted(source_cases)


def recover_candidate_edges_from_source_cases(
    root_cause: str,
    merged_atoms: list[dict[str, Any]],
    system: str,
    output_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Recover edges by following each merged atom's own source_case.

    This is needed for mixed fault modules such as performance, where a root
    cause may include traces originally stored under infrastructure.
    """
    atom_to_merged = {
        source_id: atom["merged_id"]
        for atom in merged_atoms
        for source_id in atom["source_atom_ids"]
    }
    merged_ids = {atom["merged_id"] for atom in merged_atoms}
    edge_counts: Counter[tuple[str, str]] = Counter()
    trace_count = 0
    skipped_files = 0
    unmapped_atoms = 0

    for source_case in _source_cases_from_merged_atoms(merged_atoms):
        model_dir, case_id, _ = model_dir_for_source_case(system, source_case)
        candidate_path = existing_candidate_path(model_dir, case_id)
        if not candidate_path.exists():
            skipped_files += 1
            continue
        data = load_yaml(candidate_path)
        atoms = data.get("candidate_atoms") if isinstance(data, dict) else None
        if not isinstance(atoms, list):
            continue

        sequence: list[str] = []
        for atom in sorted(atoms, key=anchor_sort_key):
            try:
                atom_id = atom_global_id(atom)
            except ValueError:
                atom_id = f"{source_case}_{atom.get('anchor_id', '')}"
            merged_id = atom_to_merged.get(atom_id)
            if merged_id is None:
                unmapped_atoms += 1
                continue
            sequence.append(merged_id)

        sequence = compress_consecutive(sequence)
        if sequence:
            trace_count += 1
        for left, right in zip(sequence, sequence[1:]):
            edge_counts[(left, right)] += 1

    edges = [
        {"from": left, "to": right, "frequency": frequency}
        for (left, right), frequency in sorted(edge_counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    ]
    validate_edges(edges, merged_ids)
    write_yaml(output_dir / root_cause / "candidate_edges.yaml", edges)
    return edges, {
        "traces": trace_count,
        "edges": len(edges),
        "transitions": sum(edge_counts.values()),
        "unmapped_atoms": unmapped_atoms,
        "skipped_candidate_files": skipped_files,
    }
