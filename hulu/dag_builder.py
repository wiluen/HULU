#!/usr/bin/env python3
"""Build diagnostic DAG from merged atoms and trace atom sequences."""

from __future__ import annotations

from collections import Counter, defaultdict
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


def _compress_consecutive(sequence: list[str]) -> list[str]:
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


def build_raw_edges(
    merged_atoms: list[dict[str, Any]],
    model_dirs: list[Path],
    train_case_ids: list[int],
    fault_type: str = "admission",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build directed edges from trace atom sequences (adjacent pairs only).

    Returns (edges, stats).
    """
    from .io_utils import infer_model_name

    atom_to_merged = {
        source_id: atom["merged_id"]
        for atom in merged_atoms
        for source_id in atom["source_atom_ids"]
    }

    edge_counts: Counter[tuple[str, str]] = Counter()
    entry_counts: Counter[str] = Counter()
    exit_counts: Counter[str] = Counter()
    trace_count = 0
    skipped_files = 0
    unmapped_atoms = 0

    for model_dir in model_dirs:
        model_name = infer_model_name(model_dir)
        for case_id in train_case_ids:
            candidate_path = existing_candidate_path(model_dir, case_id)
            if not candidate_path.exists():
                skipped_files += 1
                continue
            data = load_yaml(candidate_path)
            atoms = data.get("candidate_atoms") if isinstance(data, dict) else None
            if not isinstance(atoms, list):
                continue

            source_case_prefix = f"{model_name}-{fault_type}-case{case_id}"

            sequence: list[str] = []
            for atom in sorted(atoms, key=anchor_sort_key):
                try:
                    atom_id = atom_global_id(atom)
                except ValueError:
                    atom_id = f"{source_case_prefix}_{atom.get('anchor_id', '')}"
                merged_id = atom_to_merged.get(atom_id)
                if merged_id is None:
                    unmapped_atoms += 1
                    continue
                sequence.append(merged_id)

            sequence = _compress_consecutive(sequence)
            if not sequence:
                continue
            trace_count += 1

            entry_counts[sequence[0]] += 1
            exit_counts[sequence[-1]] += 1

            for left, right in zip(sequence, sequence[1:]):
                edge_counts[(left, right)] += 1

    edges = []
    for (left, right), frequency in sorted(
        edge_counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1])
    ):
        support = frequency / trace_count if trace_count > 0 else 0.0
        edges.append({
            "from": left,
            "to": right,
            "frequency": frequency,
            "support": round(support, 3),
        })

    return edges, {
        "traces": trace_count,
        "total_edges": len(edges),
        "total_transitions": sum(edge_counts.values()),
        "unmapped_atoms": unmapped_atoms,
        "skipped_candidate_files": skipped_files,
        "entry_nodes": dict(entry_counts.most_common()),
        "exit_nodes": dict(exit_counts.most_common()),
    }


def _source_cases_from_merged_atoms(merged_atoms: list[dict[str, Any]]) -> list[str]:
    source_cases = set()
    for atom in merged_atoms:
        for source_id in atom.get("source_atom_ids", []):
            if not isinstance(source_id, str) or "_" not in source_id:
                continue
            source_cases.add(source_id.rsplit("_", 1)[0])
    return sorted(source_cases)


def build_raw_edges_from_source_cases(
    merged_atoms: list[dict[str, Any]],
    system: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build edges from each merged atom's exact source trace location."""
    atom_to_merged = {
        source_id: atom["merged_id"]
        for atom in merged_atoms
        for source_id in atom["source_atom_ids"]
    }

    edge_counts: Counter[tuple[str, str]] = Counter()
    entry_counts: Counter[str] = Counter()
    exit_counts: Counter[str] = Counter()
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

        sequence = _compress_consecutive(sequence)
        if not sequence:
            continue
        trace_count += 1
        entry_counts[sequence[0]] += 1
        exit_counts[sequence[-1]] += 1
        for left, right in zip(sequence, sequence[1:]):
            edge_counts[(left, right)] += 1

    edges = []
    for (left, right), frequency in sorted(
        edge_counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1])
    ):
        support = frequency / trace_count if trace_count > 0 else 0.0
        edges.append({
            "from": left,
            "to": right,
            "frequency": frequency,
            "support": round(support, 3),
        })

    return edges, {
        "traces": trace_count,
        "total_edges": len(edges),
        "total_transitions": sum(edge_counts.values()),
        "unmapped_atoms": unmapped_atoms,
        "skipped_candidate_files": skipped_files,
        "entry_nodes": dict(entry_counts.most_common()),
        "exit_nodes": dict(exit_counts.most_common()),
    }


def extract_backbone(
    edges: list[dict[str, Any]],
    entry_nodes: dict[str, int],
    node_types: dict[str, str] | None = None,
) -> tuple[list[str], set[tuple[str, str]]]:
    """Extract backbone path via greedy: start from most frequent entry node,
    follow the highest-support outgoing edge at each step, never revisit.

    Works on ALL edges (no pruning required beforehand). Returns the backbone
    node sequence and the set of edges that belong to the backbone.
    """
    # Build adjacency from all edges, sorted by support desc
    adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for edge in edges:
        adj[edge["from"]].append((edge["to"], edge["support"]))
    for node in adj:
        adj[node].sort(key=lambda x: -x[1])

    # Pick best entry: most frequent entry that has outgoing edges
    best_entry = None
    for node, _ in sorted(entry_nodes.items(), key=lambda x: -x[1]):
        if node in adj:
            best_entry = node
            break

    if best_entry is None:
        for node in adj:
            best_entry = node
            break

    if best_entry is None:
        return [], set()

    # Greedy traversal
    path = [best_entry]
    visited = {best_entry}
    backbone_edges: set[tuple[str, str]] = set()
    current = best_entry

    while current in adj:
        if (node_types or {}).get(current) == "confirmation":
            break
        next_node = None
        for candidate, _ in adj[current]:
            if candidate not in visited:
                next_node = candidate
                break
        if next_node is None:
            break
        backbone_edges.add((current, next_node))
        path.append(next_node)
        visited.add(next_node)
        current = next_node

    return path, backbone_edges


def build_dag(
    root_cause: str,
    merged_atoms: list[dict[str, Any]],
    model_dirs: list[Path],
    train_case_ids: list[int],
    output_dir: Path,
    fault_type: str = "admission",
    system: str = "boutique",
    use_source_cases: bool = False,
) -> dict[str, Any]:
    """Full DAG building pipeline for one root cause.

    1. Build all edges from trace sequences (no pruning)
    2. Extract backbone via greedy on all edges
    3. Mark each edge as on_backbone or not
    4. Write output files

    The DAG is COMPLETE — all observed transitions are preserved.
    The backbone is the highlighted main path through the full graph.
    """
    root_dir = output_dir / root_cause

    # Step 1: all edges
    if use_source_cases:
        all_edges, stats = build_raw_edges_from_source_cases(merged_atoms, system)
    else:
        all_edges, stats = build_raw_edges(merged_atoms, model_dirs, train_case_ids, fault_type=fault_type)

    # Step 2: backbone
    entry_nodes = stats.get("entry_nodes", {})
    node_types = {atom["merged_id"]: str(atom.get("atom_type") or "") for atom in merged_atoms}
    backbone, backbone_edge_set = extract_backbone(all_edges, entry_nodes, node_types)

    # Step 3: mark edges
    marked_edges = []
    for edge in all_edges:
        is_bb = (edge["from"], edge["to"]) in backbone_edge_set
        marked_edges.append({**edge, "on_backbone": is_bb})

    stats["backbone_length"] = len(backbone)

    result = {
        "root_cause": root_cause,
        "stats": stats,
        "backbone": backbone,
        "edges": marked_edges,
    }

    # Write outputs
    write_yaml(root_dir / "candidate_edges.yaml", marked_edges)
    write_yaml(root_dir / "backbone_path.yaml", {
        "root_cause": root_cause,
        "backbone": backbone,
        "trace_count": stats["traces"],
    })
    write_yaml(root_dir / "dag_stats.yaml", stats)

    return result
