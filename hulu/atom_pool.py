#!/usr/bin/env python3
"""Stage 4: construct root-cause-level candidate atom pools."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from .io_utils import write_yaml


def split_atoms_by_root_cause(all_atoms: list[dict[str, Any]], output_dir: Path) -> dict[str, list[dict[str, Any]]]:
    by_root: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for atom in all_atoms:
        root_cause = ((atom.get("ground_truth") or {}).get("root_cause")) or "unknown"
        by_root[str(root_cause)].append(atom)

    for root_cause, atoms in sorted(by_root.items()):
        root_dir = output_dir / root_cause
        write_yaml(root_dir / "root_cause_atoms.yaml", {"candidate_atoms": atoms})
    return dict(sorted(by_root.items()))

