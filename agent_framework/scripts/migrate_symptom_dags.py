from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLOUDOPSBENCH_ROOT = PROJECT_ROOT.parent
SOURCE_DAG_DIR = (
    CLOUDOPSBENCH_ROOT
    / "cloudops_agent_atom_router_v4_symptom_dag"
    / "atom_cards/boutique/global_tree/symptom_subtree_dag_no_overlay"
)
TARGET_DAG_DIR = PROJECT_ROOT / "atom_cards/boutique/symptom_dags"
TARGET_ATOM_DIR = PROJECT_ROOT / "atom_cards/boutique/atoms"


def load_yaml(path: Path) -> Dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML object: {path}")
    return value


def dump_yaml(path: Path, value: Dict[str, Any]) -> None:
    path.write_text(
        yaml.safe_dump(value, sort_keys=False, allow_unicode=True, width=100),
        encoding="utf-8",
    )


def migrate() -> tuple[int, int]:
    TARGET_DAG_DIR.mkdir(parents=True, exist_ok=True)
    TARGET_ATOM_DIR.mkdir(parents=True, exist_ok=True)
    dag_files = sorted(SOURCE_DAG_DIR.glob("*.yaml"))
    if len(dag_files) != 12:
        raise ValueError(f"Expected 12 source DAGs, found {len(dag_files)}")

    # These directories are generated artifacts. Remove stale DAGs/cards from
    # earlier compilations before rebuilding from the final v4 overlays.
    for path in TARGET_DAG_DIR.glob("*.yaml"):
        path.unlink()
    for path in TARGET_ATOM_DIR.glob("*.yaml"):
        path.unlink()

    migrated_sources: Dict[Path, Path] = {}
    atom_ids: Dict[str, Dict[str, Any]] = {}
    for source_dag_path in dag_files:
        source_dag = load_yaml(source_dag_path)
        nodes: Dict[str, Dict[str, Any]] = {}
        for atom_id, source_node in source_dag["nodes"].items():
            source_atom_path = (
                source_dag_path.parent / source_node["atom_file"]
            ).resolve()
            target_atom_path = TARGET_ATOM_DIR / source_atom_path.name
            source_atom = load_yaml(source_atom_path)
            minimal_atom = {
                "atom_id": source_atom["atom_id"],
                "name": source_atom["name"],
                "intent": source_atom["diagnostic_intent"],
                "core_action": source_atom["primary_path"],
                "optional_actions": source_atom["alternative_paths"],
                "expected_evidence": source_atom["expected_evidence_output"],
            }
            previous = atom_ids.get(atom_id)
            if previous is not None and previous != minimal_atom:
                raise ValueError(f"Conflicting source definitions for atom {atom_id}")
            atom_ids[atom_id] = minimal_atom
            if source_atom_path not in migrated_sources:
                dump_yaml(target_atom_path, minimal_atom)
                migrated_sources[source_atom_path] = target_atom_path

            next_atoms = []
            for edge in source_node.get("next") or []:
                if isinstance(edge, dict):
                    next_atoms.append(str(edge["to"]))
                else:
                    next_atoms.append(str(edge))
            nodes[atom_id] = {
                "atom_file": f"../atoms/{target_atom_path.name}",
                "next": next_atoms,
            }

        symptom_id = source_dag["global_symptom_id"]
        minimal_dag = {
            "system": "boutique",
            "symptom_id": symptom_id,
            "name": symptom_id.replace("_", " "),
            "description": str(source_dag["description"]).strip(),
            "surface_signals": source_dag["surface_triggers"],
            "entry_atoms": source_dag["entry_atoms"],
            "nodes": nodes,
        }
        dump_yaml(TARGET_DAG_DIR / source_dag_path.name, minimal_dag)

    if len(migrated_sources) != 77:
        raise ValueError(f"Expected 77 unique atom cards, found {len(migrated_sources)}")
    return len(dag_files), len(migrated_sources)


if __name__ == "__main__":
    dag_count, atom_count = migrate()
    print(f"Migrated {dag_count} symptom DAGs and {atom_count} atom cards.")
