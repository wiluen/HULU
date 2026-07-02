from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml


ATOM_KEYS = {
    "atom_id",
    "name",
    "intent",
    "core_action",
    "optional_actions",
    "expected_evidence",
}
DAG_KEYS = {
    "system",
    "symptom_id",
    "name",
    "description",
    "surface_signals",
    "entry_atoms",
    "nodes",
}
NODE_KEYS = {"atom_file", "next"}


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"YAML file not found: {path}")
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"YAML root must be an object: {path}")
    return value


def _string_list(value: Any, field: str, path: Path) -> List[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be a list of strings: {path}")
    return [item.strip() for item in value if item.strip()]


@dataclass(frozen=True)
class AtomSkill:
    atom_id: str
    name: str
    intent: str
    core_action: str
    optional_actions: tuple[str, ...]
    expected_evidence: tuple[str, ...]

    def to_prompt_dict(self) -> Dict[str, Any]:
        return {
            "atom_id": self.atom_id,
            "name": self.name,
            "intent": self.intent,
            "core_action": self.core_action,
            "optional_actions": list(self.optional_actions),
            "expected_evidence": list(self.expected_evidence),
        }

    def summary(self) -> Dict[str, str]:
        return {"atom_id": self.atom_id, "name": self.name, "intent": self.intent}


@dataclass(frozen=True)
class DagNode:
    atom_id: str
    atom_file: Path
    next_atoms: tuple[str, ...]


@dataclass(frozen=True)
class SymptomDag:
    system: str
    symptom_id: str
    name: str
    description: str
    surface_signals: tuple[str, ...]
    entry_atoms: tuple[str, ...]
    nodes: Dict[str, DagNode]

    def catalog_item(self) -> Dict[str, Any]:
        return {
            "symptom_id": self.symptom_id,
            "name": self.name,
            "description": self.description,
            "surface_signals": list(self.surface_signals),
        }


class SymptomDagRegistry:
    """Load minimal symptom DAGs; never inspect observations or match evidence."""

    def __init__(self, dags: Dict[str, SymptomDag], skills: Dict[str, AtomSkill]):
        self.dags = dags
        self.skills = skills

    @classmethod
    def load(cls, dag_dir: str | Path, expected_system: str = "boutique") -> "SymptomDagRegistry":
        directory = Path(dag_dir).resolve()
        files = sorted(directory.glob("*.yaml"))
        if not files:
            raise ValueError(f"No symptom DAG YAML files found in: {directory}")

        dags: Dict[str, SymptomDag] = {}
        skills: Dict[str, AtomSkill] = {}
        skill_sources: Dict[str, Path] = {}
        for path in files:
            raw = _load_yaml(path)
            cls._require_exact_keys(raw, DAG_KEYS, path)
            system = str(raw["system"]).strip()
            if system != expected_system:
                raise ValueError(f"Unsupported DAG system {system!r} in {path}")
            symptom_id = str(raw["symptom_id"]).strip()
            if not symptom_id or symptom_id in dags:
                raise ValueError(f"Missing or duplicate symptom_id {symptom_id!r}: {path}")

            raw_nodes = raw["nodes"]
            if not isinstance(raw_nodes, dict) or not raw_nodes:
                raise ValueError(f"nodes must be a non-empty object: {path}")
            nodes: Dict[str, DagNode] = {}
            for atom_id, raw_node in raw_nodes.items():
                if not isinstance(raw_node, dict):
                    raise ValueError(f"Node {atom_id} must be an object: {path}")
                cls._require_exact_keys(raw_node, NODE_KEYS, path, context=f"node {atom_id}")
                atom_path = (path.parent / str(raw_node["atom_file"])).resolve()
                skill = cls._load_skill(atom_path)
                if skill.atom_id != atom_id:
                    raise ValueError(
                        f"Node ID {atom_id!r} does not match atom_id {skill.atom_id!r}: {atom_path}"
                    )
                if atom_id in skills and skills[atom_id] != skill:
                    raise ValueError(
                        f"Atom {atom_id!r} has conflicting cards: "
                        f"{skill_sources[atom_id]} and {atom_path}"
                    )
                skills[atom_id] = skill
                skill_sources[atom_id] = atom_path
                nodes[atom_id] = DagNode(
                    atom_id=atom_id,
                    atom_file=atom_path,
                    next_atoms=tuple(_string_list(raw_node["next"], "next", path)),
                )

            entries = tuple(_string_list(raw["entry_atoms"], "entry_atoms", path))
            dag = SymptomDag(
                system=system,
                symptom_id=symptom_id,
                name=str(raw["name"]).strip(),
                description=str(raw["description"]).strip(),
                surface_signals=tuple(
                    _string_list(raw["surface_signals"], "surface_signals", path)
                ),
                entry_atoms=entries,
                nodes=nodes,
            )
            cls._validate_graph(dag, path)
            dags[symptom_id] = dag
        return cls(dags=dags, skills=skills)

    @staticmethod
    def _require_exact_keys(
        raw: Dict[str, Any],
        expected: set[str],
        path: Path,
        context: str = "document",
    ) -> None:
        actual = set(raw)
        if actual != expected:
            raise ValueError(
                f"Invalid keys in {context} at {path}; "
                f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
            )

    @classmethod
    def _load_skill(cls, path: Path) -> AtomSkill:
        raw = _load_yaml(path)
        cls._require_exact_keys(raw, ATOM_KEYS, path)
        return AtomSkill(
            atom_id=str(raw["atom_id"]).strip(),
            name=str(raw["name"]).strip(),
            intent=str(raw["intent"]).strip(),
            core_action=str(raw["core_action"]).strip(),
            optional_actions=tuple(
                _string_list(raw["optional_actions"], "optional_actions", path)
            ),
            expected_evidence=tuple(
                _string_list(raw["expected_evidence"], "expected_evidence", path)
            ),
        )

    @staticmethod
    def _validate_graph(dag: SymptomDag, path: Path) -> None:
        node_ids = set(dag.nodes)
        if not dag.entry_atoms or not set(dag.entry_atoms) <= node_ids:
            raise ValueError(f"entry_atoms contain missing nodes: {path}")
        for node in dag.nodes.values():
            missing = set(node.next_atoms) - node_ids
            if missing:
                raise ValueError(f"Node {node.atom_id} references missing children {missing}: {path}")

        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(atom_id: str) -> None:
            if atom_id in visiting:
                raise ValueError(f"Cycle detected at {atom_id}: {path}")
            if atom_id in visited:
                return
            visiting.add(atom_id)
            for child in dag.nodes[atom_id].next_atoms:
                visit(child)
            visiting.remove(atom_id)
            visited.add(atom_id)

        for entry in dag.entry_atoms:
            visit(entry)
        unreachable = node_ids - visited
        if unreachable:
            raise ValueError(f"Unreachable nodes {sorted(unreachable)}: {path}")

    def catalog(self) -> List[Dict[str, Any]]:
        return [self.dags[item].catalog_item() for item in sorted(self.dags)]

    def has_symptom(self, symptom_id: str) -> bool:
        return symptom_id in self.dags

    def frontier(self, symptom_id: str, loaded_atom_ids: Iterable[str]) -> List[AtomSkill]:
        return [
            self.skills[item["atom_id"]]
            for item in self.frontier_summaries(symptom_id, loaded_atom_ids)
        ]

    def frontier_summaries(
        self, symptom_id: str, loaded_atom_ids: Iterable[str]
    ) -> List[Dict[str, Any]]:
        dag = self.dags[symptom_id]
        loaded = set(loaded_atom_ids)
        candidates: List[str] = []
        available_after: Dict[str, List[str]] = {}

        def add(atom_id: str, parent_atom_id: str | None) -> None:
            if atom_id in loaded:
                return
            if atom_id not in loaded and atom_id not in candidates:
                candidates.append(atom_id)
            if parent_atom_id is not None:
                parents = available_after.setdefault(atom_id, [])
                if parent_atom_id not in parents:
                    parents.append(parent_atom_id)

        for entry in dag.entry_atoms:
            add(entry, None)
        for atom_id, node in dag.nodes.items():
            if atom_id in loaded:
                for child in node.next_atoms:
                    add(child, atom_id)

        return [
            {
                **self.skills[atom_id].summary(),
                "available_after": available_after.get(atom_id, []),
                "frontier_reason": self._frontier_reason(
                    dag=dag,
                    atom_id=atom_id,
                    loaded=loaded,
                    parent_count=len(available_after.get(atom_id, [])),
                ),
            }
            for atom_id in candidates
        ]

    @staticmethod
    def _frontier_reason(
        dag: SymptomDag,
        atom_id: str,
        loaded: set[str],
        parent_count: int,
    ) -> str:
        if atom_id in dag.entry_atoms:
            return "entry atom"
        if parent_count > 1:
            return "child of multiple loaded atoms"
        parent_has_loaded_sibling = any(
            atom_id in node.next_atoms
            and any(sibling in loaded for sibling in node.next_atoms if sibling != atom_id)
            for node in dag.nodes.values()
        )
        if parent_has_loaded_sibling:
            return "untested sibling branch"
        return "child of loaded atom"

    def skill(self, atom_id: str) -> AtomSkill:
        return self.skills[atom_id]
