#!/usr/bin/env python3
"""Compose symptom-level atom DAGs from root-cause backbone paths.

The script keeps the topology deterministic:

1. Load short root-cause backbone paths and their merged atoms.
2. Ask an LLM only for a symptom-level atom merge plan.
3. Project each original backbone path through that merge plan.
4. Recover DAG edges from projected paths and write runtime-ready atom cards.

This fills the provenance gap between root-cause backbone atoms and the final
symptom-organized DAG atoms.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hulu.config import OUTPUT_ROOT, PROMPT_DIR, output_root  # noqa: E402
from hulu.io_utils import load_yaml, normalize_fault_type, write_yaml  # noqa: E402
from hulu.llm_client import call_yaml_with_retry, extract_llm_defaults  # noqa: E402


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "boutique_symptom_groups.yaml"
DEFAULT_OUTPUT_NAME = "symptom_dags_from_backbones"
DEFAULT_PROMPT = PROMPT_DIR / "symptom_dag_composition.md"
ATOM_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build symptom-level DAGs by LLM-assisted prefix composition of root-cause backbone atoms."
    )
    parser.add_argument("--system", default="boutique")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--output-dir",
        default="",
        help=(
            "Output directory. Default: outputs/<system>/symptom_dags_from_backbones. "
            "The script writes atom_cards/<system> under this directory."
        ),
    )
    parser.add_argument(
        "--backbone-root",
        default="",
        help=(
            "Optional root containing <category>/<root_cause>/backbone_path.yaml. "
            "Default: outputs/<system>/<category>/<root_cause>."
        ),
    )
    parser.add_argument(
        "--merged-root",
        default="",
        help=(
            "Optional root containing <category>/<root_cause>/merged_atoms_all_verbs.yaml. "
            "Default: outputs/<system>/<category>/<root_cause>."
        ),
    )
    parser.add_argument(
        "--prompt",
        default="",
        help="Prompt file for symptom-level merge-plan generation. Default: prompts/symptom_dag_composition.md.",
    )
    parser.add_argument("--symptom", action="append", default=None, help="Build only this symptom_id. Can be repeated.")
    parser.add_argument("--force-llm", action="store_true", help="Re-run LLM even when a cached merge plan exists.")
    parser.add_argument(
        "--reuse-plan-dir",
        default="",
        help=(
            "Reuse cached symptom merge plans from this directory and filter them to current source_ids. "
            "This avoids calling the LLM."
        ),
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Never call LLM. Use --reuse-plan-dir if available, otherwise fall back to singleton plan.",
    )
    parser.add_argument(
        "--singleton-plan",
        action="store_true",
        help="Do not call LLM; keep every source atom as its own symptom atom. Useful for dry structural checks.",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Skip root causes whose HULU backbone output is missing instead of failing.",
    )
    return parser.parse_args()


def slug(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_]+", "_", value.strip().lower())
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "atom"


def unique_list(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        item = str(value).strip()
        if item and item not in seen:
            seen.add(item)
            output.append(item)
    return output


def scoped_atom_id(symptom_id: str, atom_id: str) -> str:
    prefix = slug(symptom_id)
    atom = str(atom_id).strip()
    if atom.startswith(f"{prefix}."):
        return atom
    return f"{prefix}.{atom}"


def load_merged_by_id(root_dir: Path) -> dict[str, dict[str, Any]]:
    path = root_dir / "merged_atoms_all_verbs.yaml"
    atoms = load_yaml(path)
    if not isinstance(atoms, list):
        raise ValueError(f"Expected merged atom list: {path}")
    return {str(atom["merged_id"]): atom for atom in atoms if isinstance(atom, dict) and atom.get("merged_id")}


def load_backbone(root_dir: Path) -> tuple[list[str], int]:
    path = root_dir / "backbone_path.yaml"
    data = load_yaml(path)
    if not isinstance(data, dict):
        raise ValueError(f"Expected backbone object: {path}")
    backbone = [str(item) for item in data.get("backbone") or []]
    if not backbone:
        raise ValueError(f"Empty backbone: {path}")
    trace_count = int(data.get("trace_count") or 0)
    return backbone, trace_count


def compact_atom_for_llm(source_id: str, category: str, root_cause: str, merged_id: str, atom: dict[str, Any]) -> dict[str, Any]:
    when_to_load = atom.get("when_to_load") or {}
    return {
        "source_id": source_id,
        "category": category,
        "root_cause": root_cause,
        "merged_id": merged_id,
        "atom_type": str(atom.get("atom_type") or ""),
        "action_verb": str(atom.get("action_verb") or ""),
        "diagnostic_intent": str(atom.get("diagnostic_intent") or ""),
        "precondition": str(atom.get("precondition") or ""),
        "when_to_load": {
            "hard": [str(item) for item in when_to_load.get("hard") or []],
            "soft": [str(item) for item in when_to_load.get("soft") or []],
            "negative": [str(item) for item in when_to_load.get("negative") or []],
        },
        "primary_path": str(atom.get("primary_path") or ""),
        "alternative_paths": [str(item) for item in atom.get("alternative_paths") or []],
        "expected_evidence_output": [str(item) for item in atom.get("expected_evidence_output") or []],
    }


def load_symptom_sources(
    system: str,
    symptom_id: str,
    symptom_cfg: dict[str, Any],
    allow_missing: bool,
    backbone_root: Path | None = None,
    merged_root: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    source_atoms: list[dict[str, Any]] = []
    source_paths: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for item in symptom_cfg.get("root_causes") or []:
        category = normalize_fault_type(str(item.get("category") or ""))
        root_cause = str(item.get("root_cause") or "").strip()
        if not category or not root_cause:
            raise ValueError(f"{symptom_id}: invalid root cause entry: {item}")
        backbone_dir = (backbone_root / category / root_cause) if backbone_root else (output_root(system, category) / root_cause)
        merged_dir = (merged_root / category / root_cause) if merged_root else (output_root(system, category) / root_cause)
        if not (backbone_dir / "backbone_path.yaml").exists() or not (merged_dir / "merged_atoms_all_verbs.yaml").exists():
            record = {
                "category": category,
                "root_cause": root_cause,
                "backbone_path": str(backbone_dir / "backbone_path.yaml"),
                "merged_path": str(merged_dir / "merged_atoms_all_verbs.yaml"),
                "reason": "missing_file",
            }
            if allow_missing:
                missing.append(record)
                continue
            raise FileNotFoundError(
                f"{symptom_id}: missing backbone/merged atoms for {category}/{root_cause}: "
                f"backbone={backbone_dir}, merged={merged_dir}"
            )
        try:
            backbone, trace_count = load_backbone(backbone_dir)
        except ValueError as exc:
            record = {
                "category": category,
                "root_cause": root_cause,
                "backbone_path": str(backbone_dir / "backbone_path.yaml"),
                "merged_path": str(merged_dir / "merged_atoms_all_verbs.yaml"),
                "reason": str(exc),
            }
            if allow_missing:
                missing.append(record)
                continue
            raise
        merged_by_id = load_merged_by_id(merged_dir)
        path_sources: list[str] = []
        for merged_id in backbone:
            if merged_id not in merged_by_id:
                raise ValueError(f"{symptom_id}: {category}/{root_cause} backbone references missing atom {merged_id}")
            source_id = f"{category}/{root_cause}/{merged_id}"
            path_sources.append(source_id)
            source_atoms.append(
                {
                    "source_id": source_id,
                    "category": category,
                    "root_cause": root_cause,
                    "merged_id": merged_id,
                    "atom": merged_by_id[merged_id],
                }
            )
        source_paths.append(
            {
                "category": category,
                "root_cause": root_cause,
                "trace_count": trace_count,
                "source_ids": path_sources,
            }
        )
    return source_atoms, source_paths, missing


def build_user_prompt(symptom_id: str, symptom_cfg: dict[str, Any], source_atoms: list[dict[str, Any]], source_paths: list[dict[str, Any]]) -> str:
    payload = {
        "symptom_id": symptom_id,
        "name": symptom_cfg.get("name", symptom_id.replace("_", " ")),
        "description": symptom_cfg.get("description", ""),
        "surface_signals": symptom_cfg.get("surface_signals") or [],
        "source_paths": source_paths,
        "source_atoms": [
            compact_atom_for_llm(
                item["source_id"],
                item["category"],
                item["root_cause"],
                item["merged_id"],
                item["atom"],
            )
            for item in source_atoms
        ],
    }
    import yaml

    return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=120)


def singleton_plan(symptom_id: str, source_atoms: list[dict[str, Any]]) -> dict[str, Any]:
    merged_atoms = []
    seen_ids: set[str] = set()
    for item in source_atoms:
        atom = item["atom"]
        base_id = f"{slug(symptom_id)}.{item['category']}.{slug(str(atom.get('diagnostic_intent') or item['merged_id']))}"
        atom_id = base_id[:90].rstrip("._-")
        suffix = 2
        while atom_id in seen_ids:
            atom_id = f"{base_id[:80].rstrip('._-')}_{suffix}"
            suffix += 1
        seen_ids.add(atom_id)
        merged_atoms.append(
            {
                "symptom_atom_id": atom_id,
                "source_ids": [item["source_id"]],
                "name": slug(atom_id.split(".")[-1]),
                "intent": str(atom.get("diagnostic_intent") or ""),
                "core_action": str(atom.get("primary_path") or ""),
                "optional_actions": [str(value) for value in atom.get("alternative_paths") or []],
                "expected_evidence": [str(value) for value in atom.get("expected_evidence_output") or []],
            }
        )
    return {"symptom_id": symptom_id, "merged_atoms": merged_atoms}


def plan_from_cached_plan(
    symptom_id: str,
    cached_plan: dict[str, Any],
    source_atoms: list[dict[str, Any]],
) -> dict[str, Any]:
    source_ids = {item["source_id"] for item in source_atoms}
    used: set[str] = set()
    merged_atoms: list[dict[str, Any]] = []
    seen_atom_ids: set[str] = set()

    for atom in cached_plan.get("merged_atoms") or []:
        if not isinstance(atom, dict):
            continue
        kept_ids = [str(source_id) for source_id in atom.get("source_ids") or [] if str(source_id) in source_ids]
        if not kept_ids:
            continue
        atom_id = str(atom.get("symptom_atom_id") or "").strip()
        if not atom_id or atom_id in seen_atom_ids:
            base = atom_id or "cached_atom"
            suffix = 2
            while not atom_id or atom_id in seen_atom_ids:
                atom_id = f"{base}_{suffix}"
                suffix += 1
        atom_id = scoped_atom_id(symptom_id, atom_id)
        if atom_id in seen_atom_ids:
            base = atom_id[:80].rstrip("._-")
            suffix = 2
            while atom_id in seen_atom_ids:
                atom_id = f"{base}_{suffix}"
                suffix += 1
        seen_atom_ids.add(atom_id)
        used.update(kept_ids)
        merged_atoms.append(
            {
                "symptom_atom_id": atom_id,
                "source_ids": kept_ids,
                "name": str(atom.get("name") or atom_id.split(".")[-1]),
                "intent": str(atom.get("intent") or ""),
                "core_action": str(atom.get("core_action") or ""),
                "optional_actions": [str(value) for value in atom.get("optional_actions") or []],
                "expected_evidence": [str(value) for value in atom.get("expected_evidence") or []],
            }
        )

    remaining = [item for item in source_atoms if item["source_id"] not in used]
    if remaining:
        fallback = singleton_plan(symptom_id, remaining)
        for atom in fallback["merged_atoms"]:
            atom_id = atom["symptom_atom_id"]
            if atom_id in seen_atom_ids:
                base = atom_id[:80].rstrip("._-")
                suffix = 2
                while atom_id in seen_atom_ids:
                    atom_id = f"{base}_{suffix}"
                    suffix += 1
                atom = {**atom, "symptom_atom_id": atom_id}
            seen_atom_ids.add(atom_id)
            merged_atoms.append(atom)

    return {"symptom_id": symptom_id, "merged_atoms": merged_atoms}


def validate_plan(plan: Any, symptom_id: str, source_ids: set[str]) -> dict[str, Any]:
    if not isinstance(plan, dict):
        raise ValueError("LLM plan must be a YAML object.")
    if str(plan.get("symptom_id") or "") != symptom_id:
        raise ValueError(f"Plan symptom_id mismatch: expected {symptom_id}, got {plan.get('symptom_id')}")
    merged_atoms = plan.get("merged_atoms")
    if not isinstance(merged_atoms, list) or not merged_atoms:
        raise ValueError("merged_atoms must be a non-empty list.")

    covered: list[str] = []
    atom_ids: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for index, atom in enumerate(merged_atoms, start=1):
        if not isinstance(atom, dict):
            raise ValueError(f"merged_atoms[{index}] must be an object.")
        required = {"symptom_atom_id", "source_ids", "name", "intent", "core_action", "optional_actions", "expected_evidence"}
        missing = required - set(atom)
        if missing:
            raise ValueError(f"merged_atoms[{index}] missing fields: {sorted(missing)}")
        atom_id = str(atom["symptom_atom_id"]).strip()
        if not ATOM_ID_RE.fullmatch(atom_id):
            raise ValueError(f"Invalid symptom_atom_id {atom_id!r}; use letters, numbers, _, -, or .")
        if atom_id in atom_ids:
            raise ValueError(f"Duplicate symptom_atom_id: {atom_id}")
        atom_ids.add(atom_id)
        ids = unique_list([str(item) for item in atom.get("source_ids") or []])
        if not ids:
            raise ValueError(f"{atom_id}: source_ids must be non-empty.")
        extra = set(ids) - source_ids
        if extra:
            raise ValueError(f"{atom_id}: unknown source_ids: {sorted(extra)}")
        covered.extend(ids)
        optional = unique_list([str(item) for item in atom.get("optional_actions") or []])
        expected = unique_list([str(item) for item in atom.get("expected_evidence") or []])
        if not str(atom.get("intent") or "").strip():
            raise ValueError(f"{atom_id}: intent must be non-empty.")
        if not str(atom.get("core_action") or "").strip():
            raise ValueError(f"{atom_id}: core_action must be non-empty.")
        if not expected:
            raise ValueError(f"{atom_id}: expected_evidence must be non-empty.")
        normalized.append(
            {
                "symptom_atom_id": atom_id,
                "source_ids": ids,
                "name": str(atom["name"]).strip() or atom_id.split(".")[-1],
                "intent": str(atom["intent"]).strip(),
                "core_action": str(atom["core_action"]).strip(),
                "optional_actions": optional,
                "expected_evidence": expected,
            }
        )

    counts = Counter(covered)
    missing_sources = source_ids - set(covered)
    duplicates = sorted(source_id for source_id, count in counts.items() if count != 1)
    if missing_sources or duplicates:
        raise ValueError(
            "Source coverage must be exact once. "
            f"missing={sorted(missing_sources)}, duplicate_or_bad={duplicates}"
        )
    return {"symptom_id": symptom_id, "merged_atoms": normalized}


def validate_plan_topology(plan: dict[str, Any], source_paths: list[dict[str, Any]]) -> None:
    source_to_symptom = {
        source_id: atom["symptom_atom_id"]
        for atom in plan["merged_atoms"]
        for source_id in atom["source_ids"]
    }
    edge_counts: Counter[tuple[str, str]] = Counter()
    entry_counts: Counter[str] = Counter()
    node_ids = {atom["symptom_atom_id"] for atom in plan["merged_atoms"]}

    for path in source_paths:
        projected = compress_consecutive([source_to_symptom[source_id] for source_id in path["source_ids"]])
        repeated = sorted({atom_id for atom_id in projected if projected.count(atom_id) > 1})
        if repeated:
            raise ValueError(
                "Projected path revisits merged symptom atoms. "
                f"{path['category']}/{path['root_cause']} repeated={repeated}, projected={projected}"
            )
        if projected:
            entry_counts[projected[0]] += 1
        for left, right in zip(projected, projected[1:]):
            if left != right:
                edge_counts[(left, right)] += 1

    entry_atoms = [node for node, _ in entry_counts.most_common()] or sorted(node_ids)
    topological_order(node_ids, edge_counts, entry_atoms)


def get_or_build_plan(
    symptom_id: str,
    symptom_cfg: dict[str, Any],
    source_atoms: list[dict[str, Any]],
    source_paths: list[dict[str, Any]],
    plan_path: Path,
    system_prompt: str,
    force_llm: bool,
    use_singleton: bool,
    reuse_plan_path: Path | None = None,
    no_llm: bool = False,
) -> dict[str, Any]:
    source_ids = {item["source_id"] for item in source_atoms}
    if use_singleton:
        plan = singleton_plan(symptom_id, source_atoms)
        plan = validate_plan(plan, symptom_id, source_ids)
        validate_plan_topology(plan, source_paths)
        return plan
    if reuse_plan_path and reuse_plan_path.exists() and not force_llm:
        try:
            plan = plan_from_cached_plan(symptom_id, load_yaml(reuse_plan_path), source_atoms)
            plan = validate_plan(plan, symptom_id, source_ids)
            validate_plan_topology(plan, source_paths)
            write_yaml(plan_path, plan)
            return plan
        except Exception as exc:
            if not no_llm:
                print(f"  cached plan fallback to LLM: {exc}")
            else:
                print(f"  cached plan invalid; fallback to singleton: {exc}")
                plan = singleton_plan(symptom_id, source_atoms)
                plan = validate_plan(plan, symptom_id, source_ids)
                validate_plan_topology(plan, source_paths)
                write_yaml(plan_path, plan)
                return plan
    if plan_path.exists() and not force_llm:
        plan = validate_plan(load_yaml(plan_path), symptom_id, source_ids)
        validate_plan_topology(plan, source_paths)
        return plan
    if no_llm:
        plan = singleton_plan(symptom_id, source_atoms)
        plan = validate_plan(plan, symptom_id, source_ids)
        validate_plan_topology(plan, source_paths)
        write_yaml(plan_path, plan)
        return plan

    user_prompt = build_user_prompt(symptom_id, symptom_cfg, source_atoms, source_paths)

    def _validate(parsed: Any) -> None:
        plan = validate_plan(parsed, symptom_id, source_ids)
        validate_plan_topology(plan, source_paths)

    parsed = call_yaml_with_retry(
        system_prompt,
        user_prompt,
        _validate,
        defaults=extract_llm_defaults(),
        attempts=3,
    )
    plan = validate_plan(parsed, symptom_id, source_ids)
    validate_plan_topology(plan, source_paths)
    write_yaml(plan_path, plan)
    return plan


def compress_consecutive(values: list[str]) -> list[str]:
    output: list[str] = []
    for value in values:
        if not output or output[-1] != value:
            output.append(value)
    return output


def topological_order(nodes: set[str], edges: Counter[tuple[str, str]], entry_atoms: list[str]) -> list[str]:
    outgoing: dict[str, set[str]] = defaultdict(set)
    indegree = {node: 0 for node in nodes}
    for left, right in edges:
        if left == right:
            continue
        if right not in outgoing[left]:
            outgoing[left].add(right)
            indegree[right] += 1
    queue_items = [node for node in entry_atoms if indegree.get(node, 0) == 0]
    queue_items.extend(sorted(node for node, degree in indegree.items() if degree == 0 and node not in queue_items))
    queue = deque(queue_items)
    order: list[str] = []
    while queue:
        node = queue.popleft()
        if node in order:
            continue
        order.append(node)
        for child in sorted(outgoing.get(node, [])):
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if len(order) != len(nodes):
        cyclic = sorted(nodes - set(order))
        raise ValueError(f"Projected symptom DAG contains a cycle or unreachable cycle nodes: {cyclic}")
    return order


def build_projected_dag(
    symptom_id: str,
    symptom_cfg: dict[str, Any],
    plan: dict[str, Any],
    source_atoms: list[dict[str, Any]],
    source_paths: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    source_to_symptom: dict[str, str] = {}
    atom_cards: dict[str, dict[str, Any]] = {}
    provenance: dict[str, dict[str, Any]] = {}
    source_lookup = {item["source_id"]: item for item in source_atoms}

    for atom in plan["merged_atoms"]:
        atom_id = atom["symptom_atom_id"]
        atom_cards[atom_id] = {
            "atom_id": atom_id,
            "name": atom["name"],
            "intent": atom["intent"],
            "core_action": atom["core_action"],
            "optional_actions": atom["optional_actions"],
            "expected_evidence": atom["expected_evidence"],
        }
        source_to_symptom.update({source_id: atom_id for source_id in atom["source_ids"]})
        source_records = []
        raw_source_atom_ids: list[str] = []
        for source_id in atom["source_ids"]:
            item = source_lookup[source_id]
            source_atom_ids = [str(value) for value in item["atom"].get("source_atom_ids") or []]
            raw_source_atom_ids.extend(source_atom_ids)
            source_records.append(
                {
                    "source_id": source_id,
                    "category": item["category"],
                    "root_cause": item["root_cause"],
                    "merged_id": item["merged_id"],
                    "source_atom_ids": source_atom_ids,
                }
            )
        provenance[atom_id] = {
            "source_ids": atom["source_ids"],
            "source_merged_atoms": source_records,
            "source_atom_ids": unique_list(raw_source_atom_ids),
        }

    projected_paths: list[dict[str, Any]] = []
    edge_counts: Counter[tuple[str, str]] = Counter()
    entry_counts: Counter[str] = Counter()
    for path in source_paths:
        projected = compress_consecutive([source_to_symptom[source_id] for source_id in path["source_ids"]])
        if not projected:
            continue
        entry_counts[projected[0]] += 1
        for left, right in zip(projected, projected[1:]):
            if left != right:
                edge_counts[(left, right)] += 1
        projected_paths.append({**path, "projected_atom_ids": projected})

    node_ids = set(atom_cards)
    entry_atoms = [node for node, _ in entry_counts.most_common()]
    if not entry_atoms:
        entry_atoms = sorted(node_ids)
    order = topological_order(node_ids, edge_counts, entry_atoms)
    order_index = {atom_id: index for index, atom_id in enumerate(order)}

    next_by_node: dict[str, list[str]] = {atom_id: [] for atom_id in node_ids}
    for (left, right), _ in sorted(
        edge_counts.items(),
        key=lambda item: (-item[1], order_index.get(item[0][0], 10**9), order_index.get(item[0][1], 10**9), item[0]),
    ):
        next_by_node[left].append(right)

    nodes = {
        atom_id: {
            "atom_file": f"../atoms/{slug(symptom_id)}__{order_index[atom_id] + 1:02d}_{slug(atom_id.split('.')[-1])}.yaml",
            "next": next_by_node[atom_id],
        }
        for atom_id in order
    }
    dag = {
        "system": str(symptom_cfg.get("system") or ""),
        "symptom_id": symptom_id,
        "name": str(symptom_cfg.get("name") or symptom_id.replace("_", " ")),
        "description": str(symptom_cfg.get("description") or ""),
        "surface_signals": [str(item) for item in symptom_cfg.get("surface_signals") or []],
        "entry_atoms": [atom_id for atom_id in entry_atoms if atom_id in node_ids],
        "nodes": nodes,
    }
    report = {
        "symptom_id": symptom_id,
        "source_atom_count": len(source_atoms),
        "symptom_atom_count": len(atom_cards),
        "source_path_count": len(source_paths),
        "edge_count": len(edge_counts),
        "entry_atoms": dag["entry_atoms"],
        "projected_paths": projected_paths,
        "edges": [
            {"from": left, "to": right, "frequency": count}
            for (left, right), count in sorted(edge_counts.items(), key=lambda item: (-item[1], item[0]))
        ],
    }
    return dag, atom_cards, {"atoms": provenance, "report": report}


def write_symptom_outputs(
    system: str,
    symptom_id: str,
    dag: dict[str, Any],
    atom_cards: dict[str, dict[str, Any]],
    provenance: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    dag_dir = output_dir / "atom_cards" / system / "symptom_dags"
    atom_dir = output_dir / "atom_cards" / system / "atoms"
    symptom_prov_dir = output_dir / "provenance" / symptom_id

    atom_paths: dict[str, str] = {}
    for atom_id, node in dag["nodes"].items():
        card = atom_cards[atom_id]
        rel = Path(node["atom_file"])
        path = (dag_dir / rel).resolve()
        write_yaml(path, card)
        atom_paths[atom_id] = str(path)

    dag_path = dag_dir / f"{symptom_id}.yaml"
    write_yaml(dag_path, dag)
    write_yaml(symptom_prov_dir / "provenance.yaml", provenance["atoms"])
    write_yaml(symptom_prov_dir / "report.yaml", provenance["report"])

    return {
        "symptom_id": symptom_id,
        "dag_path": str(dag_path),
        "atom_count": len(atom_cards),
        "edge_count": provenance["report"]["edge_count"],
        "source_atom_count": provenance["report"]["source_atom_count"],
        "atom_paths": atom_paths,
    }


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    cfg = load_yaml(config_path)
    if not isinstance(cfg, dict) or not isinstance(cfg.get("symptoms"), dict):
        print(f"error: config must contain symptoms object: {config_path}", file=sys.stderr)
        return 1
    prompt_path = Path(args.prompt) if args.prompt else DEFAULT_PROMPT
    if not prompt_path.exists():
        print(f"error: prompt file does not exist: {prompt_path}", file=sys.stderr)
        return 1
    system_prompt = prompt_path.read_text(encoding="utf-8")
    system = str(cfg.get("system") or args.system or "boutique")
    selected = set(args.symptom or [])
    output_dir = Path(args.output_dir) if args.output_dir else OUTPUT_ROOT / system / DEFAULT_OUTPUT_NAME
    backbone_root = Path(args.backbone_root) if args.backbone_root else None
    merged_root = Path(args.merged_root) if args.merged_root else None
    reuse_plan_dir = Path(args.reuse_plan_dir) if args.reuse_plan_dir else None
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_dir = output_dir / "llm_merge_plans"
    plan_dir.mkdir(parents=True, exist_ok=True)

    build_report = {
        "system": system,
        "config": str(config_path),
        "prompt": str(prompt_path),
        "output_dir": str(output_dir),
        "backbone_root": str(backbone_root) if backbone_root else "",
        "merged_root": str(merged_root) if merged_root else "",
        "reuse_plan_dir": str(reuse_plan_dir) if reuse_plan_dir else "",
        "no_llm": bool(args.no_llm),
        "singleton_plan": bool(args.singleton_plan),
        "symptoms": [],
    }

    for symptom_id, symptom_cfg_raw in cfg["symptoms"].items():
        if selected and symptom_id not in selected:
            continue
        symptom_cfg = dict(symptom_cfg_raw or {})
        symptom_cfg["system"] = system
        print(f"\n=== {symptom_id} ===")
        source_atoms, source_paths, missing = load_symptom_sources(
            system,
            symptom_id,
            symptom_cfg,
            args.allow_missing,
            backbone_root,
            merged_root,
        )
        if not source_atoms:
            print("  skip: no source atoms")
            build_report["symptoms"].append({"symptom_id": symptom_id, "skipped": True, "missing": missing})
            continue
        print(f"  source paths: {len(source_paths)} | source atoms: {len(source_atoms)}")
        if missing:
            print(f"  missing skipped: {len(missing)}")
        plan_path = plan_dir / f"{symptom_id}.yaml"
        reuse_plan_path = (reuse_plan_dir / f"{symptom_id}.yaml") if reuse_plan_dir else None
        plan = get_or_build_plan(
            symptom_id,
            symptom_cfg,
            source_atoms,
            source_paths,
            plan_path,
            system_prompt,
            args.force_llm,
            args.singleton_plan,
            reuse_plan_path,
            args.no_llm,
        )
        dag, atom_cards, provenance = build_projected_dag(symptom_id, symptom_cfg, plan, source_atoms, source_paths)
        result = write_symptom_outputs(system, symptom_id, dag, atom_cards, provenance, output_dir)
        result["missing"] = missing
        build_report["symptoms"].append(result)
        print(
            f"  wrote: {result['atom_count']} symptom atoms, "
            f"{result['edge_count']} edges -> {result['dag_path']}"
        )

    write_yaml(output_dir / "symptom_dag_build_report.yaml", build_report)
    print(f"\nreport: {output_dir / 'symptom_dag_build_report.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
