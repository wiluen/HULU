#!/usr/bin/env python3
"""I/O helpers for HULU pipeline."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import yaml


ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ARTIFACT_ROOT
TRACE_ROOT = Path(os.environ.get("HULU_TRACE_ROOT", ARTIFACT_ROOT / "data" / "traces"))
SPLIT_PATH = Path(os.environ.get("HULU_SPLIT_FILE", ARTIFACT_ROOT / "data" / "symptom_train_test_split.json"))

DEFAULT_MODEL_NAMES = ["qwen3.5-plus_base", "gpt-5-ca_base", "deepseek-v3.2_base", "gemini-2.5-pro_base"]
FAULT_TYPE_ALIASES = {
    "code defect": "codedefect",
    "code_defect": "codedefect",
    "code-defect": "codedefect",
}
SYSTEM_ALIASES = {
    "trainticket": ["trainticket", "train-ticket"],
    "train-ticket": ["train-ticket", "trainticket"],
}


def normalize_fault_type(fault_type: str) -> str:
    normalized = fault_type.strip().lower()
    return FAULT_TYPE_ALIASES.get(normalized, normalized)


def system_aliases(system: str) -> list[str]:
    normalized = system.strip()
    return SYSTEM_ALIASES.get(normalized, [normalized])


def trace_system_dir(system: str) -> str:
    normalized = system.strip()
    if normalized == "train-ticket":
        return "trainticket"
    return normalized


def normalize_model_name(model_name: str) -> str:
    normalized = model_name.strip()
    if normalized in DEFAULT_MODEL_NAMES:
        return normalized
    candidate = f"{normalized}_base"
    if candidate in DEFAULT_MODEL_NAMES:
        return candidate
    return normalized


def default_model_dirs(
    system: str = "boutique",
    fault_type: str = "service",
    model_names: list[str] | None = None,
) -> list[Path]:
    fault_type = normalize_fault_type(fault_type)
    resolved_model_names = [normalize_model_name(name) for name in (model_names or DEFAULT_MODEL_NAMES)]
    system_dir = trace_system_dir(system)
    return [TRACE_ROOT / system_dir / model_name / fault_type for model_name in resolved_model_names]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_yaml(path: Path) -> Any:
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.SafeLoader)


def write_yaml(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.dump(payload, Dumper=yaml.SafeDumper, allow_unicode=True, sort_keys=False, width=120),
        encoding="utf-8",
    )


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_train_case_ids(system: str = "boutique", fault_type: str = "service") -> list[int]:
    fault_type = normalize_fault_type(fault_type)
    data = load_json(SPLIT_PATH)
    split_systems = set(system_aliases(system))
    prefixes = [f"{alias}/{fault_type}/" for alias in system_aliases(system)]
    case_ids: set[int] = set()
    for split in data.get("splits", []):
        if split.get("system") not in split_systems:
            continue
        for case_ref in split.get("train", []):
            for prefix in prefixes:
                if case_ref.startswith(prefix):
                    case_ids.add(int(case_ref.removeprefix(prefix)))
                    break
    return sorted(case_ids)


def load_train_root_cause_map(system: str = "boutique", fault_type: str = "service") -> dict[int, str]:
    fault_type = normalize_fault_type(fault_type)
    data = load_json(SPLIT_PATH)
    split_systems = set(system_aliases(system))
    prefixes = [f"{alias}/{fault_type}/" for alias in system_aliases(system)]
    mapping: dict[int, str] = {}
    for split in data.get("splits", []):
        if split.get("system") not in split_systems:
            continue
        for root_split in split.get("root_cause_splits", []):
            root_cause = root_split.get("root_cause")
            if not isinstance(root_cause, str):
                continue
            for case_ref in root_split.get("train", []):
                for prefix in prefixes:
                    if case_ref.startswith(prefix):
                        mapping[int(case_ref.removeprefix(prefix))] = root_cause
                        break
    return dict(sorted(mapping.items()))


def infer_model_name(trace_dir: Path) -> str:
    model_dir = trace_dir.name
    if trace_dir.parent.name.endswith("_base"):
        model_dir = trace_dir.parent.name
    return re.sub(r"_base$", "", model_dir)


def process_path_for_case(model_dir: Path, case_id: int) -> Path:
    return model_dir / str(case_id) / f"{case_id}_process.json"


def candidate_path_for_case(model_dir: Path, case_id: int, filename: str = "candidate_atoms_v3.yaml") -> Path:
    return model_dir / str(case_id) / filename


def diagnosis_status(data: dict[str, Any]) -> str:
    metadata = data.get("metadata") or {}
    return str(metadata.get("diagnosis_status", data.get("diagnosis_status")) or "")


def source_case_for(model_dir: Path, case_id: int, fault_type: str = "service") -> str:
    return f"{infer_model_name(model_dir)}-{fault_type}-case{case_id}"


def parse_source_case(source_case: str) -> tuple[str, str, int]:
    """Parse '<model>-<fault_type>-case<id>' source ids used in atom extraction."""
    match = re.fullmatch(r"(?P<model>.+)-(?P<fault_type>[A-Za-z0-9_]+)-case(?P<case_id>\d+)", source_case)
    if not match:
        raise ValueError(f"Invalid source_case: {source_case}")
    return match.group("model"), normalize_fault_type(match.group("fault_type")), int(match.group("case_id"))


def model_dir_for_source_case(system: str, source_case: str) -> tuple[Path, int, str]:
    model_name, fault_type, case_id = parse_source_case(source_case)
    return REPO_ROOT / "whyfail" / trace_system_dir(system) / normalize_model_name(model_name) / fault_type, case_id, fault_type


def atom_global_id(atom: dict[str, Any]) -> str:
    atom_id = atom.get("atom_id")
    if isinstance(atom_id, str) and atom_id.strip():
        return atom_id.strip()
    source_case = atom.get("source_case")
    anchor_id = atom.get("anchor_id")
    if not isinstance(source_case, str) or not isinstance(anchor_id, str):
        raise ValueError(f"Atom missing source_case/anchor_id: {atom!r}")
    return f"{source_case}_{anchor_id}"


def anchor_sort_key(atom: dict[str, Any]) -> tuple[int, str]:
    anchor_id = atom.get("anchor_id", "")
    if not isinstance(anchor_id, str):
        return (10**9, str(anchor_id))
    match = re.fullmatch(r"a(\d+)", anchor_id.strip())
    if match:
        return (int(match.group(1)), anchor_id)
    return (10**9, anchor_id)


def executable_action(step: dict[str, Any]) -> bool:
    return step.get("action_type") == "tool" and bool(step.get("action_name"))


def format_tool_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return str(value)
    return str(value)


def format_tool_call(action: dict[str, Any]) -> str:
    name = action.get("action_name")
    action_input = action.get("action_input") or {}
    if not isinstance(action_input, dict) or not action_input:
        return f"{name}()"
    params = ", ".join(f"{key}={format_tool_value(value)}" for key, value in action_input.items())
    return f"{name}({params})"


def format_tool_path(source_actions: list[dict[str, Any]]) -> str:
    return " -> ".join(format_tool_call(action) for action in source_actions)
