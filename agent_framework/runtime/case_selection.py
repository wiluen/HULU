from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def normalize_system_name(system: str) -> str:
    system_key = str(system or "").strip().lower()
    if system_key in {"trainticket", "train-ticket"}:
        return "trainticket"
    if system_key == "boutique":
        return "boutique"
    raise ValueError(f"Unsupported system: {system}")


def resolve_case_names_from_split(
    diag_conf: Dict[str, Any],
    normalized_system: str,
    fault_category: str,
) -> Optional[List[str]]:
    split_name = str(diag_conf.get("case_split", "") or "").strip().lower()
    split_file = str(diag_conf.get("case_split_file", "") or "").strip()

    if not split_name:
        return None
    if split_name not in {"train", "test"}:
        raise ValueError("`diagnosis.case_split` must be either `train` or `test`")
    if not split_file:
        raise ValueError(
            "`diagnosis.case_split_file` is required when "
            "`diagnosis.case_split` is set"
        )

    split_path = Path(split_file).expanduser()
    if not split_path.exists():
        raise FileNotFoundError(f"Case split file not found: {split_path}")

    try:
        with split_path.open("r", encoding="utf-8") as f:
            split_data = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid case split JSON at {split_path}: {exc}") from exc

    if not isinstance(split_data, dict) or not isinstance(
        split_data.get("splits"), list
    ):
        raise ValueError("Case split file must contain a top-level `splits` list")

    case_names: List[str] = []
    for split_entry in split_data["splits"]:
        if not isinstance(split_entry, dict):
            continue
        try:
            entry_system = normalize_system_name(split_entry.get("system", ""))
        except ValueError:
            continue
        if entry_system != normalized_system:
            continue

        identifiers = split_entry.get(split_name, [])
        if not isinstance(identifiers, list):
            continue
        for case_identifier in identifiers:
            parts = str(case_identifier).strip().split("/")
            if len(parts) != 3:
                continue
            raw_system, raw_fault_category, case_name = parts
            try:
                case_system = normalize_system_name(raw_system)
            except ValueError:
                continue
            if case_system != normalized_system:
                continue
            if raw_fault_category != fault_category or not case_name:
                continue
            case_names.append(case_name)

    case_names = sorted(set(case_names))
    if not case_names:
        raise ValueError(
            f"No `{split_name}` cases found for system={normalized_system}, "
            f"fault_category={fault_category}"
        )
    return case_names

