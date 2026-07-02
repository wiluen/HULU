#!/usr/bin/env python3
"""Validation helpers for HULU pipeline outputs."""

from __future__ import annotations

from collections import Counter
from typing import Any

from .io_utils import atom_global_id, executable_action


REQUIRED_ATOM_FIELDS = [
    "anchor_id",
    "anchor_name",
    "diagnostic_intent",
    "precondition_summary",
    "precondition_evidence",
    "action_summary",
    "decision_made",
    "decision_evidence",
    "load_condition_seed",
    "expected_evidence_output",
    "quality",
    "quality_reason",
    "source_action",
]
FINAL_ATOM_FIELDS = REQUIRED_ATOM_FIELDS + ["source_case", "ground_truth"]
REQUIRED_MERGED_FIELDS = [
    "merged_id",
    "action_verb",
    "atom_type",
    "diagnostic_intent",
    "merged_description",
    "when_to_load",
    "precondition",
    "primary_path",
    "alternative_paths",
    "expected_evidence_output",
    "candidate_decision_made",
    "quality",
    "quality_note",
    "source_atom_ids",
]
LEGACY_MERGED_FIELDS = [
    "merged_id",
    "action_verb",
    "diagnostic_intent",
    "merged_description",
    "precondition",
    "primary_path",
    "alternative_paths",
    "decision",
    "quality",
    "quality_note",
    "source_atom_ids",
]
VALID_QUALITIES = {"clean", "noisy", "invalid"}
STRING_ATOM_FIELDS = {
    "anchor_id",
    "anchor_name",
    "diagnostic_intent",
    "precondition_summary",
    "action_summary",
    "decision_made",
    "load_condition_seed",
    "quality",
    "quality_reason",
}
SERVICE_NAMES = [
    "frontend",
    "checkoutservice",
    "cartservice",
    "currencyservice",
    "paymentservice",
    "shippingservice",
    "emailservice",
    "productcatalogservice",
    "recommendationservice",
    "adservice",
    "redis-cart",
    "redis",
    "loadgenerator",
]
SEMANTIC_FIELDS = [
    "diagnostic_intent",
    "merged_description",
    "when_to_load",
    "precondition",
    "primary_path",
    "alternative_paths",
    "expected_evidence_output",
    "candidate_decision_made",
    "quality_note",
]


def _normalize_evidence_list(
    value: Any,
    atom_index: int,
    field: str,
    *,
    allowed_step_ids: set[int] | None = None,
    max_step_id: int | None = None,
    allow_question: bool = False,
) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"Atom {atom_index} field {field} must be a non-empty list.")
    normalized = []
    for item_index, item in enumerate(value, start=1):
        if not isinstance(item, dict) or set(item.keys()) != {"step_id", "evidence"}:
            raise ValueError(f"Atom {atom_index} {field} item {item_index} must contain step_id and evidence.")
        step_id = item.get("step_id")
        if isinstance(step_id, str) and step_id == "question":
            if not allow_question:
                raise ValueError(f"Atom {atom_index} {field} item {item_index} cannot cite question.")
            normalized_step_id: int | str = "question"
        else:
            try:
                normalized_step_id = int(step_id)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Atom {atom_index} {field} item {item_index} has invalid step_id.") from exc
            if allowed_step_ids is not None and normalized_step_id not in allowed_step_ids:
                raise ValueError(
                    f"Atom {atom_index} {field} item {item_index} must cite one of this atom's source_action steps."
                )
            if max_step_id is not None and normalized_step_id >= max_step_id:
                raise ValueError(
                    f"Atom {atom_index} {field} item {item_index} cites evidence not available before the atom."
                )
        evidence = item.get("evidence")
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError(f"Atom {atom_index} {field} item {item_index} evidence must be a non-empty string.")
        normalized.append({"step_id": normalized_step_id, "evidence": evidence})
    return normalized


def _normalize_string_list(value: Any, atom_index: int, field: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"Atom {atom_index} field {field} must be a non-empty string list.")
    normalized = []
    for item_index, item in enumerate(value, start=1):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Atom {atom_index} {field} item {item_index} must be a non-empty string.")
        normalized.append(item)
    return normalized


def validate_candidate_atoms(parsed: dict[str, Any], process_data: dict[str, Any], source_case: str) -> dict[str, Any]:
    if set(parsed.keys()) != {"candidate_atoms"}:
        raise ValueError("Candidate atom YAML must contain only candidate_atoms.")
    atoms = parsed.get("candidate_atoms")
    if atoms is None:
        atoms = []
    if not isinstance(atoms, list):
        raise ValueError("candidate_atoms must be a list.")

    allowed_actions = {
        int(step["step_id"]): {
            "step_id": int(step["step_id"]),
            "action_name": step.get("action_name"),
            "action_input": step.get("action_input") or {},
        }
        for step in process_data.get("steps", [])
        if executable_action(step) and step.get("step_id") is not None
    }
    executable_order = {step_id: order for order, step_id in enumerate(sorted(allowed_actions))}

    normalized: list[dict[str, Any]] = []
    ground_truth = process_data.get("ground_truth") or {}
    compact_ground_truth = {
        "fault_object": ground_truth.get("fault_object"),
        "root_cause": ground_truth.get("root_cause"),
    }
    for index, atom in enumerate(atoms, start=1):
        if not isinstance(atom, dict):
            raise ValueError(f"Atom {index} must be a mapping.")
        if set(atom.keys()) == set(FINAL_ATOM_FIELDS):
            atom = {field: atom[field] for field in REQUIRED_ATOM_FIELDS}
        if set(atom.keys()) != set(REQUIRED_ATOM_FIELDS):
            raise ValueError(f"Atom {index} fields mismatch: {sorted(atom.keys())}")
        if atom["anchor_id"] != f"a{index}":
            raise ValueError(f"Atom {index} anchor_id must be a{index}.")
        if atom["quality"] not in VALID_QUALITIES:
            raise ValueError(f"Atom {index} has invalid quality {atom['quality']!r}.")
        actions = atom["source_action"]
        if not isinstance(actions, list):
            raise ValueError(f"Atom {index} source_action must be a list.")
        if not actions:
            raise ValueError(f"Atom {index} source_action must be non-empty.")
        normalized_actions = []
        prev_step = -1
        prev_order = -1
        for action in actions:
            if not isinstance(action, dict) or set(action.keys()) != {"step_id", "action_name", "action_input"}:
                raise ValueError(f"Atom {index} source_action has invalid fields.")
            step_id = int(action["step_id"])
            if step_id <= prev_step:
                raise ValueError(f"Atom {index} source_action is not ordered.")
            prev_step = step_id
            expected = allowed_actions.get(step_id)
            if expected is None:
                raise ValueError(f"Atom {index} source_action step {step_id} is not an executable tool step.")
            order = executable_order[step_id]
            if prev_order >= 0 and order != prev_order + 1:
                raise ValueError(f"Atom {index} source_action is not contiguous in executable trace order.")
            prev_order = order
            normalized_action = {
                "step_id": step_id,
                "action_name": action.get("action_name"),
                "action_input": action.get("action_input") or {},
            }
            if expected != normalized_action:
                raise ValueError(f"Atom {index} source_action step {step_id} does not match trace.")
            normalized_actions.append(normalized_action)

        if normalized:
            previous_last_order = max(executable_order[action["step_id"]] for action in normalized[-1]["source_action"])
            current_first_order = executable_order[normalized_actions[0]["step_id"]]
            if current_first_order <= previous_last_order:
                raise ValueError(f"Atom {index} is interleaved with or ordered before a previous atom.")

        normalized_values: dict[str, Any] = {}
        for field in REQUIRED_ATOM_FIELDS:
            if field in {"source_action", "precondition_evidence", "decision_evidence", "expected_evidence_output"}:
                continue
            if field in STRING_ATOM_FIELDS:
                if not isinstance(atom.get(field), str):
                    raise ValueError(f"Atom {index} field {field} must be a string.")
                normalized_values[field] = atom[field]
        first_step_id = normalized_actions[0]["step_id"]
        source_step_ids = {action["step_id"] for action in normalized_actions}
        normalized_values["precondition_evidence"] = _normalize_evidence_list(
            atom["precondition_evidence"],
            index,
            "precondition_evidence",
            max_step_id=first_step_id,
            allow_question=True,
        )
        normalized_values["decision_evidence"] = _normalize_evidence_list(
            atom["decision_evidence"],
            index,
            "decision_evidence",
            allowed_step_ids=source_step_ids,
        )
        normalized_values["expected_evidence_output"] = _normalize_string_list(
            atom["expected_evidence_output"],
            index,
            "expected_evidence_output",
        )
        normalized_values["source_action"] = normalized_actions
        for field in STRING_ATOM_FIELDS:
            if field not in normalized_values:
                raise ValueError(f"Atom {index} field {field} must be a string.")
        output = {field: normalized_values[field] for field in REQUIRED_ATOM_FIELDS}
        output["source_case"] = source_case
        output["ground_truth"] = dict(compact_ground_truth)
        normalized.append(output)
    return {"candidate_atoms": normalized}


def validate_merged_atoms(
    merged_atoms: list[dict[str, Any]],
    input_atom_ids: set[str],
    start_index: int = 1,
    renumber: bool = True,
) -> list[dict[str, Any]]:
    if not isinstance(merged_atoms, list):
        raise ValueError("Merged atoms must be a list.")

    def _string_list(value: Any, field: str, atom_number: int, *, allow_empty: bool = True) -> list[str]:
        if not isinstance(value, list):
            raise ValueError(f"Merged atom {atom_number} field {field} must be a string list.")
        if not allow_empty and not value:
            raise ValueError(f"Merged atom {atom_number} field {field} must not be empty.")
        normalized_items = []
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"Merged atom {atom_number} field {field} contains a non-string item.")
            normalized_items.append(item)
        return normalized_items

    def _normalize_when_to_load(value: Any, atom_number: int) -> dict[str, list[str]]:
        if not isinstance(value, dict) or set(value.keys()) != {"hard", "soft", "negative"}:
            raise ValueError(f"Merged atom {atom_number} when_to_load must contain hard, soft, and negative.")
        return {
            "hard": _string_list(value.get("hard"), "when_to_load.hard", atom_number, allow_empty=False),
            "soft": _string_list(value.get("soft"), "when_to_load.soft", atom_number),
            "negative": _string_list(value.get("negative"), "when_to_load.negative", atom_number),
        }

    def _normalize_candidate_decisions(
        value: Any,
        atom_number: int,
        atom_source_ids: set[str],
    ) -> list[dict[str, Any]]:
        if not isinstance(value, list) or not value:
            raise ValueError(f"Merged atom {atom_number} candidate_decision_made must be a non-empty list.")
        normalized_decisions = []
        required_keys = {"condition", "decision", "evidence_output", "source_atom_ids"}
        for item_index, item in enumerate(value, start=1):
            if not isinstance(item, dict) or set(item.keys()) != required_keys:
                raise ValueError(
                    f"Merged atom {atom_number} candidate_decision_made item {item_index} "
                    f"must contain condition, decision, evidence_output, and source_atom_ids."
                )
            condition = item.get("condition")
            decision = item.get("decision")
            if not isinstance(condition, str) or not condition.strip():
                raise ValueError(f"Merged atom {atom_number} candidate decision {item_index} condition must be a string.")
            if not isinstance(decision, str) or not decision.strip():
                raise ValueError(f"Merged atom {atom_number} candidate decision {item_index} decision must be a string.")
            evidence_output = _string_list(
                item.get("evidence_output"),
                f"candidate_decision_made[{item_index}].evidence_output",
                atom_number,
                allow_empty=False,
            )
            decision_source_ids = _string_list(
                item.get("source_atom_ids"),
                f"candidate_decision_made[{item_index}].source_atom_ids",
                atom_number,
                allow_empty=False,
            )
            extra_source_ids = sorted(set(decision_source_ids) - atom_source_ids)
            if extra_source_ids:
                raise ValueError(
                    f"Merged atom {atom_number} candidate decision {item_index} references source ids outside "
                    f"source_atom_ids: {extra_source_ids[:5]}"
                )
            normalized_decisions.append(
                {
                    "condition": condition,
                    "decision": decision,
                    "evidence_output": evidence_output,
                    "source_atom_ids": decision_source_ids,
                }
            )
        return normalized_decisions

    def _migrate_legacy_atom(atom: dict[str, Any], atom_number: int) -> dict[str, Any]:
        if list(atom.keys()) != LEGACY_MERGED_FIELDS:
            return atom
        source_ids = atom.get("source_atom_ids")
        if not isinstance(source_ids, list) or not all(isinstance(item, str) for item in source_ids):
            raise ValueError(f"Merged atom {atom_number} legacy source_atom_ids must be a string list.")
        precondition = atom.get("precondition") if isinstance(atom.get("precondition"), str) else ""
        decision = atom.get("decision") if isinstance(atom.get("decision"), str) else ""
        return {
            "merged_id": atom.get("merged_id"),
            "action_verb": atom.get("action_verb"),
            "atom_type": "diagnostic_step",
            "diagnostic_intent": atom.get("diagnostic_intent"),
            "merged_description": atom.get("merged_description"),
            "when_to_load": {
                "hard": [precondition or "See precondition."],
                "soft": [],
                "negative": [],
            },
            "precondition": precondition,
            "primary_path": atom.get("primary_path"),
            "alternative_paths": atom.get("alternative_paths"),
            "expected_evidence_output": ["diagnostic_decision"],
            "candidate_decision_made": [
                {
                    "condition": "Observed evidence matches this merged atom's diagnostic result.",
                    "decision": decision or "Diagnostic decision recorded in legacy merged atom.",
                    "evidence_output": ["diagnostic_decision"],
                    "source_atom_ids": list(source_ids),
                }
            ],
            "quality": atom.get("quality"),
            "quality_note": atom.get("quality_note"),
            "source_atom_ids": list(source_ids),
        }

    used_ids: list[str] = []
    normalized = []
    for offset, atom in enumerate(merged_atoms):
        atom_number = offset + 1
        if not isinstance(atom, dict):
            raise ValueError(f"Merged atom {atom_number} must be a mapping.")
        atom = _migrate_legacy_atom(atom, atom_number)
        if list(atom.keys()) != REQUIRED_MERGED_FIELDS:
            raise ValueError(f"Merged atom {atom_number} field order/content mismatch: {list(atom.keys())}")
        for field in [
            "merged_id",
            "action_verb",
            "atom_type",
            "diagnostic_intent",
            "merged_description",
            "precondition",
            "primary_path",
            "quality",
            "quality_note",
        ]:
            if not isinstance(atom.get(field), str):
                raise ValueError(f"Merged atom {atom_number} field {field} must be a string.")
        if atom["quality"] not in VALID_QUALITIES:
            raise ValueError(f"Merged atom {atom_number} has invalid quality.")
        if not isinstance(atom["alternative_paths"], list):
            raise ValueError(f"Merged atom {atom_number} alternative_paths must be a list.")
        if not all(isinstance(item, str) for item in atom["alternative_paths"]):
            raise ValueError(f"Merged atom {atom_number} alternative_paths must contain only strings.")
        source_ids = atom["source_atom_ids"]
        if not isinstance(source_ids, list) or not all(isinstance(item, str) for item in source_ids):
            raise ValueError(f"Merged atom {atom_number} source_atom_ids must be a string list.")
        atom_source_ids = set(source_ids)
        when_to_load = _normalize_when_to_load(atom["when_to_load"], atom_number)
        expected_evidence_output = _string_list(
            atom["expected_evidence_output"],
            "expected_evidence_output",
            atom_number,
            allow_empty=False,
        )
        candidate_decision_made = _normalize_candidate_decisions(
            atom["candidate_decision_made"],
            atom_number,
            atom_source_ids,
        )
        decision_source_union = {
            source_id
            for decision_item in candidate_decision_made
            for source_id in decision_item["source_atom_ids"]
        }
        missing_decision_sources = sorted(atom_source_ids - decision_source_union)
        if missing_decision_sources:
            raise ValueError(
                f"Merged atom {atom_number} candidate_decision_made does not cover all source_atom_ids: "
                f"{missing_decision_sources[:5]}"
            )
        used_ids.extend(source_ids)
        output = {field: atom[field] for field in REQUIRED_MERGED_FIELDS}
        output["when_to_load"] = when_to_load
        output["expected_evidence_output"] = expected_evidence_output
        output["candidate_decision_made"] = candidate_decision_made
        if renumber:
            output["merged_id"] = f"m{start_index + offset}"
        normalized.append(output)

    used = Counter(used_ids)
    duplicates = sorted(atom_id for atom_id, count in used.items() if count > 1)
    missing = sorted(input_atom_ids - set(used_ids))
    extra = sorted(set(used_ids) - input_atom_ids)
    if duplicates or missing or extra:
        raise ValueError(f"Merged atom coverage failed: duplicates={duplicates}, missing={missing}, extra={extra}")
    return normalized


def validate_candidate_pool(atoms: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for atom in atoms:
        atom_id = atom_global_id(atom)
        if atom_id in index:
            raise ValueError(f"Duplicate atom id: {atom_id}")
        index[atom_id] = atom
    return index


def validate_edges(edges: list[dict[str, Any]], merged_ids: set[str]) -> None:
    for edge in edges:
        if edge.get("from") not in merged_ids or edge.get("to") not in merged_ids:
            raise ValueError(f"Edge references unknown merged atom: {edge}")
        if not isinstance(edge.get("frequency"), int) or edge["frequency"] <= 0:
            raise ValueError(f"Edge frequency must be a positive integer: {edge}")


def find_concrete_service_names(merged_atoms: list[dict[str, Any]]) -> list[str]:
    def _iter_strings(value: Any) -> list[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            strings: list[str] = []
            for item in value:
                strings.extend(_iter_strings(item))
            return strings
        if isinstance(value, dict):
            strings = []
            for key, item in value.items():
                if key == "source_atom_ids":
                    continue
                strings.extend(_iter_strings(item))
            return strings
        return []

    hits: list[str] = []
    for atom in merged_atoms:
        merged_id = atom.get("merged_id", "unknown")
        for field in SEMANTIC_FIELDS:
            value = atom.get(field)
            for item in _iter_strings(value):
                lowered = item.lower()
                for service_name in SERVICE_NAMES:
                    if service_name in lowered:
                        hits.append(f"{merged_id}.{field}:{service_name}")
    return hits
