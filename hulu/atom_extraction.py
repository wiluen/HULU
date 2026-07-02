#!/usr/bin/env python3
"""Stage 1-2: filter successful traces and extract candidate diagnostic atoms."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from .config import ATOM_PROMPT_PATH, DEFAULT_CANDIDATE_FILE
from .io_utils import (
    diagnosis_status,
    executable_action,
    infer_model_name,
    load_json,
    load_yaml,
    process_path_for_case,
    source_case_for,
    write_yaml,
)
from .llm_client import call_yaml_with_retry, extract_llm_defaults
from .validators import REQUIRED_ATOM_FIELDS, validate_candidate_atoms, validate_candidate_pool


def clip_text(value: Any, limit: int = 12000) -> str:
    text = "" if value is None else str(value)
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"\n... [truncated {len(text) - limit} characters]"


def build_case_payload(case_path: Path, data: dict[str, Any]) -> dict[str, Any]:
    executable_actions = []
    trajectory_steps = []
    for step in data.get("steps", []):
        action_record = {
            "step_id": step.get("step_id"),
            "action_name": step.get("action_name"),
            "action_input": step.get("action_input") or {},
        }
        if executable_action(step):
            executable_actions.append(action_record)
        trajectory_steps.append(
            {
                "step_id": step.get("step_id"),
                "action_type": step.get("action_type"),
                "is_allowed_in_source_action": executable_action(step),
                "thought": clip_text(step.get("thought"), 2500),
                "action_name": step.get("action_name"),
                "action_input": step.get("action_input") or {},
                "observation": clip_text(step.get("observation"), 12000),
                "final_answer": clip_text(step.get("final_answer"), 5000),
            }
        )

    metadata = data.get("metadata") or {}
    return {
        "case_file": str(case_path),
        "case_id": str(data.get("case_id") or case_path.parent.name),
        "system_name": data.get("system_name"),
        "question": data.get("question"),
        "diagnosis_status": metadata.get("diagnosis_status", data.get("diagnosis_status")),
        "ground_truth": data.get("ground_truth") or {},
        "metadata": metadata,
        "final_answer": clip_text(data.get("final_answer"), 6000),
        "allowed_source_actions": executable_actions,
        "annotation_contract": {
            "schema_version": "candidate_atoms_v3",
            "return_only_yaml": True,
            "top_level_key": "candidate_atoms",
            "do_not_include_source_case": True,
            "source_action_must_use_only_allowed_source_actions": True,
            "finish_or_final_steps_must_not_appear_in_source_action": True,
            "atoms_must_be_chronological_non_overlapping_and_contiguous": True,
            "evidence_fields_are_required": True,
        },
        "steps": trajectory_steps,
    }


def build_atom_prompt(base_prompt: str, model_name: str, fault_type: str) -> str:
    return (
        base_prompt.rstrip()
        + f"""

Additional task-specific constraints:
- You are annotating exactly one successful trace from the {model_name}/{fault_type} dataset.
- Return pure YAML only. Do not add Markdown fences or explanations.
- The top-level YAML key must be candidate_atoms.
- Each atom must contain exactly these fields and no others: {", ".join(REQUIRED_ATOM_FIELDS)}.
- Do not include source_case or ground_truth. The pipeline will add them after validation.
- Extract all qualifying diagnostic atoms from the successful trace. Do not keep only the final root-cause confirmation atom.
- This is descriptive extraction: do not reorder, repair, complete, or idealize the trace.
- Split atoms only when the diagnostic intent changes.
- Atom count is a soft prior. Never split or merge solely to reach a target count.
- Atoms must be chronological, non-overlapping, and contiguous in executable tool-step order.
- Mandatory split: when investigation shifts from "which object is failing" to "why it is failing", start a new atom.
- Mandatory split: the final root-cause confirmation must be its own atom, separate from the inspection that discovered the cause.
- source_action must list only executable tool steps from allowed_source_actions, preserving step_id, action_name, and action_input exactly.
- Do not include finish, final, invalid, or non-tool steps in source_action.
- precondition_evidence may cite "question" or earlier steps only; decision_evidence must cite this atom's own source_action steps.
- Keep every natural-language field in English and concise.
"""
    )


def annotate_case(
    case_path: Path,
    data: dict[str, Any],
    source_case: str,
    model_name: str,
    fault_type: str,
    defaults: dict[str, Any],
    force_llm: bool,
) -> dict[str, Any]:
    output_path = case_path.parent / DEFAULT_CANDIDATE_FILE
    if output_path.exists() and not force_llm:
        parsed = load_yaml(output_path)
        return validate_candidate_atoms(parsed, data, source_case)

    system_prompt = build_atom_prompt(ATOM_PROMPT_PATH.read_text(encoding="utf-8"), model_name, fault_type)
    user_content = json.dumps(build_case_payload(case_path, data), ensure_ascii=False, indent=2)

    def _validate(parsed: Any) -> None:
        if not isinstance(parsed, dict):
            raise ValueError("LLM output must be a YAML mapping.")
        if "candidate_atoms" not in parsed:
            raise ValueError("LLM output missing candidate_atoms key.")
        if not isinstance(parsed["candidate_atoms"], list):
            raise ValueError("candidate_atoms must be a list.")

    parsed = call_yaml_with_retry(system_prompt, user_content, _validate, defaults)
    validated = validate_candidate_atoms(parsed, data, source_case)
    write_yaml(output_path, validated)
    return validated


def collect_candidate_atoms(
    model_dirs: list[Path],
    train_case_ids: list[int],
    output_dir: Path,
    force_llm: bool,
    fault_type: str = "service",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    defaults = extract_llm_defaults()
    all_atoms: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "train_case_count": len(train_case_ids),
        "models": {},
        "skipped_cases": [],
    }

    total_pairs = len(model_dirs) * len(train_case_ids)
    pair_index = 0

    for model_dir in model_dirs:
        model_name = infer_model_name(model_dir)
        model_report = Counter()
        print(f"\n{'='*50}")
        print(f"model: {model_name}  |  fault_type: {fault_type}  |  cases: {len(train_case_ids)}")
        print(f"{'='*50}")
        for case_id in train_case_ids:
            pair_index += 1
            process_path = process_path_for_case(model_dir, case_id)
            if not process_path.exists():
                print(f"  [{pair_index}/{total_pairs}] case {case_id}: skip (missing process.json)")
                report["skipped_cases"].append({"model": model_name, "case_id": case_id, "reason": "missing_process_json"})
                model_report["missing_process_json"] += 1
                continue

            data = load_json(process_path)
            status = diagnosis_status(data)
            if status != "success":
                print(f"  [{pair_index}/{total_pairs}] case {case_id}: skip (status={status})")
                report["skipped_cases"].append({"model": model_name, "case_id": case_id, "reason": status or "missing_status"})
                model_report[f"skipped_{status or 'missing_status'}"] += 1
                continue

            source_case = source_case_for(model_dir, case_id, fault_type)
            try:
                print(f"  [{pair_index}/{total_pairs}] case {case_id}: annotating...", end=" ", flush=True)
                validated = annotate_case(process_path, data, source_case, model_name, fault_type, defaults, force_llm)
                atoms = validated["candidate_atoms"]
                all_atoms.extend(atoms)
                model_report["success_cases"] += 1
                model_report["atoms"] += len(atoms)
                print(f"ok: {len(atoms)} atoms")
            except Exception as e:
                print(f"error: {e}")
                report["skipped_cases"].append({"model": model_name, "case_id": case_id, "reason": f"error: {e}"})
                model_report["errors"] += 1
        skipped = sum(v for k, v in model_report.items() if k.startswith("skipped_") or k == "missing_process_json")
        print(
            f"  done: success={model_report['success_cases']}, skipped={skipped}, "
            f"errors={model_report.get('errors', 0)}, atoms={model_report['atoms']}"
        )
        report["models"][model_name] = dict(model_report)

    validate_candidate_pool(all_atoms)
    write_yaml(output_dir / "all_atoms.yaml", {"candidate_atoms": all_atoms})

    total_success = sum(m.get("success_cases", 0) for m in report["models"].values())
    total_atoms = sum(m.get("atoms", 0) for m in report["models"].values())
    total_errors = sum(m.get("errors", 0) for m in report["models"].values())
    print(f"\ntotal: success_cases={total_success}, atoms={len(all_atoms)}, errors={total_errors}, output={output_dir}")

    return all_atoms, report
