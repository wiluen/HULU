#!/usr/bin/env python3
"""Stage 5-8: merge root-cause atoms and recover executable paths."""

from __future__ import annotations

from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

import yaml

from .config import MERGE_PROMPT_PATH, MIN_BUCKET_ATOMS
from .io_utils import atom_global_id, format_tool_path, load_yaml, write_yaml
from .llm_client import call_yaml_with_retry, extract_llm_defaults
from .validators import validate_merged_atoms


def verb_from_anchor(anchor_name: str) -> str:
    return anchor_name.strip().split("_", 1)[0].lower()


def group_by_verb(root_cause: str, atoms: list[dict[str, Any]], output_dir: Path) -> OrderedDict[str, list[dict[str, Any]]]:
    buckets: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for atom in atoms:
        anchor_name = atom.get("anchor_name")
        if not isinstance(anchor_name, str) or not anchor_name.strip():
            raise ValueError(f"{root_cause}: atom has invalid anchor_name")
        buckets.setdefault(verb_from_anchor(anchor_name), []).append(atom)

    root_dir = output_dir / root_cause
    for path in root_dir.glob("atoms_by_verb_*.yaml"):
        path.unlink()
    for verb, bucket_atoms in buckets.items():
        write_yaml(root_dir / f"atoms_by_verb_{verb}.yaml", {"candidate_atoms": bucket_atoms})
    return buckets


def prepare_raw_atoms_for_merge(atoms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prepared = []
    for atom in atoms:
        source_actions = atom.get("source_action") or []
        source_action_summary = [
            {"step_id": action.get("step_id"), "action_name": action.get("action_name")}
            for action in source_actions
            if isinstance(action, dict)
        ]
        prepared.append(
            {
                "atom_id": atom_global_id(atom),
                "anchor_name": atom.get("anchor_name"),
                "diagnostic_intent": atom.get("diagnostic_intent"),
                "precondition_summary": atom.get("precondition_summary"),
                "precondition_evidence": atom.get("precondition_evidence"),
                "action_summary": atom.get("action_summary"),
                "decision_made": atom.get("decision_made"),
                "decision_evidence": atom.get("decision_evidence"),
                "load_condition_seed": atom.get("load_condition_seed"),
                "expected_evidence_output": atom.get("expected_evidence_output"),
                "quality": atom.get("quality"),
                "ground_truth": atom.get("ground_truth"),
                "source_action": source_action_summary,
            }
        )
    return prepared


def infer_atom_type(atom: dict[str, Any]) -> str:
    text = " ".join(
        str(atom.get(field, ""))
        for field in ["anchor_name", "diagnostic_intent", "action_summary", "decision_made", "expected_evidence_output"]
    ).lower()
    if "confirm" in text or "root_cause_confirmed" in text or "root cause" in text:
        return "confirmation"
    if "classif" in text or "reason" in text or "determine why" in text or "failure reason" in text:
        return "classifier"
    if "locate" in text or "identify" in text or "find" in text or "failing_" in text:
        return "discovery"
    if "exclude" in text or "rule out" in text or "no anomaly" in text:
        return "exclusion"
    return "diagnostic_step"


def prepare_merged_atoms_for_merge(merged_atoms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prepared = []
    for atom in merged_atoms:
        prepared.append(
            {
                "atom_id": atom["merged_id"],
                "action_verb": atom["action_verb"],
                "atom_type": atom["atom_type"],
                "diagnostic_intent": atom["diagnostic_intent"],
                "merged_description": atom["merged_description"],
                "when_to_load": atom["when_to_load"],
                "precondition": atom["precondition"],
                "primary_path": atom["primary_path"],
                "alternative_paths": atom["alternative_paths"],
                "expected_evidence_output": atom["expected_evidence_output"],
                "candidate_decision_made": atom["candidate_decision_made"],
                "quality": atom["quality"],
                "source_atom_ids": atom["source_atom_ids"],
            }
        )
    return prepared


def compact_field(value: Any, limit: int = 220) -> str:
    text = "" if value is None else str(value)
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def prepare_merged_atoms_for_semantic_merge(merged_atoms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compact already-merged atoms for cross/global semantic merge.

    Cross-verb/global merging only needs to decide which intermediate atoms are
    semantically compatible. Raw source_atom_ids are large and deterministic, so
    the LLM sees only intermediate merged_ids; code expands them back afterward.
    """

    prepared = []
    for atom in merged_atoms:
        decision_summaries = []
        for decision in atom.get("candidate_decision_made") or []:
            summary = compact_field(
                f"if {decision.get('condition')}: {decision.get('decision')}",
                220,
            )
            decision_summaries.append(summary)
        when_to_load = atom.get("when_to_load") or {}
        prepared.append(
            {
                "atom_id": atom["merged_id"],
                "action_verb": atom["action_verb"],
                "atom_type": atom["atom_type"],
                "diagnostic_intent": compact_field(atom["diagnostic_intent"], 220),
                "merged_description": compact_field(atom["merged_description"], 220),
                "when_to_load": {
                    "hard": [compact_field(item, 160) for item in list(when_to_load.get("hard") or [])],
                    "soft": [compact_field(item, 120) for item in list(when_to_load.get("soft") or [])[:3]],
                    "negative": [compact_field(item, 120) for item in list(when_to_load.get("negative") or [])[:3]],
                },
                "precondition": compact_field(atom["precondition"], 220),
                "expected_evidence_output": list(atom["expected_evidence_output"])[:6],
                "decision_summaries": decision_summaries[:3],
                "source_atom_ids": [atom["merged_id"]],
            }
        )
    return prepared


def build_merge_user_prompt(bucket_name: str, atoms: list[dict[str, Any]]) -> str:
    atoms_yaml = yaml.dump(atoms, Dumper=yaml.SafeDumper, allow_unicode=True, sort_keys=False, width=120)
    return f"""Action bucket: {bucket_name}

Input atoms:
{atoms_yaml}

Return only the YAML list of merged atoms for this bucket.
Keep text fields concise, preferably under 20 words.
Use compact source_atom_ids entries and do not truncate any source_atom_id.
"""


def build_cross_merge_prompt(stage_name: str, root_cause: str, merged_atoms: list[dict[str, Any]]) -> tuple[str, str]:
    system_prompt = (
        MERGE_PROMPT_PATH.read_text(encoding="utf-8").rstrip()
        + f"""

Additional task-specific constraints for {stage_name}:
- You are merging already-merged diagnostic atoms within root cause {root_cause}.
- Merge only atoms with compatible when_to_load.hard and the same diagnostic intent, even if their action verbs differ.
- Do not require identical candidate_decision_made branches; preserve different observed outcomes as separate candidate decisions.
- Do not merge different atom_type stages such as discovery, classifier, and confirmation.
- IMPORTANT: input source_atom_ids are compact intermediate atom ids, such as m1, m2, not raw trace atom ids.
- Preserve every input intermediate atom id from source_atom_ids exactly once in the output.
- The input omits raw paths and raw source ids to reduce noise; primary_path and alternative_paths will be recovered by code later.
- The input uses decision_summaries instead of full candidate_decision_made to reduce noise.
- Keep output primary_path concise; it may be a short placeholder derived from the dominant action.
- Output the same merged atom schema as the original prompt.
- Choose action_verb from the dominant or most representative action among merged items.
- Return pure YAML only.
"""
    )
    user_prompt = build_merge_user_prompt(stage_name, prepare_merged_atoms_for_semantic_merge(merged_atoms))
    return system_prompt, user_prompt


def raw_atom_to_singleton(atom: dict[str, Any], merged_id: str) -> dict[str, Any]:
    verb = verb_from_anchor(str(atom["anchor_name"]))
    source_id = atom_global_id(atom)
    return {
        "merged_id": merged_id,
        "action_verb": verb,
        "atom_type": infer_atom_type(atom),
        "diagnostic_intent": atom["diagnostic_intent"],
        "merged_description": atom["action_summary"],
        "when_to_load": {
            "hard": [atom.get("load_condition_seed") or atom.get("precondition_summary") or "See precondition."],
            "soft": [],
            "negative": [],
        },
        "precondition": atom["precondition_summary"],
        "primary_path": format_tool_path(atom.get("source_action") or []),
        "alternative_paths": [],
        "expected_evidence_output": list(atom.get("expected_evidence_output") or ["diagnostic_evidence"]),
        "candidate_decision_made": [
            {
                "condition": "Observed evidence matches this source atom's diagnostic outcome.",
                "decision": atom["decision_made"],
                "evidence_output": list(atom.get("expected_evidence_output") or ["diagnostic_evidence"]),
                "source_atom_ids": [source_id],
            }
        ],
        "quality": atom["quality"],
        "quality_note": f"Singleton from 1 {atom['quality']} atom",
        "source_atom_ids": [source_id],
    }


def merge_raw_bucket_with_llm(
    verb: str,
    atoms: list[dict[str, Any]],
    start_index: int,
    defaults: dict[str, Any],
) -> list[dict[str, Any]]:
    system_prompt = MERGE_PROMPT_PATH.read_text(encoding="utf-8")
    user_prompt = build_merge_user_prompt(verb, prepare_raw_atoms_for_merge(atoms))
    input_ids = {atom_global_id(atom) for atom in atoms}

    def _validate(parsed: Any) -> None:
        if not isinstance(parsed, list):
            raise ValueError("LLM output must be a list of merged atoms.")
        for i, atom in enumerate(parsed):
            if not isinstance(atom, dict):
                raise ValueError(f"Merged atom {i+1} must be a mapping.")
            if "merged_id" not in atom or "source_atom_ids" not in atom:
                raise ValueError(f"Merged atom {i+1} missing required fields.")
        validate_merged_atoms(parsed, input_ids, start_index=start_index)

    parsed = call_yaml_with_retry(system_prompt, user_prompt, _validate, defaults)
    merged = validate_merged_atoms(parsed, input_ids, start_index=start_index)
    for atom in merged:
        if atom.get("action_verb") != verb:
            atom["action_verb"] = verb
    return merged


def merge_merged_atoms_with_llm(
    root_cause: str,
    stage_name: str,
    merged_atoms: list[dict[str, Any]],
    defaults: dict[str, Any],
    start_index: int = 1,
) -> list[dict[str, Any]]:
    proxy_ids = {atom["merged_id"] for atom in merged_atoms}
    raw_input_ids = {source_id for atom in merged_atoms for source_id in atom["source_atom_ids"]}
    proxy_to_raw = {atom["merged_id"]: list(atom["source_atom_ids"]) for atom in merged_atoms}
    system_prompt, user_prompt = build_cross_merge_prompt(stage_name, root_cause, merged_atoms)

    def _validate(parsed: Any) -> None:
        if not isinstance(parsed, list):
            raise ValueError("LLM output must be a list of merged atoms.")
        for i, atom in enumerate(parsed):
            if not isinstance(atom, dict):
                raise ValueError(f"Merged atom {i+1} must be a mapping.")
            if "merged_id" not in atom or "source_atom_ids" not in atom:
                raise ValueError(f"Merged atom {i+1} missing required fields.")
        validate_merged_atoms(parsed, proxy_ids, start_index=start_index)

    parsed = call_yaml_with_retry(system_prompt, user_prompt, _validate, defaults)
    proxy_merged = validate_merged_atoms(parsed, proxy_ids, start_index=start_index)
    expanded = expand_proxy_source_ids(proxy_merged, proxy_to_raw)
    return validate_merged_atoms(expanded, raw_input_ids, start_index=start_index)


def expand_proxy_source_ids(
    merged_atoms: list[dict[str, Any]],
    proxy_to_raw: dict[str, list[str]],
) -> list[dict[str, Any]]:
    expanded_atoms = []
    for atom in merged_atoms:
        output = dict(atom)
        proxy_source_ids = list(atom.get("source_atom_ids") or [])
        raw_source_ids = []
        for proxy_id in proxy_source_ids:
            raw_source_ids.extend(proxy_to_raw[proxy_id])
        output["source_atom_ids"] = raw_source_ids

        expanded_decisions = []
        for decision in atom.get("candidate_decision_made") or []:
            decision_output = dict(decision)
            decision_raw_ids = []
            for proxy_id in decision.get("source_atom_ids") or []:
                decision_raw_ids.extend(proxy_to_raw[proxy_id])
            decision_output["source_atom_ids"] = decision_raw_ids
            expanded_decisions.append(decision_output)
        output["candidate_decision_made"] = expanded_decisions
        expanded_atoms.append(output)
    return expanded_atoms


def chunk_items(items: list[dict[str, Any]], chunk_size: int) -> list[list[dict[str, Any]]]:
    if chunk_size <= 0:
        return [items]
    return [items[index:index + chunk_size] for index in range(0, len(items), chunk_size)]


def merge_raw_bucket_chunked(
    root_cause: str,
    verb: str,
    bucket_atoms: list[dict[str, Any]],
    root_dir: Path,
    output_path: Path,
    start_index: int,
    defaults: dict[str, Any],
    force_llm: bool,
    chunk_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    chunks = chunk_items(bucket_atoms, chunk_size)
    chunk_merged: list[dict[str, Any]] = []
    chunk_reports = []
    next_index = start_index

    for chunk_number, chunk_atoms in enumerate(chunks, start=1):
        chunk_path = root_dir / f"merged_atoms_by_verb_{verb}_chunk_{chunk_number:03d}.yaml"
        chunk_source_ids = {atom_global_id(atom) for atom in chunk_atoms}
        chunk_used_llm = False
        if chunk_path.exists() and not force_llm:
            merged = validate_merged_atoms(load_yaml(chunk_path), chunk_source_ids, start_index=next_index)
            tag = "cache"
        elif len(chunk_atoms) >= MIN_BUCKET_ATOMS:
            merged = merge_raw_bucket_with_llm(verb, chunk_atoms, next_index, defaults)
            write_yaml(chunk_path, merged)
            chunk_used_llm = True
            tag = "LLM"
        else:
            merged = [raw_atom_to_singleton(atom, f"m{next_index + index}") for index, atom in enumerate(chunk_atoms)]
            write_yaml(chunk_path, merged)
            tag = "singleton"

        print(f"      [chunk {chunk_number}/{len(chunks)}] {len(chunk_atoms)} → {len(merged)} ({tag})")
        chunk_reports.append({
            "chunk": chunk_number,
            "input_atoms": len(chunk_atoms),
            "merged_atoms": len(merged),
            "llm_used": chunk_used_llm,
            "output": str(chunk_path),
        })
        chunk_merged.extend(merged)
        next_index += len(merged)

    all_source_ids = {atom_global_id(atom) for atom in bucket_atoms}
    if len(chunk_merged) > 1:
        consolidated = merge_merged_atoms_with_llm(
            root_cause,
            f"{verb}_chunk_consolidation",
            chunk_merged,
            defaults,
            start_index=start_index,
        )
        consolidation_llm_used = True
        tag = "LLM"
    else:
        consolidated = validate_merged_atoms(chunk_merged, all_source_ids, start_index=start_index)
        consolidation_llm_used = False
        tag = "single_chunk"

    write_yaml(output_path, consolidated)
    print(f"      [chunk consolidation] {len(chunk_merged)} → {len(consolidated)} ({tag})")
    return consolidated, {
        "chunked": True,
        "chunk_size": chunk_size,
        "chunks": len(chunks),
        "chunk_reports": chunk_reports,
        "chunk_merged_atoms": len(chunk_merged),
        "consolidation_llm_used": consolidation_llm_used,
    }


def merge_merged_atoms_chunked(
    root_cause: str,
    stage_name: str,
    merged_atoms: list[dict[str, Any]],
    root_dir: Path,
    output_path: Path,
    defaults: dict[str, Any],
    force_llm: bool,
    chunk_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    all_source_ids = {source_id for atom in merged_atoms for source_id in atom["source_atom_ids"]}
    effective_chunk_size = chunk_size
    if output_path.exists() and not force_llm:
        existing = validate_merged_atoms(load_yaml(output_path), all_source_ids, start_index=1)
        return existing, {
            "chunked": False,
            "llm_used": False,
            "cache_used": True,
            "input_atoms": len(merged_atoms),
            "merged_atoms": len(existing),
        }

    if effective_chunk_size <= 0 or len(merged_atoms) <= effective_chunk_size:
        print(f"      [{stage_name}] LLM input atoms={len(merged_atoms)}", flush=True)
        merged = merge_merged_atoms_with_llm(root_cause, stage_name, merged_atoms, defaults)
        write_yaml(output_path, merged)
        return merged, {
            "chunked": False,
            "llm_used": True,
            "cache_used": False,
            "input_atoms": len(merged_atoms),
            "merged_atoms": len(merged),
        }

    chunks = chunk_items(merged_atoms, effective_chunk_size)
    chunk_merged: list[dict[str, Any]] = []
    chunk_reports = []
    for chunk_number, chunk_atoms in enumerate(chunks, start=1):
        chunk_path = root_dir / f"{output_path.stem}_chunk_{chunk_number:03d}.yaml"
        chunk_source_ids = {source_id for atom in chunk_atoms for source_id in atom["source_atom_ids"]}
        if chunk_path.exists() and not force_llm:
            merged = validate_merged_atoms(load_yaml(chunk_path), chunk_source_ids, start_index=1)
            tag = "cache"
            llm_used = False
        else:
            print(f"      [{stage_name} chunk {chunk_number}/{len(chunks)}] LLM input atoms={len(chunk_atoms)}", flush=True)
            merged = merge_merged_atoms_with_llm(
                root_cause,
                f"{stage_name}_chunk_{chunk_number:03d}",
                chunk_atoms,
                defaults,
            )
            write_yaml(chunk_path, merged)
            tag = "LLM"
            llm_used = True
        print(f"      [{stage_name} chunk {chunk_number}/{len(chunks)}] {len(chunk_atoms)} → {len(merged)} ({tag})")
        chunk_reports.append({
            "chunk": chunk_number,
            "input_atoms": len(chunk_atoms),
            "merged_atoms": len(merged),
            "llm_used": llm_used,
            "output": str(chunk_path),
        })
        chunk_merged.extend(merged)

    normalized = validate_merged_atoms(chunk_merged, all_source_ids, start_index=1)
    write_yaml(output_path, normalized)
    print(f"      [{stage_name} chunk join] {len(chunk_merged)} → {len(normalized)} (no LLM)")
    return normalized, {
        "chunked": True,
        "chunk_size": effective_chunk_size,
        "chunks": len(chunks),
        "chunk_reports": chunk_reports,
        "chunk_merged_atoms": len(chunk_merged),
        "consolidation": {
            "llm_used": False,
            "reason": "skipped_to_avoid_large_cross_stage_request",
        },
        "input_atoms": len(merged_atoms),
        "merged_atoms": len(normalized),
    }


def recover_paths(merged_atoms: list[dict[str, Any]], atom_index: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    recovered = []
    for atom in merged_atoms:
        path_counts: Counter[str] = Counter()
        first_seen: dict[str, int] = {}
        for order, source_id in enumerate(atom["source_atom_ids"]):
            source_atom = atom_index[source_id]
            path = format_tool_path(source_atom.get("source_action") or [])
            path_counts[path] += 1
            first_seen.setdefault(path, order)
        ordered_paths = sorted(path_counts, key=lambda path: (-path_counts[path], first_seen[path]))
        output = dict(atom)
        output["primary_path"] = ordered_paths[0] if ordered_paths else ""
        output["alternative_paths"] = ordered_paths[1:]
        recovered.append(output)
    return recovered


def merge_root_cause_atoms(
    root_cause: str,
    atoms: list[dict[str, Any]],
    atom_index: dict[str, dict[str, Any]],
    output_dir: Path,
    force_llm: bool,
    merge_chunk_size: int = 20,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    defaults = extract_llm_defaults()
    root_dir = output_dir / root_cause
    buckets = group_by_verb(root_cause, atoms, output_dir)
    next_index = 1
    bucket_merged: list[dict[str, Any]] = []
    bucket_report: dict[str, Any] = {}

    # Stage 5: merge by verb bucket
    verb_count = len(buckets)
    for vi, (verb, bucket_atoms) in enumerate(buckets.items(), start=1):
        output_path = root_dir / f"merged_atoms_by_verb_{verb}.yaml"
        input_ids = {atom_global_id(atom) for atom in bucket_atoms}
        used_llm = False
        chunk_report: dict[str, Any] = {}
        if output_path.exists() and not force_llm:
            merged = validate_merged_atoms(load_yaml(output_path), input_ids, start_index=next_index)
            tag = "cache"
        elif merge_chunk_size > 0 and len(bucket_atoms) > merge_chunk_size:
            merged, chunk_report = merge_raw_bucket_chunked(
                root_cause,
                verb,
                bucket_atoms,
                root_dir,
                output_path,
                next_index,
                defaults,
                force_llm,
                merge_chunk_size,
            )
            used_llm = True
            tag = f"chunked@{merge_chunk_size}"
        elif len(bucket_atoms) >= MIN_BUCKET_ATOMS:
            merged = merge_raw_bucket_with_llm(verb, bucket_atoms, next_index, defaults)
            write_yaml(output_path, merged)
            used_llm = True
            tag = "LLM"
        else:
            merged = [raw_atom_to_singleton(atom, f"m{next_index + index}") for index, atom in enumerate(bucket_atoms)]
            write_yaml(output_path, merged)
            tag = "singleton"

        bucket_merged.extend(merged)
        next_index += len(merged)
        bucket_report[verb] = {
            "input_atoms": len(bucket_atoms),
            "merged_atoms": len(merged),
            "llm_used": used_llm,
            **chunk_report,
        }
        print(f"    [verb {vi}/{verb_count}] {verb}: {len(bucket_atoms)} → {len(merged)} ({tag})")

    # Stage 6: cross-verb merge
    cross_path = root_dir / "merged_atoms_cross_verbs.yaml"
    cross_merged, cross_report = merge_merged_atoms_chunked(
        root_cause,
        "similar_verb_merge",
        bucket_merged,
        root_dir,
        cross_path,
        defaults,
        force_llm,
        merge_chunk_size,
    )
    cross_tag = (
        "cache" if cross_report.get("cache_used")
        else "chunked" if cross_report.get("chunked")
        else "LLM"
    )
    print(f"    cross-verb merge: {len(bucket_merged)} -> {len(cross_merged)} ({cross_tag})")

    # Stage 7: global merge check
    global_path = root_dir / "merged_atoms_global_check.yaml"
    global_merged, global_report = merge_merged_atoms_chunked(
        root_cause,
        "global_root_cause_merge_check",
        cross_merged,
        root_dir,
        global_path,
        defaults,
        force_llm,
        merge_chunk_size,
    )
    global_tag = (
        "cache" if global_report.get("cache_used")
        else "chunked" if global_report.get("chunked")
        else "LLM"
    )
    print(f"    global merge check: {len(cross_merged)} -> {len(global_merged)} ({global_tag})")

    # Stage 8: recover paths
    recovered = recover_paths(global_merged, atom_index)

    # Stage 9: write final merged atoms.
    # LLM anonymization was intentionally removed. If anonymization/generalization
    # is needed, do it as a separate explicit refinement step so the merge stage
    # remains schema-preserving and deterministic after path recovery.
    final_path = root_dir / "merged_atoms_all_verbs.yaml"
    final_merged = recovered
    write_yaml(final_path, final_merged)
    print("    final write: recovered merged atoms")

    merged_id_map = []
    for atom in final_merged:
        for source_id in atom["source_atom_ids"]:
            merged_id_map.append({"source_atom_id": source_id, "merged_id": atom["merged_id"]})
    write_yaml(root_dir / "atom_to_merge_id.yaml", merged_id_map)

    return final_merged, {
        "input_atoms": len(atoms),
        "verb_buckets": bucket_report,
        "bucket_merged_atoms": len(bucket_merged),
        "cross_verb": cross_report,
        "cross_verb_merged_atoms": len(cross_merged),
        "global_check": global_report,
        "global_check_merged_atoms": len(global_merged),
        "final_merged_atoms": len(final_merged),
    }
