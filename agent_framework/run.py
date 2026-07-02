from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple


AGENT_ROOT = Path(__file__).resolve().parent
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from prompts.RCA_candidate import agent_prompt, build_expected_output
from prompts.config_utils import load_config
from prompts.prompt_optimization import get_cot_prompt, get_rag_prompt
from runtime.agent_runtime import LightweightSymptomRuntime
from runtime.logger import TraceLogger
from runtime.model_runner import ModelRunner
from runtime.output_parser import OutputParser
from runtime.prompt_builder import PromptBuilder
from runtime.state import init_case_state
from runtime.symptom_dag import SymptomDagRegistry
from runtime.tool_executor import ToolExecutor
from tools.definition import create_k8s_tools
from tools.registry import build_tool_registry, render_tools_description


SYSTEM_ALIASES = {
    "boutique": "boutique",
    "trainticket": "trainticket",
    "train-ticket": "trainticket",
}

SYSTEM_TOOL_NAMES = {
    "boutique": "boutique",
    "trainticket": "train-ticket",
}

SYSTEM_DEFAULT_NAMESPACES = {
    "boutique": "boutique",
    "trainticket": "train-ticket",
}


def normalize_system(system: Any) -> str:
    key = str(system or "").strip().lower()
    if key not in SYSTEM_ALIASES:
        raise ValueError(f"Unsupported system: {system!r}")
    return SYSTEM_ALIASES[key]


def load_metadata(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_backstory(strategy: str) -> str:
    if strategy in {"base", "hulu"}:
        return agent_prompt
    if strategy == "cot":
        return get_cot_prompt()
    if strategy == "rag":
        return get_rag_prompt()
    if strategy == "icl":
        raise ValueError("ICL is disabled because category-scoped demonstrations leak fault_category.")
    raise ValueError(f"Unknown prompt_strategy: {strategy}")


def build_model_runner(config: Dict[str, Any]) -> ModelRunner:
    api_key = os.environ.get("OPENAI_API_KEY") or config.get("api_key")
    api_base = os.environ.get("OPENAI_API_BASE") or config.get("api_base")
    if not api_key:
        raise ValueError("Set OPENAI_API_KEY or model.api_key before running diagnosis.")
    return ModelRunner(
        model_name=config["model"],
        provider="openai_compatible",
        api_base=api_base,
        api_key=api_key,
        temperature=config.get("temperature", 0.0),
        max_tokens=config.get("max_tokens", 4096),
        timeout=config.get("timeout"),
    )


def resolve_cases(fault_root: Path, case_name: Any) -> List[str]:
    if case_name is not None and str(case_name).strip():
        return [str(case_name).strip()]
    if not fault_root.exists():
        raise FileNotFoundError(f"Fault root not found: {fault_root}")
    cases = sorted(path.name for path in fault_root.iterdir() if path.is_dir())
    if not cases:
        raise ValueError(f"No cases found under: {fault_root}")
    return cases


def resolve_split_cases(
    split_file: Path,
    split: str,
    fault_category: str,
    system_name: str,
) -> List[Tuple[str, str]]:
    if split not in {"train", "test"}:
        raise ValueError("diagnosis.split must be 'train' or 'test'.")
    if not split_file.exists():
        raise FileNotFoundError(f"Case split file not found: {split_file}")

    data = json.loads(split_file.read_text(encoding="utf-8"))
    selected = set()
    for system_entry in data.get("splits", []):
        try:
            entry_system = normalize_system(system_entry.get("system"))
        except ValueError:
            continue
        if entry_system != system_name:
            continue
        for root_cause_entry in system_entry.get("root_cause_splits", []):
            for identifier in root_cause_entry.get(split, []):
                parts = str(identifier).strip().split("/")
                if len(parts) != 3 or normalize_system(parts[0]) != system_name:
                    raise ValueError(f"Invalid {system_name} case identifier: {identifier}")
                data_fault_type, case_id = parts[1], parts[2]
                if fault_category != "all" and data_fault_type != fault_category:
                    continue
                selected.add((data_fault_type, case_id))

    if not selected:
        raise ValueError(
            f"No {system_name} {split} cases found for fault_category={fault_category!r}."
        )
    return sorted(selected, key=lambda item: (item[0], int(item[1])))


def run_single_case(
    case_name: str,
    fault_root: Path,
    save_root: Path,
    fault_category: str,
    max_iterations: int,
    prompt_strategy: str,
    model_name: str,
    model_runner: ModelRunner,
    symptom_registry: SymptomDagRegistry,
    system_name: str,
) -> None:
    case_path = fault_root / case_name
    metadata = load_metadata(case_path / "metadata.json")
    default_namespace = SYSTEM_DEFAULT_NAMESPACES[system_name]
    namespace = str(metadata.get("namespace") or default_namespace)

    trace_dir = save_root / f"{model_name}_{prompt_strategy}" / fault_category / case_name
    trace_dir.mkdir(parents=True, exist_ok=True)
    result_path = trace_dir / "result_raw.json"
    if result_path.exists():
        print(f"[SKIP] Existing result: {case_name}")
        return

    tool_system = SYSTEM_TOOL_NAMES[system_name]
    tools = create_k8s_tools(str(case_path), system=tool_system, fault_category=None)
    tool_registry = build_tool_registry(tools)
    prompt_builder = PromptBuilder(
        tools_description=render_tools_description(tool_registry),
        symptom_registry=symptom_registry,
        backstory_prompt=build_backstory(prompt_strategy),
        # Always render the full taxonomy/root-cause space. The data folder's
        # fault_category is intentionally not passed into the prompt.
        expected_output=build_expected_output(tool_system),
    )
    trace_logger = TraceLogger(str(trace_dir))
    runtime = LightweightSymptomRuntime(
        prompt_builder=prompt_builder,
        model_runner=model_runner,
        output_parser=OutputParser(),
        tool_executor=ToolExecutor(tool_registry),
        trace_logger=trace_logger,
        symptom_registry=symptom_registry,
    )
    query = str(metadata.get("query") or "")
    state = init_case_state(
        case_id=case_name,
        system_name=system_name,
        question=(
            f"The Kubernetes environment in namespace `{namespace}` is experiencing a fault. "
            f"A high-level symptom has been reported: '{query}'. Diagnose the root cause."
        ),
        case_path=str(case_path),
        max_steps=max_iterations,
        ground_truth=(
            metadata.get("result")
            if isinstance(metadata.get("result"), dict)
            else {"raw_result": metadata.get("result")}
        ),
        metadata={
            "namespace": namespace,
            "query": query,
            "prompt_strategy": prompt_strategy,
            "model_name": model_name,
        },
    )
    final_state = runtime.run_case(state)
    result_path.write_text(
        json.dumps(
            {
                "Completed": str(final_state.final_answer or ""),
                "finished": final_state.finished,
                "stop_reason": final_state.stop_reason,
                "steps_used": final_state.current_step,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[DONE] case={case_name} finished={final_state.finished} "
        f"steps={final_state.current_step} trace={trace_logger.get_trace_path(final_state)}"
    )


def main() -> None:
    config = load_config(str(AGENT_ROOT / "configs/model_configs.yaml"))
    model_config = config.model
    diagnosis = config.diagnosis
    system_name = normalize_system(diagnosis.get("system") or "boutique")
    max_iterations = int(diagnosis.get("max_iterations") or 20)
    if max_iterations <= 4:
        raise ValueError("diagnosis.max_iterations must be greater than 4.")

    dataset_root = Path(diagnosis["dataset_root"])
    fault_category = str(diagnosis["fault_category"]).strip().lower()
    save_root = Path(diagnosis["save_root"]) / system_name
    dag_dir = Path(
        diagnosis.get("symptom_dag_dir")
        or f"atom_cards/{system_name}/symptom_dags"
    )
    if not dag_dir.is_absolute():
        dag_dir = AGENT_ROOT / dag_dir
    registry = SymptomDagRegistry.load(dag_dir, expected_system=system_name)
    model_runner = build_model_runner(model_config)
    model_name = str(model_config["model"])
    prompt_strategy = str(diagnosis.get("prompt_strategy") or "base")

    case_name = diagnosis.get("case_name")
    split = str(diagnosis.get("case_split") or "").strip().lower()
    if case_name is not None and str(case_name).strip():
        if fault_category == "all":
            raise ValueError(
                "diagnosis.case_name requires a concrete fault_category, not 'all'."
            )
        selected_cases = [(fault_category, str(case_name).strip())]
    elif split:
        split_file = Path(str(diagnosis.get("case_split_file") or "")).expanduser()
        selected_cases = resolve_split_cases(split_file, split, fault_category, system_name)
    else:
        if fault_category == "all":
            raise ValueError(
                "fault_category='all' requires diagnosis.split and case_split_file."
            )
        fault_root = dataset_root / "benchmark" / system_name / fault_category
        selected_cases = [
            (fault_category, item)
            for item in resolve_cases(fault_root, case_name)
        ]

    print(
        f"[PLAN] fault_category={fault_category} split={split or 'unfiltered'} "
        f"system={system_name} cases={len(selected_cases)} save_root={save_root}"
    )
    for data_fault_type, selected_case_name in selected_cases:
        fault_root = dataset_root / "benchmark" / system_name / data_fault_type
        try:
            run_single_case(
                case_name=selected_case_name,
                fault_root=fault_root,
                save_root=save_root,
                fault_category=data_fault_type,
                max_iterations=max_iterations,
                prompt_strategy=prompt_strategy,
                model_name=model_name,
                model_runner=model_runner,
                symptom_registry=registry,
                system_name=system_name,
            )
        except Exception as exc:
            print(
                f"[ERROR] fault_category={data_fault_type} "
                f"case={selected_case_name}: {exc}"
            )


if __name__ == "__main__":
    main()
