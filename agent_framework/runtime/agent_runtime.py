from __future__ import annotations

import json
from typing import Any, Dict, Tuple

from .state import CaseState, StepRecord


BASELINE_ACTIONS: Tuple[Tuple[str, Dict[str, Any]], ...] = (
    ("GetResources", {"resource_type": "pods", "namespace": "<namespace>", "output_wide": True}),
    ("GetResources", {"resource_type": "deployments", "namespace": "<namespace>"}),
    ("GetResources", {"resource_type": "services", "namespace": "<namespace>"}),
    ("GetAlerts", {}),
)
INTERNAL_ACTIONS = {"SelectSymptom", "LoadAtom"}
SUPPORTED_SYSTEMS = {"boutique", "trainticket"}


class LightweightSymptomRuntime:
    """Original ReAct loop plus two explicit, agent-controlled navigation actions."""

    def __init__(
        self,
        prompt_builder,
        model_runner,
        output_parser,
        tool_executor,
        trace_logger,
        symptom_registry,
    ):
        self.prompt_builder = prompt_builder
        self.model_runner = model_runner
        self.output_parser = output_parser
        self.tool_executor = tool_executor
        self.trace_logger = trace_logger
        self.symptom_registry = symptom_registry

    def run_case(self, state: CaseState) -> CaseState:
        if state.system_name not in SUPPORTED_SYSTEMS:
            raise ValueError(
                "cloudops_agent_v2_symptom supports system_name in "
                f"{sorted(SUPPORTED_SYSTEMS)}."
            )
        if state.max_steps <= len(BASELINE_ACTIONS):
            raise ValueError("max_steps must be greater than four baseline steps.")
        if state.current_step != 0 or state.history:
            raise ValueError("LightweightSymptomRuntime expects a fresh CaseState.")

        self._run_baseline(state)
        while not state.finished and state.current_step < state.max_steps:
            step = self._run_agent_step(state)
            state.history.append(step)
            state.current_step += 1

            if step.action_type == "finish":
                state.finished = True
                state.final_answer = step.final_answer
                state.stop_reason = "final_answer"
            self.trace_logger.save_case_state(state)

        if not state.finished and state.current_step >= state.max_steps:
            state.stop_reason = "max_steps"
            self.trace_logger.save_case_state(state)
        return state

    def _run_baseline(self, state: CaseState) -> None:
        namespace = str(state.metadata.get("namespace") or "boutique")
        for action_name, template_input in BASELINE_ACTIONS:
            action_input = {
                key: (namespace if value == "<namespace>" else value)
                for key, value in template_input.items()
            }
            result = self.tool_executor.execute(action_name, action_input)
            state.history.append(
                StepRecord(
                    step_id=state.current_step + 1,
                    prompt="",
                    raw_model_output="",
                    thought="Automatic universal baseline collection.",
                    action_type="tool",
                    action_name=action_name,
                    action_input=action_input,
                    observation=result.get("observation"),
                    error=result.get("error"),
                    tool_latency=result.get("latency"),
                )
            )
            state.current_step += 1
            self.trace_logger.save_case_state(state)

    def _run_agent_step(self, state: CaseState) -> StepRecord:
        step_id = state.current_step + 1
        prompt = self.prompt_builder.build(state)
        raw_output = ""
        latency = input_tokens = output_tokens = None
        try:
            result = self.model_runner.generate(prompt)
            raw_output = result.get("text", "")
            latency = result.get("latency")
            input_tokens = result.get("input_tokens")
            output_tokens = result.get("output_tokens")
        except Exception as exc:
            return StepRecord(
                step_id=step_id,
                prompt=prompt,
                raw_model_output=raw_output,
                action_type="invalid",
                error=f"ModelRunner error: {exc}",
            )

        parsed = self.output_parser.parse(raw_output)
        common = {
            "step_id": step_id,
            "prompt": prompt,
            "raw_model_output": raw_output,
            "thought": parsed.get("thought"),
            "model_latency": latency,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
        if parsed.get("type") == "finish":
            return StepRecord(
                **common,
                action_type="finish",
                final_answer=parsed.get("final_answer"),
            )
        if parsed.get("type") != "tool":
            return StepRecord(
                **common,
                action_type="invalid",
                action_name=parsed.get("action_name"),
                action_input=parsed.get("action_input"),
                error=parsed.get("error") or "Invalid model output.",
            )

        action_name = parsed.get("action_name")
        action_input = parsed.get("action_input") or {}
        if action_name in INTERNAL_ACTIONS:
            observation, error = self._execute_internal(action_name, action_input, state)
            return StepRecord(
                **common,
                action_type="internal",
                action_name=action_name,
                action_input=action_input,
                observation=observation,
                error=error,
            )

        tool_result = self.tool_executor.execute(action_name, action_input)
        return StepRecord(
            **common,
            action_type="tool",
            action_name=action_name,
            action_input=action_input,
            observation=tool_result.get("observation"),
            error=tool_result.get("error"),
            tool_latency=tool_result.get("latency"),
        )

    def _execute_internal(
        self, action_name: str, action_input: Dict[str, Any], state: CaseState
    ) -> Tuple[str, str | None]:
        if action_name == "SelectSymptom":
            symptom_id = action_input.get("symptom_id")
            if not isinstance(symptom_id, str) or not self.symptom_registry.has_symptom(symptom_id):
                error = (
                    "SelectSymptom requires an exact symptom_id from the catalog; "
                    "no fuzzy or evidence-based matching is performed."
                )
                payload = {
                    "error": error,
                    "available_symptom_ids": sorted(self.symptom_registry.dags),
                }
                return json.dumps(payload, ensure_ascii=False), error
            state.active_symptom_id = symptom_id
            frontier = self.symptom_registry.frontier(symptom_id, state.loaded_atom_ids)
            return (
                json.dumps(
                    {
                        "selected_symptom_id": symptom_id,
                        "available_atoms": [skill.summary() for skill in frontier],
                    },
                    ensure_ascii=False,
                ),
                None,
            )

        atom_id = action_input.get("atom_id")
        if not state.active_symptom_id:
            error = "LoadAtom requires an active symptom. Call SelectSymptom first."
            return json.dumps({"error": error}, ensure_ascii=False), error
        if atom_id in state.loaded_atom_ids:
            error = f"Atom {atom_id!r} has already been loaded."
            return json.dumps({"error": error}, ensure_ascii=False), error
        frontier = self.symptom_registry.frontier(
            state.active_symptom_id, state.loaded_atom_ids
        )
        frontier_ids = {skill.atom_id for skill in frontier}
        if not isinstance(atom_id, str) or atom_id not in frontier_ids:
            error = (
                "LoadAtom accepts only an exact atom_id from the current frontier; "
                "no fuzzy matching or automatic routing is performed."
            )
            return (
                json.dumps(
                    {"error": error, "available_atom_ids": sorted(frontier_ids)},
                    ensure_ascii=False,
                ),
                error,
            )
        state.loaded_atom_ids.append(atom_id)
        return (
            json.dumps(
                self.symptom_registry.skill(atom_id).to_prompt_dict(),
                ensure_ascii=False,
            ),
            None,
        )
