from __future__ import annotations

import json
from typing import List, Optional

from .state import CaseState, StepRecord
from .symptom_dag import SymptomDagRegistry


class PromptBuilder:
    """Build one ReAct prompt without extracting or duplicating evidence."""

    def __init__(
        self,
        tools_description: str,
        symptom_registry: SymptomDagRegistry,
        backstory_prompt: Optional[str] = None,
        expected_output: Optional[str] = None,
    ):
        self.tools_description = tools_description
        self.symptom_registry = symptom_registry
        self.backstory_prompt = backstory_prompt or ""
        self.expected_output = expected_output or ""

    def build(self, state: CaseState) -> str:
        sections: List[str] = [
            self.backstory_prompt.strip(),
            self._build_tools_section(),
            self._build_symptom_navigation(state),
            self._build_expected_output(),
            self._build_history(state),
            self._build_case(state),
            self._build_output_protocol(),
            self._build_navigation_decision(state),
        ]
        return "\n\n".join(section for section in sections if section.strip())

    def _build_tools_section(self) -> str:
        return (
            "## Available Diagnostic Tools\n"
            "Use one action per step. Ordinary tools remain available whether or not a symptom is active.\n"
            f"{self.tools_description}"
        )

    def _build_symptom_navigation(self, state: CaseState) -> str:
        available_symptoms = set(self.symptom_registry.dags)
        precedence_lines: List[str] = []
        if {"oom_or_memory_exhaustion", "pod_crash_or_restart"} <= available_symptoms:
            precedence_lines.extend(
                [
                    "- oom_or_memory_exhaustion > pod_crash_or_restart",
                    "  CrashLoopBackOff/restarts justify pod_crash_or_restart while the termination mechanism is unknown.",
                    "  Once OOMKilled, exit code 137, or explicit memory exhaustion is observed, call SelectSymptom for oom_or_memory_exhaustion before loading another crash atom or finalizing.",
                    "  OOMKilled/137 proves the termination mechanism, not the underlying root cause. Use the OOM DAG to distinguish resource-limit configuration from application memory behavior.",
                ]
            )
        if "application_request_or_response_failure" in available_symptoms:
            precedence_lines.extend(
                [
                    "- sustained application request errors > concurrent secondary performance degradation",
                    "  When repeated or high-volume HTTP 4xx/5xx or RPC/business errors occur together with latency, throughput, CPU, or other metric degradation, prioritize application_request_or_response_failure because the performance changes may be downstream effects.",
                    "  One or two isolated HTTP errors are not sufficient for this precedence rule; treat them as incidental unless their pattern, rate, or business impact is clearly meaningful.",
                ]
            )
        if "service_cpu_or_resource_saturation" in available_symptoms:
            precedence_lines.extend(
                [
                    "- strong CPU utilization increase plus cpu_cfs throttling > latency-only performance routing",
                    "  When the same service shows a meaningful CPU-utilization increase together with clear cpu_cfs throttling/throttled-seconds evidence, prioritize service_cpu_or_resource_saturation even if latency also rises.",
                    "  Require both signals and inspect their absolute values, duration, and affected service. A slight CPU fluctuation or tiny cpu_cfs change is not enough and must not override a dominant latency or I/O symptom.",
                ]
            )
        if {"multi_pod_crashloop", "pod_crash_or_restart"} <= available_symptoms:
            precedence_lines.extend(
                [
                    "- multi_pod_crashloop > pod_crash_or_restart when many services crash or restart together",
                    "  A widespread pod crash/restart pattern indicates a shared dependency path and should not be collapsed into an isolated single-service lifecycle symptom.",
                ]
            )
        if "http_request_failure" in available_symptoms:
            precedence_lines.extend(
                [
                    "- HTTP 404/500/503 business request failures share the http_request_failure symptom",
                    "  Treat the HTTP status code as a routing signal rather than a root-cause boundary. Do not decide the branch from 404 versus 500/503 alone; test gateway-route and downstream-failure hypotheses against concrete route, log, dependency, and configuration evidence.",
                ]
            )
        precedence_lines.extend(
            [
                "- dominant metric anomaly > smaller concurrent metric fluctuations",
                "  When several metric types degrade at once, prioritize the symptom supported by the largest meaningful absolute change, sustained magnitude, affected scope, and business impact.",
                "  Do not rank anomalies from percentage change or labels such as New Spike alone. Compare absolute magnitude, normal baseline, duration, affected scope, units, and business impact.",
            ]
        )
        example_symptom = (
            "pod_crash_or_restart"
            if "pod_crash_or_restart" in available_symptoms
            else "multi_pod_crashloop"
            if "multi_pod_crashloop" in available_symptoms
            else sorted(available_symptoms)[0]
        )
        example_atom = self.symptom_registry.dags[example_symptom].entry_atoms[0]
        example_namespace = str(state.metadata.get("namespace") or "<namespace>")
        lines = [
            "## Symptom and Atom-Skill Navigation",
            "You—not the framework—decide whether observations support a symptom and which atom skill is useful.",
            "Surface signals are hints for your reasoning, not rules evaluated by the framework.",
            "When observations match a listed symptom, use its atom DAG as the preferred diagnostic path.",
            "Continue ordinary ReAct only when no listed symptom is supported or when the active DAG has no useful remaining skill.",
            "",
            "### Symptom Overlap and Precedence",
            "Multiple symptoms may be true at different levels of the same incident. The active symptom is provisional, not permanent.",
            "A broad manifestation may be selected first; replace it when later evidence reveals a more specific, higher-priority mechanism.",
            "Current explicit precedence rule:",
            *precedence_lines,
            "Do not postpone an initial broad symptom selection merely because the specific mechanism has not been exposed yet; re-evaluate after every new observation.",
            "",
            "### Competing Atom Branches",
            "When one loaded parent exposes multiple child atoms, treat those children as competing hypotheses unless their intents clearly describe sequential work.",
            "**You MUST explore every evidence-supported branch before finalizing the diagnosis.** Do not stop after testing only one branch — a sibling atom may target a different root cause that produces identical surface symptoms. A single negative or inconclusive confirmation on one branch does not prove the sibling hypotheses are false.",
            "LoadAtom means \"load guidance for testing this hypothesis\"; it never means the atom's name or root cause has been confirmed.",
            "An atom named confirm_x is still only a verification skill. Confirm x only when the collected evidence satisfies that atom's stated intent and expected evidence.",
            "If the evidence contradicts or fails the confirmation criterion, explicitly reject that branch and inspect a relevant untested sibling atom. A terminal atom ends only its graph branch; it does not force finalization and does not remove sibling branches.",
            "**Before finalizing, verify that every available sibling at the current frontier has been either loaded and evaluated, or explicitly rejected with a reason grounded in collected evidence. Unexplored siblings are a signal that diagnosis is incomplete.**",
            "Loading a confirmation atom does not mean its hypothesis is true.",
            "If its expected evidence is not observed, reject that branch and inspect a relevant sibling atom.",
            "Never infer truth from an atom_id, atom name, route_stage, or the framework making that atom available.",
            "",
            "### Final Root Cause Discipline",
            "**Hard constraint:** once a symptom DAG is active, your final rank-1 root_cause MUST be supported by one loaded atom branch or one currently reachable atom branch in that active symptom DAG.",
            "Do not output a rank-1 root_cause that is outside the active symptom DAG, even if a log line or metric superficially resembles that label.",
            "If the best-supported root cause appears to be outside the active DAG, you MUST NOT finalize in the current step. First call SelectSymptom for the better-supported symptom and continue through its atom DAG.",
            "A DAG-external final diagnosis is allowed only when no listed symptom in the catalog can cover the observed evidence. In that rare case, the final answer must explicitly state why the active DAG and all listed symptoms are inapplicable.",
            "If you are unsure whether the proposed root_cause is covered by the active DAG, load or evaluate another reachable/sibling atom instead of finalizing.",
            "",
            "Framework actions:",
            '- SelectSymptom with Action Input: {"symptom_id": "<exact symptom_id>"}',
            '- LoadAtom with Action Input: {"atom_id": "<exact currently available atom_id>"}',
            "SelectSymptom activates a DAG. LoadAtom retrieves guidance; it does not execute the diagnostic tool for you.",
            "",
            "Symptom catalog:",
            json.dumps(self.symptom_registry.catalog(), ensure_ascii=False, indent=2),
        ]
        if state.current_step == 4:
            lines.extend(
                [
                    "",
                    "### IMPORTANT: Initial Symptom Review",
                    "The four baseline observations are now available. You MUST explicitly compare them with the symptom catalog before choosing the next action.",
                    "If a listed symptom is supported, your next action SHOULD be SelectSymptom. Use an ordinary diagnostic tool only if no listed symptom currently fits.",
                ]
            )

        if state.active_symptom_id:
            dag = self.symptom_registry.dags[state.active_symptom_id]
            frontier = self.symptom_registry.frontier(
                state.active_symptom_id, state.loaded_atom_ids
            )
            frontier_summaries = self.symptom_registry.frontier_summaries(
                state.active_symptom_id, state.loaded_atom_ids
            )
            lines.extend(
                [
                    "",
                    f"Active symptom: {dag.symptom_id} — {dag.name}",
                    "Currently available atom skills:",
                    "Each atom includes available_after (loaded parent atom IDs that made it reachable) and frontier_reason (its local DAG relationship).",
                    json.dumps(
                        frontier_summaries,
                        ensure_ascii=False,
                        indent=2,
                    ),
                ]
            )
            if state.loaded_atom_ids:
                lines.append(
                    f"Already loaded atoms (do NOT reload): {json.dumps(state.loaded_atom_ids)}"
                )
            if not frontier:
                lines.append(
                    "This symptom DAG has no remaining atoms. Continue ordinary ReAct, select another symptom, or finish when justified."
                )
        else:
            lines.extend(["", "Active symptom: none", "Currently available atom skills: []"])
        return "\n".join(lines)

    def _build_expected_output(self) -> str:
        if not self.expected_output:
            return ""
        return (
            "## Final Diagnosis Output Requirement\n"
            "When the root cause is sufficiently supported, stop and follow this specification:\n"
            f"{self.expected_output.strip()}"
        )

    def _build_history(self, state: CaseState) -> str:
        if not state.history:
            return "## Previous Steps\nNone yet."
        return "## Previous Steps\n\n" + "\n\n".join(
            self._format_step(step) for step in state.history
        )

    @staticmethod
    def _format_step(step: StepRecord) -> str:
        parts = [f"Step {step.step_id}"]
        if step.thought:
            parts.append(f"Thought: {step.thought}")
        if step.action_type in {"tool", "internal"}:
            parts.append(f"Action: {step.action_name}")
            parts.append(f"Action Input: {json.dumps(step.action_input or {}, ensure_ascii=False)}")
        if step.observation is not None:
            parts.append(f"Observation: {step.observation}")
        if step.error:
            parts.append(f"Error: {step.error}")
        return "\n".join(parts)

    @staticmethod
    def _build_case(state: CaseState) -> str:
        return (
            "## Current Case\n"
            f"Question: {state.question}\n"
            f"Current Step: {state.current_step + 1}\n"
            f"Total Step Budget: {state.max_steps}"
        )

    @staticmethod
    def _build_output_protocol() -> str:
        return (
            "## Output Protocol\n"
            "At this step, do exactly one of the following:\n"
            "1. Call one ordinary diagnostic tool, SelectSymptom, or LoadAtom:\n"
            "Thought: <brief reasoning>\n"
            "Action: <action name>\n"
            "Action Input: <valid JSON object>\n\n"
            "2. If the root cause is sufficiently supported, output the final diagnosis JSON only.\n"
            "Do not mix an Action block with final JSON. Do not invent action or parameter names.\n"
            "A symptom selection result, frontier atom summary, atom_id, or atom skill card is NEVER a final diagnosis."
        )

    def _build_navigation_decision(self, state: CaseState) -> str:
        available_symptoms = set(self.symptom_registry.dags)
        example_symptom = (
            "pod_crash_or_restart"
            if "pod_crash_or_restart" in available_symptoms
            else "multi_pod_crashloop"
            if "multi_pod_crashloop" in available_symptoms
            else sorted(available_symptoms)[0]
        )
        example_atom = self.symptom_registry.dags[example_symptom].entry_atoms[0]
        example_namespace = str(state.metadata.get("namespace") or "<namespace>")
        lines = [
            "## Navigation Decision — Apply This Before Every Action",
            "Use this priority order:",
            "1. Review the latest observations for a listed surface symptom.",
            "2. If a matching symptom exists and is not active, call SelectSymptom before more ordinary exploration.",
            "3. If a symptom is active and a relevant atom is available, call LoadAtom before improvising that diagnostic step yourself.",
            "   If multiple atoms are available, you must eventually test every branch before finalizing. Start with the best-supported one, but do not finalize until all competing branches have been loaded and evaluated. Availability does not imply truth.",
            "4. After LoadAtom, follow its core_action or an appropriate optional_action using one ordinary diagnostic tool call.",
            "   The atom may recommend an action you already performed earlier. Reuse the existing observation when it is still sufficient; do not repeat a tool call mechanically.",
            "   After applying the skill, accept its confirmation only if its evidence criterion is met. Otherwise reject it and try an evidence-supported sibling branch.",
            "5. Re-check symptom selection after every new tool observation. You may replace the active symptom when new observations support a better one.",
            "   Apply the explicit symptom precedence rules before loading another atom or producing the final diagnosis.",
            "6. Before finalizing under an active symptom, enforce this hard gate: the rank-1 root_cause must be supported by a loaded or currently reachable atom branch in the active symptom DAG.",
            "   If the proposed root_cause is outside the active DAG, do not finalize. Call SelectSymptom for the better-supported symptom first, then continue through that DAG.",
            "   Only produce a DAG-external final diagnosis if no listed symptom can cover the evidence, and explicitly explain why the active DAG and symptom catalog are inapplicable.",
            "7. Continue free-form ReAct only when no symptom matches, no available atom is useful, or the loaded skill requires additional free-form investigation.",
            "",
            "Do not select a symptom merely to use the framework. The selected symptom must be supported by actual observations.",
            "",
            "### Worked Navigation Example",
            "Hypothetical observation: a pod is CrashLoopBackOff and repeatedly restarts.",
            "Next response:",
            "Thought: The observed CrashLoopBackOff directly matches the pod crash/restart symptom, so I should enter its skill DAG.",
            "Action: SelectSymptom",
            f'Action Input: {json.dumps({"symptom_id": example_symptom}, ensure_ascii=False)}',
            "",
            f"After SelectSymptom exposes {example_atom}, the next response is:",
            "Thought: I should load the entry atom before choosing the concrete diagnostic tool.",
            "Action: LoadAtom",
            f'Action Input: {json.dumps({"atom_id": example_atom}, ensure_ascii=False)}',
            "",
            "LoadAtom returns the skill card. If its core_action is GetResources(...), the following response executes it:",
            "Thought: I will now apply the loaded atom's core action using the namespace from the case.",
            "Action: GetResources",
            f'Action Input: {json.dumps({"resource_type": "pods", "namespace": example_namespace, "output_wide": True}, ensure_ascii=False)}',
            "",
            "The sequence is therefore: observed symptom → SelectSymptom → LoadAtom → ordinary diagnostic tool.",
        ]
        if {"oom_or_memory_exhaustion", "pod_crash_or_restart"} <= available_symptoms:
            lines.extend(
                [
                    "",
                    "### Worked Symptom Upgrade Example",
                    "If CrashLoopBackOff initially led to pod_crash_or_restart, but DescribeResource later reveals OOMKilled or exit code 137, do not remain in the broad crash DAG and do not finalize oom_killed immediately.",
                    "The next response should upgrade the active symptom:",
                    "Thought: OOMKilled/137 is a more specific memory-exhaustion mechanism than the generic crash symptom, so I must switch DAGs before attributing the root cause.",
                    "Action: SelectSymptom",
                    'Action Input: {"symptom_id": "oom_or_memory_exhaustion"}',
                    "Then load the OOM frontier atom and distinguish resource configuration from code-level memory behavior.",
                    "",
                    "If an OOM confirmation branch lacks its expected evidence, reject it and inspect a relevant sibling branch.",
                ]
            )
        if state.current_step == 4:
            lines.extend(
                [
                    "",
                    "CURRENT STEP REQUIREMENT: This is the first decision after baseline. Perform the symptom comparison now; select a supported symptom before any ordinary tool call.",
                ]
            )
        elif state.active_symptom_id:
            frontier = self.symptom_registry.frontier(
                state.active_symptom_id, state.loaded_atom_ids
            )
            if frontier:
                last_step = state.history[-1] if state.history else None
                if last_step and last_step.action_name == "SelectSymptom":
                    lines.extend(
                        [
                            "",
                            "CURRENT STEP REQUIREMENT: SelectSymptom only activated the DAG and returned a frontier summary; it did not load the atom and did not produce diagnosis evidence.",
                            "Do not copy, expand, or invent the atom card and do not return an atom_id as the final answer. Call LoadAtom with the exact relevant frontier atom_id now.",
                        ]
                    )
                else:
                    last_step = state.history[-1] if state.history else None
                    lines.extend(
                        [
                            "",
                            "CURRENT STEP REMINDER: An active symptom has available atom skills. Prefer loading the relevant frontier atom before duplicating its investigation with ordinary tools.",
                        ]
                    )
                    if last_step and last_step.action_type == "tool":
                        lines.extend(
                            [
                                "A new tool observation was just returned. Before loading another atom or finalizing, compare it against the symptom catalog and explicit precedence rules.",
                                "If it reveals a more specific higher-priority symptom, call SelectSymptom now; do not wait for the current DAG to become empty.",
                                "If the current branch's evidence is unsatisfactory, load an untested sibling atom before concluding — the true root cause often lies in an unexplored branch.",
                            ]
                        )
            else:
                lines.extend(
                    [
                        "",
                        "CURRENT STEP REQUIREMENT: The active DAG has no remaining atoms. Before free-form ReAct or finalization, compare all collected evidence against the catalog and select any newly supported higher-priority symptom.",
                    ]
                )
        else:
            lines.extend(
                [
                    "",
                    "CURRENT STEP REMINDER: No symptom is active. Check whether the newest observation now supports one before continuing free-form ReAct.",
                ]
            )
        return "\n".join(lines)
