from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import yaml

from prompts.RCA_candidate import build_expected_output
from runtime.agent_runtime import LightweightSymptomRuntime
from runtime.output_parser import OutputParser
from runtime.prompt_builder import PromptBuilder
from runtime.state import init_case_state
from runtime.symptom_dag import ATOM_KEYS, DAG_KEYS, NODE_KEYS, SymptomDagRegistry


ROOT = Path(__file__).resolve().parents[1]
DAG_DIR = ROOT / "atom_cards/boutique/symptom_dags"
ATOM_DIR = ROOT / "atom_cards/boutique/atoms"


class FakeModelRunner:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return {
            "text": self.outputs.pop(0),
            "latency": 0.01,
            "input_tokens": 10,
            "output_tokens": 5,
        }


class FakeToolExecutor:
    def __init__(self, fail_action=None):
        self.calls = []
        self.fail_action = fail_action

    def execute(self, action_name, action_input):
        self.calls.append((action_name, dict(action_input)))
        if action_name == self.fail_action:
            return {
                "success": False,
                "observation": None,
                "error": f"simulated {action_name} failure",
                "latency": 0.01,
            }
        return {
            "success": True,
            "observation": f"{action_name} observation",
            "error": None,
            "latency": 0.01,
        }


class MemoryLogger:
    def __init__(self):
        self.snapshots = []

    def save_case_state(self, state):
        self.snapshots.append(state.to_dict())
        return "memory://trace"


def action(name, payload):
    return (
        f"Thought: choose {name}\n"
        f"Action: {name}\n"
        f"Action Input: {json.dumps(payload)}"
    )


class RegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = SymptomDagRegistry.load(DAG_DIR)

    def test_all_migrated_data_loads(self):
        self.assertEqual(len(self.registry.dags), 12)
        self.assertEqual(len(self.registry.skills), 77)

    def test_yaml_contains_only_minimal_fields(self):
        for path in DAG_DIR.glob("*.yaml"):
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertEqual(set(raw), DAG_KEYS, path)
            for node in raw["nodes"].values():
                self.assertEqual(set(node), NODE_KEYS, path)
        for path in ATOM_DIR.glob("*.yaml"):
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertEqual(set(raw), ATOM_KEYS, path)

    def test_frontier_advances_only_by_loaded_graph_nodes(self):
        symptom = "image_pull_startup_failure"
        first = self.registry.frontier(symptom, [])
        self.assertEqual([item.atom_id for item in first], ["startup.locate_failing_startup_pod"])
        second = self.registry.frontier(symptom, [first[0].atom_id])
        self.assertEqual([item.atom_id for item in second], ["startup.classify_image_pull_failure"])
        third = self.registry.frontier(
            symptom, [first[0].atom_id, second[0].atom_id]
        )
        self.assertEqual(
            {item.atom_id for item in third},
            {
                "startup.confirm_registry_dns_failure",
                "startup.confirm_incorrect_image_reference",
                "startup.confirm_missing_image_pull_secret",
            },
        )

    def test_scheduling_placement_uses_narrow_second_stage(self):
        symptom = "pending_or_unschedulable_pod"
        after_pending_classifier = self.registry.frontier(
            symptom,
            [
                "shared.locate_pending_workload_context",
                "shared.classify_pending_blocker",
            ],
        )
        ids = {item.atom_id for item in after_pending_classifier}
        self.assertIn("shared.inspect_node_placement_constraints", ids)
        self.assertNotIn("scheduling.confirm_node_cordon_status", ids)
        self.assertNotIn("scheduling.confirm_taint_toleration_mismatch", ids)

        after_placement = self.registry.frontier(
            symptom,
            [
                "shared.locate_pending_workload_context",
                "shared.classify_pending_blocker",
                "shared.inspect_node_placement_constraints",
            ],
        )
        placement_ids = {item.atom_id for item in after_placement}
        self.assertTrue(
            {
                "scheduling.confirm_node_selector_mismatch",
                "scheduling.confirm_node_affinity_mismatch",
                "scheduling.confirm_node_cordon_status",
                "scheduling.confirm_taint_toleration_mismatch",
            }.issubset(placement_ids)
        )

    def test_scheduling_atoms_expose_cordon_and_storage_boundaries(self):
        cordon = self.registry.skill("scheduling.confirm_node_cordon_status")
        taint = self.registry.skill(
            "scheduling.confirm_taint_toleration_mismatch"
        )
        capacity = self.registry.skill(
            "scheduling.confirm_pod_resource_capacity_mismatch"
        )
        storage_class = self.registry.skill(
            "scheduling.confirm_pvc_storage_class_mismatch"
        )
        occupied = self.registry.skill("scheduling.confirm_pv_binding_occupied")

        self.assertIn("spec.unschedulable=true", cordon.intent)
        self.assertIn("non-cordon taint", taint.intent)
        self.assertIn("every node that is otherwise eligible", capacity.intent)
        self.assertIn("no storage class", occupied.intent)
        self.assertIn("not enough", storage_class.intent.replace("is not enough", "not enough"))

    def test_loader_rejects_cycles(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            atoms = root / "atoms"
            dags = root / "dags"
            atoms.mkdir()
            dags.mkdir()
            for atom_id in ("a", "b"):
                (atoms / f"{atom_id}.yaml").write_text(
                    yaml.safe_dump(
                        {
                            "atom_id": atom_id,
                            "name": atom_id,
                            "intent": atom_id,
                            "core_action": "Tool()",
                            "optional_actions": [],
                            "expected_evidence": [],
                        },
                        sort_keys=False,
                    ),
                    encoding="utf-8",
                )
            (dags / "cycle.yaml").write_text(
                yaml.safe_dump(
                    {
                        "system": "boutique",
                        "symptom_id": "cycle",
                        "name": "cycle",
                        "description": "cycle",
                        "surface_signals": [],
                        "entry_atoms": ["a"],
                        "nodes": {
                            "a": {"atom_file": "../atoms/a.yaml", "next": ["b"]},
                            "b": {"atom_file": "../atoms/b.yaml", "next": ["a"]},
                        },
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Cycle detected"):
                SymptomDagRegistry.load(dags)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.registry = SymptomDagRegistry.load(DAG_DIR)

    def make_runtime(self, outputs, fail_action=None):
        model = FakeModelRunner(outputs)
        tools = FakeToolExecutor(fail_action=fail_action)
        logger = MemoryLogger()
        builder = PromptBuilder(
            tools_description="- Tool: DummyTool\n  Parameters: {}",
            symptom_registry=self.registry,
            backstory_prompt="Diagnose from observations.",
            expected_output="Return strict JSON.",
        )
        runtime = LightweightSymptomRuntime(
            prompt_builder=builder,
            model_runner=model,
            output_parser=OutputParser(),
            tool_executor=tools,
            trace_logger=logger,
            symptom_registry=self.registry,
        )
        return runtime, model, tools, logger

    def make_state(self, max_steps=12):
        return init_case_state(
            case_id="case-1",
            system_name="boutique",
            question="Diagnose this incident.",
            max_steps=max_steps,
            metadata={
                "namespace": "boutique",
                "fault_category": "TOP_SECRET_CATEGORY",
            },
        )

    def test_end_to_end_agent_controlled_navigation(self):
        outputs = [
            action("SelectSymptom", {"symptom_id": "image_pull_startup_failure"}),
            action("LoadAtom", {"atom_id": "startup.locate_failing_startup_pod"}),
            action("DummyTool", {}),
            action("SelectSymptom", {"symptom_id": "pod_crash_or_restart"}),
            action("LoadAtom", {"atom_id": "shared.locate_crashing_workload"}),
            json.dumps({"key_evidence_summary": "done", "top_3_predictions": []}),
        ]
        runtime, model, tools, _ = self.make_runtime(outputs)
        state = runtime.run_case(self.make_state())

        self.assertTrue(state.finished)
        self.assertEqual(state.current_step, 10)
        self.assertEqual(len(model.prompts), 6)
        self.assertEqual(len(tools.calls), 5)  # four baseline + one ordinary tool
        self.assertEqual(state.active_symptom_id, "pod_crash_or_restart")
        self.assertEqual(
            state.loaded_atom_ids,
            ["startup.locate_failing_startup_pod", "shared.locate_crashing_workload"],
        )
        self.assertIn("### IMPORTANT: Initial Symptom Review", model.prompts[0])
        self.assertNotIn("### IMPORTANT: Initial Symptom Review", model.prompts[1])
        self.assertIn("## Navigation Decision — Apply This Before Every Action", model.prompts[0])
        self.assertIn(
            "observed symptom → SelectSymptom → LoadAtom → ordinary diagnostic tool",
            model.prompts[0],
        )
        self.assertIn(
            "Reuse the existing observation when it is still sufficient",
            model.prompts[0],
        )
        self.assertIn(
            "oom_or_memory_exhaustion > pod_crash_or_restart",
            model.prompts[0],
        )
        self.assertIn(
            "OOMKilled/137 proves the termination mechanism, not the underlying root cause",
            model.prompts[0],
        )
        self.assertIn(
            "LoadAtom means \"load guidance for testing this hypothesis\"",
            model.prompts[0],
        )
        self.assertIn(
            "A terminal atom ends only its graph branch",
            model.prompts[0],
        )
        self.assertIn(
            "Loading a confirmation atom does not mean its hypothesis is true",
            model.prompts[0],
        )
        self.assertIn(
            "sustained application request errors > concurrent secondary performance degradation",
            model.prompts[0],
        )
        self.assertIn(
            "One or two isolated HTTP errors are not sufficient",
            model.prompts[0],
        )
        self.assertIn(
            "dominant metric anomaly > smaller concurrent metric fluctuations",
            model.prompts[0],
        )
        self.assertIn(
            "Compare absolute magnitude, normal baseline, duration",
            model.prompts[0],
        )
        self.assertIn(
            "strong CPU utilization increase plus cpu_cfs throttling > latency-only performance routing",
            model.prompts[0],
        )
        self.assertIn(
            "Require both signals",
            model.prompts[0],
        )
        self.assertNotIn("active busy-spin/busy-wait evidence", model.prompts[0])
        self.assertNotIn("primary defective source operation", model.prompts[0])
        self.assertIn("CURRENT STEP REQUIREMENT", model.prompts[0])
        self.assertIn("CURRENT STEP REQUIREMENT", model.prompts[1])
        self.assertNotIn("TOP_SECRET_CATEGORY", model.prompts[0])

        loaded_payload = json.loads(state.history[5].observation)
        self.assertEqual(set(loaded_payload), ATOM_KEYS)
        self.assertIn(loaded_payload["core_action"], model.prompts[2])
        serialized = state.to_dict()
        self.assertEqual(
            list(serialized).index("agent_answer"),
            list(serialized).index("metadata") + 1,
        )
        self.assertEqual(
            list(serialized).index("ground_truth"),
            list(serialized).index("agent_answer") + 1,
        )
        self.assertIsInstance(serialized["agent_answer"], dict)
        self.assertEqual(serialized["agent_answer"]["key_evidence_summary"], "done")

    def test_baseline_order_and_failure_are_preserved(self):
        runtime, model, tools, _ = self.make_runtime(
            [json.dumps({"key_evidence_summary": "done", "top_3_predictions": []})],
            fail_action="GetAlerts",
        )
        state = runtime.run_case(self.make_state(max_steps=5))
        self.assertEqual(
            [name for name, _ in tools.calls[:4]],
            ["GetResources", "GetResources", "GetResources", "GetAlerts"],
        )
        self.assertIn("simulated GetAlerts failure", state.history[3].error)
        self.assertEqual(len(model.prompts), 1)

    def test_invalid_and_duplicate_atom_selection_do_not_advance(self):
        runtime, _, _, _ = self.make_runtime([])
        state = self.make_state()
        _, error = runtime._execute_internal(
            "SelectSymptom", {"symptom_id": "image_pull_startup_failure"}, state
        )
        self.assertIsNone(error)
        _, error = runtime._execute_internal(
            "LoadAtom", {"atom_id": "startup.classify_image_pull_failure"}, state
        )
        self.assertIn("current frontier", error)
        self.assertEqual(state.loaded_atom_ids, [])
        _, error = runtime._execute_internal(
            "LoadAtom", {"atom_id": "startup.locate_failing_startup_pod"}, state
        )
        self.assertIsNone(error)
        _, error = runtime._execute_internal(
            "LoadAtom", {"atom_id": "startup.locate_failing_startup_pod"}, state
        )
        self.assertIn("already been loaded", error)

    def test_symptom_selection_is_exact_and_replaces_active_symptom(self):
        runtime, _, _, _ = self.make_runtime([])
        state = self.make_state()
        _, error = runtime._execute_internal(
            "SelectSymptom", {"symptom_id": "image pull"}, state
        )
        self.assertIsNotNone(error)
        self.assertIsNone(state.active_symptom_id)
        runtime._execute_internal(
            "SelectSymptom", {"symptom_id": "image_pull_startup_failure"}, state
        )
        runtime._execute_internal(
            "SelectSymptom", {"symptom_id": "pod_crash_or_restart"}, state
        )
        self.assertEqual(state.active_symptom_id, "pod_crash_or_restart")

    def test_train_ticket_is_supported(self):
        state = init_case_state(
            case_id="train",
            system_name="trainticket",
            question="diagnose",
            max_steps=20,
        )
        self.assertEqual(state.system_name, "trainticket")

    def test_agent_visible_ontology_is_category_invariant(self):
        startup = build_expected_output("boutique", fault_category="startup")
        code = build_expected_output("boutique", fault_category="codedefect")
        self.assertEqual(startup, code)
        self.assertIn("Application_Code_Defect", startup)

    def test_markdown_bold_action_labels_are_parsed(self):
        parsed = OutputParser().parse(
            '**Action:** LoadAtom\n'
            '**Action Input:** {"atom_id": "shared.locate_request_failure_owner"}'
        )
        self.assertEqual(parsed["type"], "tool")
        self.assertEqual(parsed["action_name"], "LoadAtom")
        self.assertEqual(
            parsed["action_input"],
            {"atom_id": "shared.locate_request_failure_owner"},
        )

    def test_action_stuck_to_end_of_thought_is_parsed(self):
        parsed = OutputParser().parse(
            'Thought: The next atom should guide source inspection.'
            'Action: LoadAtom\n'
            'Action Input: {"atom_id": "shared.triage_request_source"}'
        )
        self.assertEqual(parsed["type"], "tool")
        self.assertEqual(parsed["action_name"], "LoadAtom")
        self.assertEqual(
            parsed["action_input"],
            {"atom_id": "shared.triage_request_source"},
        )
        self.assertEqual(
            parsed["thought"],
            "The next atom should guide source inspection.",
        )

    def test_atom_json_is_not_accepted_as_final_diagnosis(self):
        parsed = OutputParser().parse(
            json.dumps({"atom_id": "shared.locate_request_failure_owner"})
        )
        self.assertEqual(parsed["type"], "invalid")
        self.assertIn("not a final diagnosis", parsed["error"])

    def test_post_selection_prompt_requires_loading_real_atom(self):
        runtime, model, _, _ = self.make_runtime(
            [
                action(
                    "SelectSymptom",
                    {"symptom_id": "application_request_or_response_failure"},
                ),
                action(
                    "LoadAtom",
                    {"atom_id": "shared.locate_request_failure_owner"},
                ),
                json.dumps(
                    {"key_evidence_summary": "done", "top_3_predictions": []}
                ),
            ]
        )
        runtime.run_case(self.make_state(max_steps=7))
        self.assertIn(
            "SelectSymptom only activated the DAG",
            model.prompts[1],
        )
        self.assertIn(
            "Call LoadAtom with the exact relevant frontier atom_id now",
            model.prompts[1],
        )

    def test_new_tool_observation_prompts_symptom_precedence_recheck(self):
        runtime, model, _, _ = self.make_runtime(
            [
                action("SelectSymptom", {"symptom_id": "pod_crash_or_restart"}),
                action("LoadAtom", {"atom_id": "shared.locate_crashing_workload"}),
                action("LoadAtom", {"atom_id": "shared.inspect_crash_evidence"}),
                action("DummyTool", {}),
                action(
                    "SelectSymptom",
                    {"symptom_id": "oom_or_memory_exhaustion"},
                ),
                json.dumps(
                    {"key_evidence_summary": "done", "top_3_predictions": []}
                ),
            ]
        )
        runtime.run_case(self.make_state(max_steps=10))
        prompt_after_tool = model.prompts[4]
        self.assertIn(
            "A new tool observation was just returned",
            prompt_after_tool,
        )
        self.assertIn(
            "do not wait for the current DAG to become empty",
            prompt_after_tool,
        )

    def test_loading_one_terminal_child_keeps_competing_sibling_available(self):
        symptom = "oom_or_memory_exhaustion"
        loaded = [
            "shared.locate_oom_affected_workload",
            "shared.inspect_memory_exhaustion_mechanism",
            "shared.evaluate_oom_resource_configuration",
            "shared.confirm_oom_limit_misconfiguration",
        ]
        frontier = self.registry.frontier(symptom, loaded)
        self.assertIn(
            "codedefect.confirm_memory_leak_code",
            {skill.atom_id for skill in frontier},
        )

    def test_file_io_code_atoms_follow_benchmark_mechanisms(self):
        cpu_context = self.registry.skill("shared.inspect_cpu_service_context")
        self.assertIn("proves quota pressure only", cpu_context.intent)
        self.assertIn("Continue to source triage", cpu_context.intent)

        oom_frontier = self.registry.frontier(
            "oom_or_memory_exhaustion",
            [
                "shared.locate_oom_affected_workload",
                "shared.inspect_memory_exhaustion_mechanism",
                "shared.evaluate_oom_resource_configuration",
            ],
        )
        self.assertIn(
            "codedefect.confirm_excessive_file_reads_code",
            {skill.atom_id for skill in oom_frontier},
        )
        oom_evaluator = self.registry.skill(
            "shared.evaluate_oom_resource_configuration"
        )
        oom_limit = self.registry.skill(
            "shared.confirm_oom_limit_misconfiguration"
        )
        memory_leak = self.registry.skill("codedefect.confirm_memory_leak_code")
        file_reads = self.registry.skill(
            "codedefect.confirm_excessive_file_reads_code"
        )
        self.assertIn("distinct competing source-code hypotheses", oom_evaluator.intent)
        self.assertIn("reject this branch", oom_limit.intent)
        self.assertIn("only a few MiB", oom_limit.intent)
        self.assertIn("128Mi is not sufficient", oom_limit.intent)
        self.assertIn("Repeated or unbounded file reads are a distinct", memory_leak.intent)
        self.assertIn("distinct from code_memory_leak", file_reads.intent)

        cpu_frontier = self.registry.frontier(
            "service_cpu_or_resource_saturation",
            [
                "shared.locate_service_cpu_scope",
                "shared.inspect_cpu_service_context",
                "shared.triage_performance_source",
            ],
        )
        self.assertNotIn(
            "codedefect.confirm_excessive_file_writes_code",
            {skill.atom_id for skill in cpu_frontier},
        )

        latency_frontier = self.registry.frontier(
            "service_latency_or_io_degradation",
            [
                "shared.locate_service_latency_io_scope",
                "shared.inspect_latency_io_service_context",
                "shared.triage_performance_source",
            ],
        )
        latency_ids = {skill.atom_id for skill in latency_frontier}
        self.assertNotIn("codedefect.confirm_excessive_file_reads_code", latency_ids)
        self.assertIn("codedefect.confirm_busy_loop_code", latency_ids)
        self.assertIn("codedefect.confirm_excessive_file_writes_code", latency_ids)

    def test_request_code_confirmation_atoms_have_disjoint_semantics(self):
        missing = self.registry.skill("codedefect.confirm_missing_parameter_code")
        wrong_argument = self.registry.skill(
            "codedefect.confirm_wrong_argument_order_code"
        )
        wrong_return = self.registry.skill("codedefect.confirm_wrong_return_code")

        self.assertIn("overwritten with an empty string", missing.intent)
        self.assertIn("two or more existing meaningful values", wrong_argument.intent)
        self.assertIn("valid inputs reach the function", wrong_return.intent)
        self.assertNotIn(
            "missing_parameter_pattern_observed",
            wrong_return.expected_evidence,
        )


if __name__ == "__main__":
    unittest.main()
