from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


SUPPORTED_SYSTEMS = {"boutique", "trainticket"}


@dataclass
class StepRecord:
    step_id: int
    prompt: str
    raw_model_output: str
    thought: Optional[str] = None
    action_type: Optional[str] = None  # tool | internal | finish | invalid
    action_name: Optional[str] = None
    action_input: Optional[Dict[str, Any]] = None
    final_answer: Optional[str] = None
    observation: Optional[str] = None
    error: Optional[str] = None
    model_latency: Optional[float] = None
    tool_latency: Optional[float] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CaseState:
    case_id: str
    system_name: str
    question: str
    case_path: Optional[str] = None
    max_steps: int = 20
    current_step: int = 0
    finished: bool = False
    final_answer: Optional[str] = None
    stop_reason: Optional[str] = None
    ground_truth: Optional[Dict[str, Any]] = None
    history: List[StepRecord] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # The only symptom-DAG navigation state. There is deliberately no
    # EvidenceState, evidence extraction, slot state, or automatic matcher.
    active_symptom_id: Optional[str] = None
    loaded_atom_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        agent_answer: Any = self.final_answer
        if isinstance(self.final_answer, str):
            try:
                agent_answer = json.loads(self.final_answer)
            except json.JSONDecodeError:
                agent_answer = self.final_answer

        return {
            "case_id": self.case_id,
            "system_name": self.system_name,
            "question": self.question,
            "case_path": self.case_path,
            "metadata": self.metadata,
            # Human-friendly copy placed near the top of the trace. Keep the
            # original final_answer below for evaluator compatibility.
            "agent_answer": agent_answer,
            # Keep the benchmark answer immediately beside the agent answer so
            # a trace can be reviewed without searching through the file.
            "ground_truth": self.ground_truth,
            "max_steps": self.max_steps,
            "current_step": self.current_step,
            "finished": self.finished,
            "final_answer": self.final_answer,
            "stop_reason": self.stop_reason,
            "active_symptom_id": self.active_symptom_id,
            "loaded_atom_ids": list(self.loaded_atom_ids),
            "steps": [step.to_dict() for step in self.history],
        }


def init_case_state(
    case_id: str,
    system_name: str,
    question: str,
    case_path: Optional[str] = None,
    max_steps: int = 20,
    ground_truth: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> CaseState:
    if system_name not in SUPPORTED_SYSTEMS:
        raise ValueError(
            "cloudops_agent_v2_symptom supports system_name in "
            f"{sorted(SUPPORTED_SYSTEMS)}."
        )
    if max_steps <= 4:
        raise ValueError("max_steps must be greater than 4 because baseline uses four steps.")
    return CaseState(
        case_id=case_id,
        system_name=system_name,
        question=question,
        case_path=case_path,
        max_steps=max_steps,
        ground_truth=ground_truth,
        metadata=metadata or {},
    )
