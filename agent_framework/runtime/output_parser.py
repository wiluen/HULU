from __future__ import annotations

import json
import re
from typing import Any, Dict


class OutputParser:
    """Parse exactly one ReAct action or one final JSON object."""

    MARKDOWN_LABEL_COLON_INSIDE = re.compile(
        r"^\s*\*\*(Thought|Action|Action Input)\s*:\s*\*\*\s*",
        re.IGNORECASE | re.MULTILINE,
    )
    MARKDOWN_LABEL_COLON_OUTSIDE = re.compile(
        r"^\s*\*\*(Thought|Action|Action Input)\s*\*\*\s*:\s*",
        re.IGNORECASE | re.MULTILINE,
    )
    INLINE_ACTION_AFTER_SENTENCE = re.compile(
        r"(?<=[.!?])\s*(?=Action:\s*)",
        re.IGNORECASE,
    )
    THOUGHT = re.compile(r"^Thought:\s*(.*?)(?=^Action:)", re.IGNORECASE | re.MULTILINE | re.DOTALL)
    ACTION = re.compile(r"^Action:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
    ACTION_INPUT = re.compile(
        r"^Action Input:\s*(\{.*\})\s*$",
        re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.IGNORECASE | re.DOTALL)

    def parse(self, text: str) -> Dict[str, Any]:
        value = text if isinstance(text, str) else str(text)
        value = value.strip()
        # Models sometimes render protocol labels as Markdown, for example
        # "**Action:** LoadAtom". Normalize only those labels before parsing.
        value = self.MARKDOWN_LABEL_COLON_INSIDE.sub(
            lambda match: f"{match.group(1)}: ", value
        )
        value = self.MARKDOWN_LABEL_COLON_OUTSIDE.sub(
            lambda match: f"{match.group(1)}: ", value
        )
        # Some models omit the newline between the end of Thought and Action,
        # e.g. "...inspect source.Action: LoadAtom". Restore that protocol
        # boundary without changing ordinary prose.
        value = self.INLINE_ACTION_AFTER_SENTENCE.sub("\n", value)
        action_match = self.ACTION.search(value)
        if action_match:
            input_match = self.ACTION_INPUT.search(value)
            if not input_match:
                return self._invalid("Action Input must be a JSON object.")
            try:
                action_input = json.loads(input_match.group(1))
            except json.JSONDecodeError as exc:
                return self._invalid(f"Action Input JSON is invalid: {exc}")
            if not isinstance(action_input, dict):
                return self._invalid("Action Input must decode to an object.")
            thought_match = self.THOUGHT.search(value)
            return {
                "type": "tool",
                "thought": thought_match.group(1).strip() if thought_match else None,
                "action_name": action_match.group(1).strip(),
                "action_input": action_input,
                "final_answer": None,
                "error": None,
            }

        candidate = value
        fence_match = self.JSON_FENCE.search(value)
        if fence_match:
            candidate = fence_match.group(1)
        else:
            start, end = value.find("{"), value.rfind("}")
            if start >= 0 and end > start:
                candidate = value[start : end + 1]
        try:
            final_json = json.loads(candidate)
        except json.JSONDecodeError as exc:
            return self._invalid(f"Expected one Action block or final JSON: {exc}")
        if not isinstance(final_json, dict):
            return self._invalid("Final diagnosis must be a JSON object.")
        if not self._is_final_diagnosis(final_json):
            return self._invalid(
                "Final JSON must contain key_evidence_summary and "
                "top_3_predictions. An atom id, atom summary, or atom card is "
                "not a final diagnosis; use LoadAtom to retrieve the skill."
            )
        return {
            "type": "finish",
            "thought": None,
            "action_name": None,
            "action_input": None,
            "final_answer": json.dumps(final_json, ensure_ascii=False),
            "final_json": final_json,
            "error": None,
        }

    @staticmethod
    def _is_final_diagnosis(value: Dict[str, Any]) -> bool:
        if not isinstance(value.get("key_evidence_summary"), str):
            return False
        predictions = value.get("top_3_predictions")
        if not isinstance(predictions, list):
            return False
        required_prediction_keys = {
            "rank",
            "fault_taxonomy",
            "fault_object",
            "root_cause",
        }
        return all(
            isinstance(prediction, dict)
            and required_prediction_keys.issubset(prediction)
            for prediction in predictions
        )

    @staticmethod
    def _invalid(error: str) -> Dict[str, Any]:
        return {
            "type": "invalid",
            "thought": None,
            "action_name": None,
            "action_input": None,
            "final_answer": None,
            "error": error,
        }
