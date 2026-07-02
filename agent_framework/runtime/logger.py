from __future__ import annotations

import json
from pathlib import Path

from .state import CaseState


class TraceLogger:
    def __init__(self, trace_dir: str):
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)

    def get_trace_path(self, state: CaseState) -> Path:
        return self.trace_dir / f"{state.case_id}.json"

    def save_case_state(self, state: CaseState) -> str:
        path = self.get_trace_path(state)
        path.write_text(
            json.dumps(state.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return str(path)
