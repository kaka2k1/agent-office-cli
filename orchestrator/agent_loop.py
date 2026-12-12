"""Shared core of the tool-calling agent loops (IoT agent in iot_agent.py; ToolLoop in code_agent.py, used by the coding,
dynamic sub-agent and UAV planners). One implementation of the pieces every loop needs, so a fix lands everywhere:

* strip_think / args_dict        - normalise a model reply (hidden <think> blocks, JSON-string arguments)
* NoCallPolicy                   - what to do when a turn has no tool call: an EMPTY reply is never put into the history
                                   (a model that sees its own empty turns keeps producing them) and the turn is resampled
                                   hotter; a text-only reply is kept and answered with one nudge; give up after `limit`.
* temperature(base, *boosts)     - one place that caps the sampling temperature
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

TEMP_CAP = 0.9


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def args_dict(value) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def temperature(base: float, *boosts: float) -> float:
    return min(TEMP_CAP, float(base) + max([0.0, *boosts]))


@dataclass
class NoCallPolicy:
    nudge_text: str = "Hãy gọi một công cụ (function call) hoặc finish(...). Không trả lời bằng văn bản thường."
    empty_nudge: str = "Hãy gọi công cụ tiếp theo (function call) hoặc finish(...)."
    limit: int = 2
    step: float = 0.35
    nudges: int = 0
    boost: float = 0.0
    history: list = field(default_factory=list)

    def on_calls(self) -> None:
        """A turn produced tool calls: reset."""
        self.nudges, self.boost = 0, 0.0

    def on_no_calls(self, messages: list[dict], content: str) -> bool:
        """Mutates `messages` for the retry. Returns False when the loop should stop (limit exceeded)."""
        self.nudges += 1
        if self.nudges > self.limit:
            return False
        if not (content or "").strip():
            self.boost = self.step * self.nudges
            self.history.append("empty")
            if not (messages and messages[-1].get("role") == "user"
                    and str(messages[-1].get("content", "")) in (self.empty_nudge, self.nudge_text)):
                messages.append({"role": "user", "content": self.empty_nudge})
            return True
        self.history.append("text")
        messages.append({"role": "assistant", "content": content})
        messages.append({"role": "user", "content": self.nudge_text})
        return True
