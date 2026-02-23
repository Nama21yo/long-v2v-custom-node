import uuid
from dataclasses import dataclass
from typing import Dict, Any


class _PromptQueue:
    def __init__(self):
        self.currently_running: Dict[str, Any] = {}

    def put(self, item):
        self.currently_running["current"] = item


@dataclass
class _PromptServer:
    prompt_queue: _PromptQueue
    number: int = 0


class PromptServer:
    instance = _PromptServer(prompt_queue=_PromptQueue())
