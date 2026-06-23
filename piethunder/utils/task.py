from dataclasses import dataclass
from typing import Literal


@dataclass
class Task:
    name: str
    level: Literal["token", "char"] = "token"
    decoder: Literal["linear", "attentional", "crf"] = "linear"
    context: Literal["none", "word", "sentence", "both"] = "sentence"
    layer: int = -1
    target: bool = True

    def __getitem__(self, key):
        """Allow dict-style access (e.g. ``task['level']``) on top of attribute
        access, so model code can treat tasks uniformly as mappings."""
        return getattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)
    # bos: bool = True
    # eos: bool = True
    # lower: bool = True
    # patience: int = None
    # threshold: float = None
    # evaluation: str = "accuracy"
    # ... other taskscheduler options
