from dataclasses import dataclass, asdict, fields
from typing import Literal


@dataclass
class Task:
    name: str
    level: Literal["token", "char"] = "token"
    decoder: Literal["linear", "attentional", "crf"] = "linear"
    context: Literal["none", "word", "sentence", "both"] = "sentence"
    layer: int = -1
    target: bool = True
    # Per-task LabelEncoder options. <bos>/<eos> are required by the char-level
    # attentional decoder (lemma) and rejected for token-level tasks.
    lower: bool = False
    eos: bool = False
    bos: bool = False
    # patience: int = None
    # threshold: float = None
    # evaluation: str = "accuracy"
    # ... other taskscheduler options

    def __getitem__(self, key):
        """Allow dict-style access (e.g. ``task['level']``) on top of attribute
        access, so model code can treat tasks uniformly as mappings."""
        return getattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def keys(self):
        return [f.name for f in fields(self)]

    def items(self):
        """Dict-style items so MultiLabelEncoder.set_tasks can build a
        LabelEncoder from a Task (it filters to LabelEncoder.__init__ params)."""
        return asdict(self).items()
