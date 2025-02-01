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
    # bos: bool = True
    # eos: bool = True
    # lower: bool = True
    # patience: int = None
    # threshold: float = None
    # evaluation: str = "accuracy"
    # ... other taskscheduler options
