from dataclasses import dataclass, asdict, fields
from typing import Literal


@dataclass
class Task:
    name: str
    level: Literal["token", "char"] = "token"
    decoder: Literal["linear", "attentional", "crf", "masked"] = "linear"
    context: Literal["none", "word", "sentence", "both"] = "sentence"
    layer: int = -1
    target: bool = True
    # Per-task LabelEncoder options. <bos>/<eos> are required by the char-level
    # attentional decoder (lemma) and rejected for token-level tasks. <mask> is
    # required by the char-level masked (non-autoregressive) decoder.
    lower: bool = False
    eos: bool = False
    bos: bool = False
    mask: bool = False
    # MaskedCharacterDecoder hyperparameters (only used when decoder="masked")
    max_lemma_len: int = 20
    mask_decoder_num_layers: int = 2
    mask_decoder_num_heads: int = 4
    mask_ratio: float = 0.3
    full_mask_probability: float = 0.2
    n_refinement_steps: int = 3
    label_smoothing: float = 0.1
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
