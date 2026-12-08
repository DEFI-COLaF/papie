from dataclasses import dataclass, asdict, fields
from typing import Literal, Optional


@dataclass
class Task:
    name: str
    level: Literal["token", "char"] = "token"
    decoder: Literal["linear", "attentional", "advanced_attentional", "crf",
                     "masked", "levenshtein", "t5"] = "linear"
    context: Literal["none", "word", "sentence", "both"] = "sentence"
    layer: int = -1
    target: bool = True
    # Per-task LabelEncoder options. <bos>/<eos> are required by the char-level
    # attentional decoder (lemma) and rejected for token-level tasks. <mask> is
    # required by the char-level masked (non-autoregressive) decoder.
    lower: bool = False
    # Unicode normalization of this task's labels (mirrors the word/char input
    # encoders' options on MultiLabelEncoder). utfnorm applies
    # unicodedata.normalize(utfnorm_type, ...); drop_diacritics strips combining
    # marks. Forwarded to the per-task LabelEncoder via Task.items().
    utfnorm: bool = False
    utfnorm_type: str = "NFKD"
    drop_diacritics: bool = False
    eos: bool = False
    bos: bool = False
    mask: bool = False
    # 'char' (one symbol per character, vocab fit from data) or 'byte' (UTF-8
    # bytes, fixed 256-symbol vocab, no <unk>). Only valid for level='char'.
    encoding: Literal["char", "byte"] = "char"
    # MaskedCharacterDecoder hyperparameters (only used when decoder="masked")
    # masked decoder: number of output slots. Attentional decoders: the longest lemma the greedy decoder may write
    # (symbols, so BYTES with encoding='byte': a Greek letter costs 2, and 1.6 % of Greek lemmas exceed 20 bytes);
    # a lemma that needs more is cut, which silently lowers accuracy. Exported in config.json; Annotator.set_max_lemma_len overrides.
    max_lemma_len: int = 20
    # attentional decoders: beam width at inference. DEFAULT 1 = greedy `predict_max`; beam search is strictly opt-in
    # (`beam_size: K` > 1). And the length-normalisation exponent
    # of the final ranking (score / len**alpha; 0 = raw log-prob). Only affects prediction, not training.
    beam_size: int = 1
    beam_length_penalty: float = 0.0
    mask_decoder_num_layers: int = 2
    mask_decoder_num_heads: int = 4
    mask_ratio: float = 0.3
    full_mask_probability: float = 0.5
    full_mask_start: float = 0.0
    n_refinement_steps: int = 3
    label_smoothing: float = 0.1
    pad_loss_weight: float = 0.1
    # source-conditioned length head + masking/length curriculum
    use_length_head: bool = True
    length_max_off: int = 10
    length_weight: float = 1.0
    length_weight_end: float = 0.3
    curriculum: bool = True
    curriculum_max_epochs: Optional[int] = None
    # source-copy initialization (Levenshtein-style) + length-beam reranking
    copy_init: bool = False
    copy_init_prob: float = 0.5
    length_beam: int = 1
    # LevenshteinDecoder hyperparameters (only used when decoder="levenshtein")
    max_insert_len: int = 3
    action_weight: float = 1.0
    replace_weight: float = 0.7
    insert_weight: float = 0.5
    # T5LemmaDecoder (only used when decoder="t5"); label_smoothing is shared with the masked decoder
    t5_d_model: int = 128
    t5_d_kv: int = 32
    t5_d_ff: int = 512
    t5_num_layers: int = 3
    t5_num_heads: int = 4
    t5_dropout: float = 0.1
    t5_max_len: int = 40
    t5_checkpoint: Optional[str] = None   # decoder pretrained by infilling (decoder.pt)
    # AdvancedAttentionalDecoder (only used when decoder="advanced_attentional")
    use_copy: bool = True
    source_init: bool = True
    scheduled_sampling: float = 0.0
    scheduled_sampling_start: float = 0.0
    scheduled_sampling_end: Optional[float] = None
    scheduled_sampling_max_epochs: Optional[int] = None
    # LinearDecoder (token-level) head: hidden_size>0 inserts one hidden layer
    # (Linear -> GELU -> Dropout) before the output projection (a 2-layer head).
    hidden_size: int = 0
    head_dropout: float = 0.0
    # token-level linear heads: names of OTHER token tasks whose (detached) softmax distribution is
    # concatenated to this head's input, e.g. Case with inputs_from: [pos]. Needs those heads in `tasks`.
    inputs_from: tuple = ()
    # token-level linear heads: also feed the context-free per-word char-BiRNN vector (the embedding, i.e. the
    # layer below the sentence encoder) next to the sentence-encoder output
    with_embedding: bool = False
    # keep this task's decoder frozen (and in eval mode): e.g. a POS head warm-started from a joint model
    frozen: bool = False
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
