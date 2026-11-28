"""Soter-style byte-level T5 source encoder (student for embedding distillation).

soter-mini (HF ``Zual/soter-mini``) is a byte-level T5 that lemmatises one word at
a time from a prompt::

    "<form, letters space-separated> <sep> <left words> <tgt> form </tgt> <right words>"

``build_soter_prompt_ids`` builds those ids directly (no tokenizer at runtime) and
``SoterEmbedding`` encodes the per-word prompts with a (tiny) T5 encoder, exposing
the same contract as ``ByT5Embedding``: ``forward(raw_words, nwords) ->
(emb, outs, src_lengths)``.
"""

import unicodedata
import warnings

import torch
from torch import nn

from piethunder.utils import torch_utils

PAD_ID = 0
EOS_ID = 1
BYTE_OFFSET = 3
SPACE_ID = 32 + BYTE_OFFSET
SEP_ID, TGT_ID, ETGT_ID = 384, 385, 386  # <sep>, <tgt>, </tgt>
VOCAB_SIZE = 387
NORMALIZATIONS = ("NFC", "NFD", "NFKC", "NFKD")

_warned_truncation = False


def _bytes_ids(text):
    return [b + BYTE_OFFSET for b in text.encode("utf-8")]


def build_soter_prompt_ids(words, i, context_window=8, space_letters=True,
                           normalization="NFD", max_bytes=384, mask_target=False):
    """Build the prompt ids for word ``i`` of ``words``.

    Returns ``(ids, (start, end))`` where ``(start, end)`` is the byte span of the
    target form between ``<tgt>`` and ``</tgt>`` and ``ids`` ends with ``</s>``.

    With ``space_letters`` the layout is ``spaced_form <sep> left <tgt> form </tgt>
    right`` with single spaces between segments (so an empty left context yields a
    double space, as in the soter-mini ``build_input``). Without it the spelled
    prefix and its ``<sep>`` are dropped. If the prompt exceeds ``max_bytes`` the
    outermost context words are dropped (never cut mid-word).

    ``mask_target=True`` builds an *infilling* prompt: the target form is removed
    (``<tgt> </tgt>`` stays, with an empty span) and the spelled prefix is dropped
    (it would leak the answer).
    """
    global _warned_truncation
    if normalization not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {NORMALIZATIONS}")
    words = [unicodedata.normalize(normalization, w) for w in words]
    form = words[i]
    left = words[max(0, i - context_window):i]
    right = words[i + 1:i + 1 + context_window]

    def assemble(left, right):
        ids = []
        if space_letters and not mask_target:
            ids += _bytes_ids(" ".join(form)) + [SPACE_ID, SEP_ID, SPACE_ID]
        ids += _bytes_ids(" ".join(left)) + [SPACE_ID, TGT_ID, SPACE_ID]
        start = len(ids)
        if not mask_target:
            ids += _bytes_ids(form)
        end = len(ids)
        ids += [SPACE_ID, ETGT_ID, SPACE_ID] + _bytes_ids(" ".join(right)) + [EOS_ID]
        return ids, (start, end)

    ids, span = assemble(left, right)
    while len(ids) > max_bytes and (left or right):
        if len(left) >= len(right):
            left = left[1:]
        else:
            right = right[:-1]
        if not _warned_truncation:
            warnings.warn(f"Soter prompt exceeded {max_bytes} bytes; dropping outer context words.")
            _warned_truncation = True
        ids, span = assemble(left, right)
    return ids, span


class SoterEmbedding(nn.Module):
    """Byte-level T5 encoder over per-word soter prompts (drop-in for ``ByT5Embedding``).

    ``outs_scope='target'`` returns the states of the target-form bytes (compatible
    with the masked char decoder); ``'prompt'`` returns all prompt states (for a
    future T5 decoder). ``emb`` is a masked mean over the target-span states passed
    through Linear+LayerNorm.
    """

    def __init__(self, soter_model_name=None, t5_config=None, soter_init="scratch",
                 checkpoint=None, freeze=False, output_dim=400, dropout=0.0,
                 context_window=8, space_letters=True, normalization="NFD",
                 outs_scope="target", encode_chunk_size=256, max_bytes=384,
                 head_checkpoint=None):
        super().__init__()
        from transformers import T5Config, T5EncoderModel  # lazy

        if outs_scope not in ("target", "prompt"):
            raise ValueError("outs_scope must be 'target' or 'prompt'")
        if soter_init not in ("scratch", "pretrained", "checkpoint"):
            raise ValueError("soter_init must be scratch|pretrained|checkpoint")
        if soter_init == "pretrained" and normalization != "NFC":
            raise ValueError("Pretrained soter-mini weights require normalization='NFC'.")

        if soter_init == "pretrained":
            if not soter_model_name:
                raise ValueError("soter_init='pretrained' needs soter_model_name")
            enc = T5EncoderModel.from_pretrained(soter_model_name)
        else:
            cfg = T5Config(**{"vocab_size": VOCAB_SIZE, "d_model": 128, "d_kv": 32,
                              "d_ff": 512, "num_layers": 3, "num_heads": 4,
                              **(t5_config or {})})
            enc = T5EncoderModel(cfg)
        self.encoder = enc
        if soter_init == "checkpoint":
            if not checkpoint:
                raise ValueError("soter_init='checkpoint' needs checkpoint")
            self.encoder.load_state_dict(torch.load(checkpoint, map_location="cpu"))

        self.freeze = freeze
        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad_(False)
            self.encoder.eval()

        self.context_window = context_window
        self.space_letters = space_letters
        self.normalization = normalization
        self.outs_scope = outs_scope
        self.encode_chunk_size = encode_chunk_size
        self.max_bytes = max_bytes
        self.hidden_size = enc.config.d_model
        self.embedding_dim = output_dim
        self.proj = nn.Linear(self.hidden_size, output_dim)
        self.norm = nn.LayerNorm(output_dim)
        self.drop = nn.Dropout(dropout)
        if head_checkpoint:  # Linear+LayerNorm head saved by distillation (decoder memory space)
            self.load_head(head_checkpoint)

    def head_state_dict(self):
        return {"proj": self.proj.state_dict(), "norm": self.norm.state_dict()}

    def load_head(self, path):
        sd = torch.load(path, map_location="cpu")
        self.proj.load_state_dict(sd["proj"])
        self.norm.load_state_dict(sd["norm"])

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.encoder.eval()
        return self

    def enable_cache(self, maxsize=100000):
        warnings.warn("SoterEmbedding is context-dependent; the char cache is not applicable.")

    def disable_cache(self):
        pass

    # frozen weights are not checkpointed (rebuilt in __init__)
    def state_dict(self, *args, **kwargs):
        sd = super().state_dict(*args, **kwargs)
        if self.freeze:
            for k in [k for k in sd if ".encoder." in f".{k}"]:
                del sd[k]
        return sd

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if self.freeze:
            for k, v in self.encoder.state_dict().items():
                state_dict.setdefault(f"{prefix}encoder.{k}", v)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def encode_prompts(self, prompts, device):
        """Encode a list of id lists -> (hidden (N, L, d), attention mask (N, L))."""
        # pad on the CPU and upload once (per-prompt uploads are ~40x slower)
        max_len = max(len(p) for p in prompts)
        cpu = torch.full((len(prompts), max_len), PAD_ID, dtype=torch.int64)
        lens = torch.tensor([len(p) for p in prompts], dtype=torch.int64)
        for k, p in enumerate(prompts):
            cpu[k, :len(p)] = torch.tensor(p, dtype=torch.int64)
        ids = cpu.to(device)
        attn = (torch.arange(max_len) < lens[:, None]).to(device, torch.int64)
        chunks = []
        ctx = torch.no_grad() if self.freeze else torch.enable_grad()
        with ctx:
            for s in range(0, len(prompts), self.encode_chunk_size):
                chunks.append(self.encoder(input_ids=ids[s:s + self.encode_chunk_size],
                                           attention_mask=attn[s:s + self.encode_chunk_size]
                                           ).last_hidden_state)
        return torch.cat(chunks, 0), attn

    def encode_words(self, raw_words, device):
        """Encode every word's prompt (sentence-major flat order).

        Returns ``(hidden (N, L, hidden_size), prompts, spans)``; ``spans[k]`` is the
        target-form byte span of word ``k`` inside its prompt. Raw encoder states
        (before the Linear+LayerNorm head), used by distillation."""
        prompts, spans = [], []
        for words in raw_words:
            for i in range(len(words)):
                ids, span = build_soter_prompt_ids(
                    words, i, self.context_window, self.space_letters,
                    self.normalization, self.max_bytes)
                prompts.append(ids)
                spans.append(span)
        hidden, _ = self.encode_prompts(prompts, device)
        return hidden, prompts, spans

    def encode_masked(self, raw_words, pairs, device):
        """Infilling inputs: for each ``(sentence_idx, word_idx)`` in ``pairs`` encode a
        prompt with that word *removed*. Returns ``(memory (T, N, output_dim),
        lengths (N,), golds)`` where ``golds`` are the (normalised) removed forms."""
        prompts, golds = [], []
        for si, wi in pairs:
            words = raw_words[si]
            ids, _ = build_soter_prompt_ids(words, wi, self.context_window, False,
                                            self.normalization, self.max_bytes, mask_target=True)
            prompts.append(ids)
            golds.append(unicodedata.normalize(self.normalization, words[wi]))
        hidden, _ = self.encode_prompts(prompts, device)
        proj = self.drop(self.norm(self.proj(hidden)))
        lens = torch.tensor([len(p) for p in prompts], device=device)
        keep = (torch.arange(proj.size(1), device=device)[None, :] < lens[:, None]).to(proj.dtype)
        return (proj * keep[:, :, None]).transpose(0, 1).contiguous(), lens, golds

    def forward(self, raw_words, nwords):
        device = nwords.device
        hidden, prompts, spans = self.encode_words(raw_words, device)
        proj = self.drop(self.norm(self.proj(hidden)))  # (N, L, output_dim)

        # vectorised span handling (no per-prompt Python loop on the GPU)
        N, L, d = proj.shape
        starts = torch.tensor([sp[0] for sp in spans], device=device)
        ends = torch.tensor([sp[1] for sp in spans], device=device)
        pos = torch.arange(L, device=device)[None, :]
        tmask = ((pos >= starts[:, None]) & (pos < ends[:, None])).to(proj.dtype)  # (N, L)
        cnt = tmask.sum(1, keepdim=True)
        emb_flat = (proj * tmask[:, :, None]).sum(1) / cnt.clamp(min=1)  # empty span -> zeros

        if self.outs_scope == "target":
            lo, n = starts, (ends - starts)
        else:
            lo = torch.zeros_like(starts)
            n = torch.tensor([len(p) for p in prompts], device=device)
        n_eff = n.clamp(min=1)  # an empty form keeps one (zero) state, as before
        T = int(n_eff.max().item())
        idx = (lo[:, None] + torch.arange(T, device=device)[None, :]).clamp(max=L - 1)
        gathered = proj[torch.arange(N, device=device)[:, None], idx]  # (N, T, d)
        keep = (torch.arange(T, device=device)[None, :] < n[:, None]).to(proj.dtype)
        outs = (gathered * keep[:, :, None]).transpose(0, 1).contiguous()  # (T, N, d)
        src_lengths = n_eff.to(torch.int64)
        emb = torch_utils.pad_flat_batch(emb_flat, nwords,
                                         maxlen=int(nwords.max().item()))
        return emb, outs, src_lengths
