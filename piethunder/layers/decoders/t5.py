"""T5 (transformer) lemma decoder: a small HuggingFace ``T5Stack`` decoder that
cross-attends over the source encoder states (soter prompt states or byte states).

Interface-compatible with ``AttentionalDecoder`` (``forward`` / ``loss`` / ``predict_max``,
teacher-forced logits drop <bos>), so it subclasses it: every
``isinstance(.., AttentionalDecoder)`` branch of ``PIEModel`` / ``PieThunder`` covers it
with no extra wiring. The RNN/attention parts of the parent are NOT built.

The target vocabulary is the task's own ``LabelEncoder`` vocabulary. With a byte-encoded
lemma target that table is fixed (reserved symbols + 256 bytes), so a decoder pretrained by
infilling (see ``piethunder.pretrain.distill``) transfers to any lemma task whose reserved
symbols match; ``load_pretrained`` checks that.
"""

import torch
import torch.nn.functional as F
from torch import nn

from piethunder.layers.decoders.attentional import AttentionalDecoder, TINY


class T5LemmaDecoder(AttentionalDecoder):
    def __init__(self, label_encoder, memory_dim, d_model=128, d_kv=32, d_ff=512,
                 num_layers=3, num_heads=4, dropout=0.1, label_smoothing=0.1, max_len=40):
        nn.Module.__init__(self)
        from transformers import T5Config
        from transformers.models.t5.modeling_t5 import T5Stack

        if label_encoder.get_eos() is None or label_encoder.get_bos() is None:
            raise ValueError("T5LemmaDecoder needs <eos> and <bos>")
        self.label_encoder = label_encoder
        self.context_dim = 0  # sentence context is ignored (the prompt carries the context)
        self.label_smoothing = label_smoothing
        self.max_len = max_len
        self.memory_dim, self.d_model = memory_dim, d_model
        self.config_kwargs = dict(d_model=d_model, d_kv=d_kv, d_ff=d_ff, num_layers=num_layers,
                                  num_heads=num_heads, dropout=dropout)

        V = len(label_encoder)
        nll_weight = torch.ones(V)
        nll_weight[label_encoder.get_pad()] = 0.
        self.register_buffer("nll_weight", nll_weight)

        cfg = T5Config(vocab_size=V, d_model=d_model, d_kv=d_kv, d_ff=d_ff,
                       num_layers=num_layers, num_decoder_layers=num_layers,
                       num_heads=num_heads, dropout_rate=dropout, is_decoder=True,
                       is_encoder_decoder=False, use_cache=False,
                       pad_token_id=label_encoder.get_pad(),
                       decoder_start_token_id=label_encoder.get_bos())
        self.embs = nn.Embedding(V, d_model)
        self.decoder = T5Stack(cfg, self.embs)
        self.memory_proj = nn.Linear(memory_dim, d_model)
        self.proj = nn.Linear(d_model, V, bias=False)  # untied output head

    # -- helpers -------------------------------------------------------------

    def _memory(self, enc_outs, src_lengths):
        mem = self.memory_proj(enc_outs).transpose(0, 1)  # (B, S, d_model)
        mask = (torch.arange(mem.size(1), device=mem.device)[None, :]
                < src_lengths[:, None]).to(torch.int64)
        return mem, mask

    def _logits(self, inp, mem, mask):
        out = self.decoder(input_ids=inp, encoder_hidden_states=mem,
                           encoder_attention_mask=mask).last_hidden_state
        return self.proj(out)  # (B, T, V)

    # -- AttentionalDecoder interface ----------------------------------------

    def forward(self, targets, lengths, enc_outs, src_lengths, context=None):
        """Teacher-forced logits ``(seq_len-1, batch, vocab)`` for ``loss`` (drops <bos>)."""
        mem, mask = self._memory(enc_outs, src_lengths)
        return self._logits(targets[:-1].t(), mem, mask).transpose(0, 1)

    def loss(self, logits, targets):
        targets = targets[1:]  # remove <bos>
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
            ignore_index=self.label_encoder.get_pad(), label_smoothing=self.label_smoothing)

    @torch.no_grad()
    def predict_max(self, enc_outs, lengths, max_seq_len=None, bos=None, eos=None, context=None):
        """Greedy decoding (re-runs the short prefix each step; no KV cache needed at
        this size). Returns ``(per-word symbol lists, per-word mean log-prob)``."""
        eos = eos or self.label_encoder.get_eos()
        bos = bos or self.label_encoder.get_bos()
        B, device = enc_outs.size(1), enc_outs.device
        mem, mask = self._memory(enc_outs, lengths)
        inp = torch.full((B, 1), bos, dtype=torch.int64, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        total = torch.zeros(B, dtype=torch.float64, device=device)
        for _ in range(max_seq_len or self.max_len):
            logp = F.log_softmax(self._logits(inp, mem, mask)[:, -1].float(), dim=-1)
            score, nxt = logp.max(-1)
            nxt = nxt.masked_fill(finished, eos)
            total += torch.where(finished, torch.zeros_like(score), score).double()
            inp = torch.cat([inp, nxt[:, None]], 1)
            finished |= nxt == eos
            if bool(finished.all()):
                break
        hyps = [self.label_encoder.stringify(h) for h in inp[:, 1:].tolist()]
        return hyps, [s / (len(h) + TINY) for s, h in zip(total.tolist(), hyps)]

    # -- (de)serialisation of a pretrained decoder ---------------------------

    def save(self, path):
        torch.save({"state_dict": self.state_dict(), "config": self.config_kwargs,
                    "memory_dim": self.memory_dim,
                    "inverse_table": list(self.label_encoder.inverse_table)}, path)

    def load_pretrained(self, path):
        ck = torch.load(path, map_location="cpu")
        if list(ck["inverse_table"]) != list(self.label_encoder.inverse_table):
            raise ValueError(
                "Pretrained decoder vocabulary differs from this task's label encoder; "
                "use a byte-encoded lemma task with the same reserved symbols "
                "(eos, bos; no mask) as the infilling pretraining.")
        if ck["memory_dim"] != self.memory_dim or ck["config"] != self.config_kwargs:
            raise ValueError(f"Pretrained decoder shape {ck['config']}/mem {ck['memory_dim']} "
                             f"!= {self.config_kwargs}/mem {self.memory_dim}")
        self.load_state_dict(ck["state_dict"])
