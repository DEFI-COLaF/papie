"""Fully-parallel Levenshtein (edit-based) non-autoregressive lemma decoder.

Instead of generating the lemma from scratch, it predicts -- in a single forward
pass, with no decoding loop -- a per-source-position edit (COPY / DELETE /
REPLACE) plus a small bounded insertion in the gap after each position, applied
to the source surface form. A leading sentinel position carries prefix
insertions. Supervised by an edit-distance alignment of source vs gold lemma
(see ``edit_targets.build_edit_targets``).

Source representation: the embedding's per-source-char states (``enc_outs``,
same tensor the attentional/masked decoders attend over) are the contextual
backbone; a learned embedding of the source ids (the copy signal), positional
embeddings and an optional per-word sentence ``context`` are added, then a
``TransformerEncoder`` mixes positions. Three linear heads read out the edits.

Assumes char-aligned source states (use with the char BiRNN embedding, not the
byte-level ByT5 embedding).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from piethunder.layers import initialization
from piethunder.utils import torch_utils
from piethunder.layers.decoders.edit_targets import (
    build_edit_targets, COPY, DELETE, REPLACE, IGNORE)


class LevenshteinDecoder(nn.Module):
    def __init__(self, label_encoder, in_dim, hidden_size, context_dim=0,
                 num_heads=4, num_layers=2, dropout=0.1, max_insert_len=3,
                 action_weight=1.0, replace_weight=0.7, insert_weight=0.5):
        super().__init__()
        self.label_encoder = label_encoder
        self.vocab_size = len(label_encoder)
        self.context_dim = context_dim
        self.dropout = dropout
        self.max_insert_len = max_insert_len
        self.action_weight = action_weight
        self.replace_weight = replace_weight
        self.insert_weight = insert_weight

        self.pad = label_encoder.get_pad()
        self.bos = label_encoder.get_bos()
        self.eos = label_encoder.get_eos()

        # source-char embedding (copy signal) + positions, mixed in `in_dim`
        self.embs = nn.Embedding(self.vocab_size, in_dim)
        self.pos_embs = nn.Embedding(512, in_dim)
        # project the per-char encoder states (dim `hidden_size`) into `in_dim`
        self.source_proj = nn.Linear(hidden_size, in_dim)
        self.context_proj = nn.Linear(context_dim, in_dim) if context_dim > 0 else None
        # learned representation of the leading sentinel position (prefix gap)
        self.sentinel = nn.Parameter(torch.zeros(in_dim))
        self.input_proj = nn.Linear(in_dim, hidden_size)

        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=num_heads,
            dim_feedforward=hidden_size * 4, dropout=dropout, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

        self.action_head = nn.Linear(hidden_size, 3)
        self.replace_char_head = nn.Linear(hidden_size, self.vocab_size)
        self.insert_head = nn.Linear(hidden_size, max_insert_len * self.vocab_size)

        self.drop = nn.Dropout(dropout)

        # set during forward(), consumed by loss() -- keeps loss(logits, targets)
        # signature-compatible with the other char decoders.
        self._last_edit_targets = None

        self.init()

    def init(self):
        initialization.init_embeddings(self.embs)
        nn.init.normal_(self.pos_embs.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.sentinel, mean=0.0, std=0.02)
        for lin in (self.source_proj, self.input_proj, self.action_head,
                    self.replace_char_head, self.insert_head):
            initialization.init_linear(lin)
        if self.context_proj is not None:
            initialization.init_linear(self.context_proj)

    # -- shared encoder ------------------------------------------------------

    def _encode(self, enc_outs, src_lengths, source_ids, context):
        """enc_outs: (S, B, hidden_size); source_ids: (S, B) -> per-position
        head logits over S+1 positions (sentinel prepended)."""
        S, B = source_ids.shape
        device = enc_outs.device

        pos_ids = torch.arange(S, device=device).unsqueeze(1).expand(S, B)
        rep = self.source_proj(enc_outs) + self.embs(source_ids) + self.pos_embs(pos_ids)
        if context is not None and self.context_proj is not None:
            rep = rep + self.context_proj(context).unsqueeze(0)

        sentinel = self.sentinel.view(1, 1, -1).expand(1, B, rep.size(-1))
        rep = torch.cat([sentinel, rep], dim=0)        # (S+1, B, in_dim)
        rep = self.drop(self.input_proj(rep))          # (S+1, B, hidden_size)

        # valid positions = sentinel (always) + the word's source chars
        key_padding_mask = ~torch_utils.make_length_mask(src_lengths + 1)  # (B, S+1)
        h = self.encoder(rep, src_key_padding_mask=key_padding_mask)

        action_logits = self.action_head(h)            # (S+1, B, 3)
        replace_logits = self.replace_char_head(h)     # (S+1, B, V)
        insert_logits = self.insert_head(h).view(
            h.size(0), B, self.max_insert_len, self.vocab_size)  # (S+1, B, K, V)
        return action_logits, replace_logits, insert_logits

    # -- training ------------------------------------------------------------

    def forward(self, source_ids, src_lengths, enc_outs, context=None, gold_ids=None):
        """Compute edit logits and stash the alignment targets for ``loss``.

        source_ids : (S, B) lemma-vocab ids of the source chars (index-aligned
            to ``enc_outs``).
        gold_ids : (T, B) gold lemma ids (with specials), for the alignment.
        """
        self._last_edit_targets = build_edit_targets(
            source_ids, src_lengths, gold_ids,
            self.bos, self.eos, self.pad, self.max_insert_len)
        return self._encode(enc_outs, src_lengths, source_ids, context)

    def loss(self, outputs, targets):
        if self._last_edit_targets is None:
            raise RuntimeError("loss called before forward")
        action_logits, replace_logits, insert_logits = outputs
        action_t, replace_t, insert_t = self._last_edit_targets

        def ce(logits, target, n_classes):
            target = target.reshape(-1)
            if (target != IGNORE).sum() == 0:
                return logits.sum() * 0.0  # keep graph, contribute nothing
            return F.cross_entropy(
                logits.reshape(-1, n_classes), target, ignore_index=IGNORE)

        action_loss = ce(action_logits, action_t, 3)
        replace_loss = ce(replace_logits, replace_t, self.vocab_size)
        insert_loss = ce(insert_logits, insert_t, self.vocab_size)
        return (self.action_weight * action_loss
                + self.replace_weight * replace_loss
                + self.insert_weight * insert_loss)

    # -- inference -----------------------------------------------------------

    def reconstruct(self, outputs, source_ids, src_lengths, decode=True,
                    return_scores=False):
        """Apply the argmax edits in ``outputs`` to the source forms.

        Returns a per-word list (char tokens if ``decode`` else lemma-vocab ids);
        with ``return_scores`` also returns a per-word mean action log-prob."""
        action_logits, replace_logits, insert_logits = outputs
        actions = action_logits.argmax(-1)         # (S+1, B)
        repl = replace_logits.argmax(-1)           # (S+1, B)
        ins = insert_logits.argmax(-1)             # (S+1, B, K)
        action_conf = F.log_softmax(action_logits, -1).max(-1).values  # (S+1, B)

        B = actions.size(1)
        src_ids_cpu = source_ids.t().tolist()
        srclen_cpu = src_lengths.tolist()
        actions_cpu = actions.t().tolist()
        repl_cpu = repl.t().tolist()
        ins_cpu = ins.permute(1, 0, 2).tolist()    # B x (S+1) x K
        specials = {self.pad, self.bos, self.eos}

        hyps, scores = [], []
        for b in range(B):
            n = int(srclen_cpu[b])
            seq = []

            def emit_inserts(pos):
                for tok in ins_cpu[b][pos]:
                    if tok == self.pad:
                        break
                    seq.append(tok)

            emit_inserts(0)  # sentinel: prefix insertions (action forced DELETE)
            for i in range(1, n + 1):
                act = actions_cpu[b][i]
                if act == COPY:
                    seq.append(src_ids_cpu[b][i - 1])
                elif act == REPLACE:
                    seq.append(repl_cpu[b][i])
                # DELETE: emit nothing
                emit_inserts(i)

            seq = [t for t in seq if t not in specials]
            hyps.append(self.label_encoder.inverse_transform(seq) if decode else seq)
            if return_scores:
                valid = action_conf[1:n + 1, b]
                scores.append(float(valid.mean()) if n > 0 else 0.0)

        if return_scores:
            return hyps, scores
        return hyps

    @torch.no_grad()
    def predict_max(self, enc_outs, src_lengths, context=None, source_ids=None,
                    **kwargs):
        """Single forward pass -> argmax edits -> reconstructed lemma per word.
        Returns ``(hyps, scores)`` matching the other char decoders (each hyp is
        a list of char tokens that ``''.join`` rebuilds)."""
        if source_ids is None:
            raise ValueError("LevenshteinDecoder.predict_max needs `source_ids`")
        outputs = self._encode(enc_outs, src_lengths, source_ids, context)
        return self.reconstruct(outputs, source_ids, src_lengths,
                                decode=True, return_scores=True)
