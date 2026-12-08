"""`AdvancedAttentionalDecoder` -- a drop-in upgrade of `AttentionalDecoder`.

Subclasses `AttentionalDecoder` (so it reuses `embs`/`rnn`/`attn`/`proj`/`nll_weight`
and satisfies every `isinstance(decoder, AttentionalDecoder)` check) and adds three
opt-in improvements for lemmatization:

1. **Copy / pointer-generator** (`use_copy`): mixes a copy distribution over the source
   characters (built from the attention weights scattered via the lemma-vocab source ids)
   with the generation softmax, gated by a learned ``p_gen``. Lemmatization is mostly
   copying, so this helps rare/OOV forms (same idea the masked/Levenshtein decoders use).
2. **Source-conditioned init** (`source_init`): seeds the decoder's initial hidden state
   from a masked-mean summary of the source character states instead of zeros.
3. **Scheduled sampling** (`scheduled_sampling` > 0): during training, sometimes feed the
   model's own previous prediction instead of the gold char, reducing the teacher-forcing
   vs free-running exposure-bias mismatch. Needs a step-wise training forward; ``ε`` ramps
   ``scheduled_sampling_start -> scheduled_sampling_end`` over training.

The original `AttentionalDecoder` is untouched (its `state_dict` keys must keep matching
converted PaPie checkpoints).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence
from torch.nn.utils.rnn import pad_packed_sequence as unpack

from papie.layers import initialization
from papie.utils import torch_utils
from papie.utils.constants import TINY
from papie.layers.decoders.attentional import AttentionalDecoder


class AdvancedAttentionalDecoder(AttentionalDecoder):
    EPS = 1e-12

    def __init__(self, label_encoder, in_dim, hidden_size, dropout=0.0,
                 num_layers=1, cell='LSTM', init_rnn='default', scorer='general',
                 context_dim=0,
                 use_copy=True, source_init=True,
                 scheduled_sampling=0.0, scheduled_sampling_start=0.0,
                 scheduled_sampling_end=None, scheduled_sampling_max_epochs=None):
        super().__init__(label_encoder, in_dim, hidden_size, dropout=dropout,
                         num_layers=num_layers, cell=cell, init_rnn=init_rnn,
                         scorer=scorer, context_dim=context_dim)

        self.hidden_size = hidden_size
        self.is_lstm = isinstance(self.rnn, nn.LSTM)

        self.use_copy = use_copy
        self.source_init = source_init
        self.scheduled_sampling = scheduled_sampling
        self.ss_start = scheduled_sampling_start
        self.ss_end = scheduled_sampling_end if scheduled_sampling_end is not None \
            else scheduled_sampling
        self.curriculum_max_epochs = scheduled_sampling_max_epochs
        self._ss_current = self.ss_start

        if use_copy:
            # p_gen over [decoder state ; attentional readout]
            self.p_gen = nn.Linear(2 * hidden_size, 1)
            initialization.init_linear(self.p_gen)
        if source_init:
            self.h0_proj = nn.Linear(hidden_size, num_layers * hidden_size)
            initialization.init_linear(self.h0_proj)
            if self.is_lstm:
                self.c0_proj = nn.Linear(hidden_size, num_layers * hidden_size)
                initialization.init_linear(self.c0_proj)

    # -- scheduled-sampling curriculum --------------------------------------

    def update_curriculum(self, progress):
        """Ramp scheduled-sampling ε from ``ss_start`` to ``ss_end`` by training
        ``progress`` in [0, 1]. Called from ``PaPie.on_train_epoch_start``."""
        if self.scheduled_sampling <= 0:
            self._ss_current = 0.0
            return
        p = float(min(max(progress, 0.0), 1.0))
        self._ss_current = self.ss_start + (self.ss_end - self.ss_start) * p

    # -- source-conditioned init --------------------------------------------

    def _source_hidden(self, enc_outs, src_lengths):
        """Masked-mean of the source char states -> projected RNN initial hidden
        ``(num_layers, batch, hidden)`` (a tuple with the cell state for LSTM)."""
        mask = torch_utils.make_length_mask(src_lengths).t().unsqueeze(-1)
        mask = mask.to(enc_outs.dtype)
        summary = (enc_outs * mask).sum(0) / mask.sum(0).clamp(min=1.0)  # (batch, hid)
        batch = summary.size(0)

        def shape(proj):
            h = torch.tanh(proj(summary))  # (batch, num_layers*hidden)
            return h.view(batch, self.num_layers, self.hidden_size) \
                    .transpose(0, 1).contiguous()  # (num_layers, batch, hidden)

        if self.is_lstm:
            return shape(self.h0_proj), shape(self.c0_proj)
        return shape(self.h0_proj)

    def _init_hidden(self, enc_outs, src_lengths):
        return self._source_hidden(enc_outs, src_lengths) if self.source_init else None

    @staticmethod
    def _index_hidden(hidden, idx):
        if isinstance(hidden, tuple):
            return tuple(h[:, idx] for h in hidden)
        return hidden[:, idx]

    # -- copy / pointer-generator readout -----------------------------------

    def _copy_dist(self, weights, source_ids, vocab_size):
        """weights: (trg, batch, src); source_ids: (src, batch) lemma-vocab ids
        -> copy distribution (trg, batch, vocab)."""
        trg, batch, src = weights.shape
        index = source_ids.t().unsqueeze(0).expand(trg, batch, src)  # (trg,batch,src)
        copy = weights.new_zeros(trg, batch, vocab_size)
        copy.scatter_add_(2, index, weights)
        return copy

    def _readout(self, dec_out, attn_out, weights, source_ids):
        """dec_out/attn_out: (trg, batch, hidden); weights: (trg, batch, src).
        Returns raw gen logits (no copy) or log-probs of the gen/copy mixture."""
        gen_logits = self.proj(attn_out)
        if not self.use_copy:
            return gen_logits
        if source_ids is None:
            raise ValueError("AdvancedAttentionalDecoder(use_copy) needs `source_ids`")
        p_gen = torch.sigmoid(self.p_gen(torch.cat([dec_out, attn_out], dim=-1)))
        gen_probs = F.softmax(gen_logits, dim=-1)
        copy = self._copy_dist(weights, source_ids, gen_logits.size(-1))
        final = p_gen * gen_probs + (1.0 - p_gen) * copy
        return final.clamp_min(self.EPS).log()

    # -- single autoregressive step (predict + scheduled sampling) ----------

    def _step(self, inp, hidden, enc_outs, src_lengths, context, source_ids):
        """One decode step. Returns ``(out, hidden, weights)`` where ``out`` is
        always log-probs ``(batch, vocab)``."""
        emb = self.embs(inp)
        if self.context_dim > 0:
            if context is None:
                raise ValueError("Contextual Decoder needs `context`")
            emb = torch.cat([emb, context], dim=1)
        emb = emb.unsqueeze(0)

        dec_out, hidden = self.rnn(emb, hidden)
        attn_out, weights = self.attn(dec_out, enc_outs, src_lengths)
        out = self._readout(dec_out, attn_out, weights, source_ids)  # (1,batch,V)
        if not self.use_copy:
            out = F.log_softmax(out, dim=-1)
        return out.squeeze(0), hidden, weights

    # -- training forwards ---------------------------------------------------

    def _run_rnn_parallel(self, embs, lengths, h0):
        """Packed RNN over the whole target sequence, optionally seeded with the
        source-conditioned ``h0`` (which requires sorting locally since
        ``pack_sort`` only returns the unsort index)."""
        if h0 is None:
            packed, unsort = torch_utils.pack_sort(embs, lengths)
            outs, _ = self.rnn(packed)
            outs, _ = unpack(outs)
            return outs[:, unsort]

        lengths_sorted, sort = lengths.sort(descending=True)
        _, unsort = sort.sort()
        packed = pack_padded_sequence(embs[:, sort], lengths_sorted.tolist())
        outs, _ = self.rnn(packed, self._index_hidden(h0, sort))
        outs, _ = unpack(outs)
        return outs[:, unsort]

    def _forward_parallel(self, targets, lengths, enc_outs, src_lengths,
                          context=None, source_ids=None):
        targets, lengths = targets[:-1], lengths - 1
        embs = self.embs(targets)
        if self.context_dim > 0:
            if context is None:
                raise ValueError("Contextual Decoder needs `context`")
            embs = torch.cat(
                [embs, context.unsqueeze(0).repeat(embs.size(0), 1, 1)], dim=2)

        h0 = self._source_hidden(enc_outs, src_lengths) if self.source_init else None
        dec_out = self._run_rnn_parallel(embs, lengths, h0)
        attn_out, weights = self.attn(dec_out, enc_outs, src_lengths)
        return self._readout(dec_out, attn_out, weights, source_ids)

    def _forward_stepwise(self, targets, lengths, enc_outs, src_lengths,
                          context=None, source_ids=None):
        """Step-by-step teacher forcing with scheduled sampling: each step feeds
        the gold previous char with prob ``1-ε`` else the model's own argmax."""
        T, batch = targets.shape
        device = targets.device
        eps = self._ss_current

        hidden = self._source_hidden(enc_outs, src_lengths) if self.source_init else None
        inp = targets[0]  # <bos>
        outs = []
        for t in range(1, T):
            out, hidden, _ = self._step(
                inp, hidden, enc_outs, src_lengths, context, source_ids)
            outs.append(out)
            gold = targets[t]
            if eps > 0:
                use_sample = torch.rand(batch, device=device) < eps
                inp = torch.where(use_sample, out.argmax(-1).detach(), gold)
            else:
                inp = gold
        return torch.stack(outs, dim=0)  # (T-1, batch, V), aligned with targets[1:]

    def forward(self, targets, lengths, enc_outs, src_lengths, context=None,
                source_ids=None):
        if self.training and self.scheduled_sampling > 0 and self._ss_current > 0:
            return self._forward_stepwise(
                targets, lengths, enc_outs, src_lengths, context, source_ids)
        return self._forward_parallel(
            targets, lengths, enc_outs, src_lengths, context, source_ids)

    def loss(self, logits, targets):
        if not self.use_copy:
            return super().loss(logits, targets)
        # `logits` are log-probs of the gen/copy mixture (forward returned log())
        targets = targets[1:]  # drop <bos>
        return F.nll_loss(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
            weight=self.nll_weight, ignore_index=self.label_encoder.get_pad())

    # -- inference -----------------------------------------------------------

    @torch.no_grad()
    def predict_max(self, enc_outs, lengths, max_seq_len=20, bos=None, eos=None,
                    context=None, source_ids=None, prune=True):
        """Greedy decode, seeded with the source-conditioned hidden state and using
        the copy mixture; returns ``(hyps, scores)`` like the parent.

        With ``prune`` (default) words that emitted <eos> leave the batch, and the
        source states are trimmed to the longest remaining word, so later steps get
        cheaper: the output is identical to ``prune=False`` (which keeps every word
        until all are done, the previous behaviour)."""
        eos = eos or self.label_encoder.get_eos()
        bos = bos or self.label_encoder.get_bos()
        batch, device = enc_outs.size(1), enc_outs.device

        hidden = self._source_hidden(enc_outs, lengths) if self.source_init else None
        inp = torch.full((batch,), bos, dtype=torch.int64, device=device)
        scores = torch.zeros(batch, dtype=torch.float64, device=device)
        hyps = []
        # prune=False keeps every word in the batch; `alive` maps rows -> original word index
        finished = torch.zeros(batch, dtype=torch.bool, device=device)
        alive = torch.arange(batch, device=device)

        for _ in range(max_seq_len):
            out, hidden, _ = self._step(
                inp, hidden, enc_outs, lengths, context, source_ids)
            score, inp = out.max(1)
            if not prune:
                hyps.append(inp)
                scores += score.masked_fill(finished, 0).to(scores.dtype)
                finished = finished | (inp == eos)
                if bool(finished.all()):
                    break
                continue

            row = torch.full((batch,), eos, dtype=torch.int64, device=device)
            row[alive] = inp
            hyps.append(row)
            scores[alive] += score.to(scores.dtype)          # the <eos> step counts, as before
            keep = (inp != eos).nonzero().squeeze(1)
            if keep.numel() == 0:
                break
            if keep.numel() < alive.numel():
                alive, inp, lengths = alive[keep], inp[keep], lengths[keep]
                if context is not None:
                    context = context[keep]
                if hidden is not None:
                    hidden = self._index_hidden(hidden, keep)
                longest = int(lengths.max())
                enc_outs = enc_outs[:longest, keep]
                if source_ids is not None:
                    source_ids = source_ids[:longest, keep]

        hyps = torch.stack(hyps, dim=0).t().tolist()
        hyps = [self.label_encoder.stringify(hyp) for hyp in hyps]
        scores = [s / (len(hyp) + TINY) for s, hyp in zip(scores.tolist(), hyps)]
        return hyps, scores
