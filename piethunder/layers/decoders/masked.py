"""Non-autoregressive, Mask-Predict-style char-level decoder for lemmatization.

Unlike ``AttentionalDecoder`` (RNN, autoregressive, one char per step), this
decoder predicts every position of a fixed-length lemma slate in parallel and
refines uncertain positions over a few rounds (Ghazvininejad et al. 2019,
"Mask-Predict: Parallel Decoding of Conditional Masked Language Models").
Not ported from PaPie -- there is no upstream equivalent.

Each output slot's representation is a learnable positional embedding summed
with the embedding of that slot's current token (either the gold char during
masked-LM training, or ``<mask>``/a previous round's prediction at inference);
this unifies "learnable lemma queries" and "masked character reconstruction"
into one mechanism. A stock ``nn.TransformerDecoder`` (self-attention among
slots + cross-attention over the per-word char encoder outputs) produces the
per-slot logits; there is no causal mask, since every slot may attend to every
other slot -- the defining property of non-autoregressive decoding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from piethunder.layers import initialization
from piethunder.utils import torch_utils


class MaskedCharacterDecoder(nn.Module):
    """
    Non-autoregressive char-level decoder predicting a fixed-length lemma
    slate in parallel, with iterative (Mask-Predict) refinement at inference.

    Parameters
    ===========
    label_encoder : LabelEncoder of the task. Must have <pad>, <eos> and
        <mask> (the decoder raises if <mask> is missing; <eos> is required by
        ``label_encoder.stringify`` at inference).
    in_dim : int, embedding dimension of the task (char embedding + position
        embedding width).
    hidden_size : int, width of enc_outs and of the transformer stack. Must
        match ``enc_outs``'s feature dim (as for ``AttentionalDecoder``).
    context_dim : int (optional), dimensionality of additional context vectors.
    max_lemma_len : int, fixed number of output slots (incl. <bos>/<eos>).
    num_layers : int, number of stacked TransformerDecoderLayers.
    num_heads : int, attention heads per layer.
    mask_ratio : float, fraction of valid positions masked at random during
        training (when not fully masking).
    full_mask_probability : float, probability (per word) of masking the
        word's entire valid span during training, mimicking the all-masked
        state the decoder starts from at inference.
    n_refinement_steps : int, number of Mask-Predict rounds at inference.
    label_smoothing : float, label smoothing applied to the masked-position
        cross-entropy (helps avoid the overconfident single-class collapse
        non-autoregressive decoders are prone to).
    """

    def __init__(self, label_encoder, in_dim, hidden_size, dropout=0.0,
                 context_dim=0,
                 max_lemma_len=20,
                 num_layers=2,
                 num_heads=4,
                 mask_ratio=0.3,
                 full_mask_probability=0.2,
                 n_refinement_steps=3,
                 label_smoothing=0.1):

        if label_encoder.get_mask() is None:
            raise ValueError("MaskedCharacterDecoder needs <mask>")

        self.label_encoder = label_encoder
        self.context_dim = context_dim
        self.max_lemma_len = max_lemma_len
        self.dropout = dropout
        self.mask_ratio = mask_ratio
        self.full_mask_probability = full_mask_probability
        self.n_refinement_steps = n_refinement_steps
        self.label_smoothing = label_smoothing
        super().__init__()

        if not (0.0 < mask_ratio <= 1.0):
            raise ValueError("`mask_ratio` must be in (0, 1]")
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError("`label_smoothing` must be in [0, 1)")

        # nll weight (zero at <pad>, same pattern as AttentionalDecoder)
        nll_weight = torch.ones(len(label_encoder))
        nll_weight[label_encoder.get_pad()] = 0.
        self.register_buffer('nll_weight', nll_weight)

        self.embs = nn.Embedding(len(label_encoder), in_dim)
        self.pos_embs = nn.Embedding(max_lemma_len, in_dim)
        self.context_proj = nn.Linear(context_dim, in_dim) if context_dim > 0 else None
        self.input_proj = nn.Linear(in_dim, hidden_size)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_size, nhead=num_heads,
            dim_feedforward=hidden_size * 4, dropout=dropout)
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.proj = nn.Linear(hidden_size, len(label_encoder))

        # set during forward(), consumed by loss() -- keeps loss(logits, targets)
        # signature-compatible with AttentionalDecoder.loss
        self._last_mask_positions = None
        self._last_full_mask_draw = None

        self.init()

    def init(self):
        initialization.init_embeddings(self.embs)
        # NOT initialization.init_embeddings: that sets every weight to the
        # same constant, which would make all max_lemma_len position slots
        # start out identical -- the model would have to break that symmetry
        # purely through gradient descent to learn e.g. "slot 0 -> <bos>",
        # which is slow/unreliable (observed as <bos>/<eos> being predicted
        # at the wrong slot). Distinct per-position values from the start.
        nn.init.normal_(self.pos_embs.weight, mean=0.0, std=0.02)
        initialization.init_linear(self.input_proj)
        initialization.init_linear(self.proj)
        if self.context_proj is not None:
            initialization.init_linear(self.context_proj)

    # -- shared helpers ----------------------------------------------------

    def _pad_or_truncate(self, targets):
        """targets: (seq_len, batch) -> (max_lemma_len, batch)."""
        seq_len, batch = targets.shape
        if seq_len < self.max_lemma_len:
            pad = targets.new_full(
                (self.max_lemma_len - seq_len, batch), self.label_encoder.get_pad())
            targets = torch.cat([targets, pad], dim=0)
        elif seq_len > self.max_lemma_len:
            targets = targets[:self.max_lemma_len]
        return targets

    def _valid_mask(self, lengths):
        """(batch,) lengths -> (max_lemma_len, batch) bool, True = real (non-pad) slot."""
        pos = torch.arange(self.max_lemma_len, device=lengths.device).unsqueeze(1)
        return pos < lengths.clamp(max=self.max_lemma_len).unsqueeze(0)

    def _sample_mask_positions(self, lengths):
        """Build the random masked-LM training mask.

        Returns
        ========
        mask : (max_lemma_len, batch) bool, the positions to mask.
        full_mask_draw : (batch,) bool, which words got a "full mask" draw
            (vs. a partial, mask_ratio-driven draw) -- exposed so ``loss``
            can weight the two regimes evenly (see ``loss``'s docstring).

        On a "full mask" draw, every slot (the word's valid span *and* its pad
        tail) is masked -- not just the valid span. Masking only the valid
        span would leave the pad tail visibly un-masked, letting the model
        read the true lemma length directly off the visible <mask>/<pad>
        boundary during training -- a shortcut that doesn't exist at
        inference (where the whole slate starts uniformly <mask> with the
        length unknown). That leak lets training converge to low loss without
        ever learning to locate <eos> from the encoder/context signal alone,
        producing low loss but near-zero free-running (predict_max) accuracy.
        """
        L = self.max_lemma_len
        batch = lengths.size(0)
        device = lengths.device

        valid = self._valid_mask(lengths)
        full_mask_draw = (torch.rand(batch, device=device) < self.full_mask_probability)
        rand_mask = torch.rand(L, batch, device=device) < self.mask_ratio
        mask = torch.where(
            full_mask_draw.unsqueeze(0).expand(L, batch), torch.ones_like(valid), rand_mask & valid)

        # never leave a word with zero masked positions (degenerate loss otherwise)
        none_masked = ~mask.any(dim=0)
        if none_masked.any():
            first_valid_idx = valid.float().argmax(dim=0)
            cols = torch.nonzero(none_masked).squeeze(1)
            mask[first_valid_idx[cols], cols] = True

        return mask, full_mask_draw

    def _decode(self, input_tokens, enc_outs, tgt_key_padding_mask,
                memory_key_padding_mask, context=None):
        """input_tokens: (L, batch) -> logits: (L, batch, vocab)."""
        L, batch = input_tokens.shape
        pos_ids = torch.arange(L, device=input_tokens.device).unsqueeze(1).expand(L, batch)

        slot_repr = self.embs(input_tokens) + self.pos_embs(pos_ids)
        if context is not None:
            if self.context_proj is None:
                raise ValueError("Contextual Decoder needs `context_dim>0`")
            slot_repr = slot_repr + self.context_proj(context).unsqueeze(0)

        slot_repr = self.input_proj(slot_repr)
        slot_repr = F.dropout(slot_repr, p=self.dropout, training=self.training)

        dec_out = self.transformer(
            slot_repr, enc_outs,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask)

        return self.proj(dec_out)

    @staticmethod
    def _active_length(tokens, eos_id, max_len):
        """Per-word slot count up to and including the first predicted <eos>
        (or the full slate if no <eos> has been predicted yet)."""
        is_eos = (tokens == eos_id)
        has_eos = is_eos.any(dim=0)
        first_eos = is_eos.float().argmax(dim=0)
        return torch.where(has_eos, first_eos + 1, torch.full_like(first_eos, max_len))

    def _remask_lowest_confidence(self, tokens, confidences, n_mask, mask_id, eos_id):
        """Remask the `n_mask` lowest-confidence slots per word, restricted to
        slots at/before that word's current first predicted <eos>."""
        if n_mask <= 0:
            return tokens
        active_len = self._active_length(tokens, eos_id, tokens.size(0))
        new_tokens = tokens.clone()
        for i in range(tokens.size(1)):
            n_active = int(active_len[i].item())
            if n_active == 0:
                continue
            cand = torch.arange(n_active, device=tokens.device)
            k = min(n_mask, cand.numel())
            order = torch.argsort(confidences[cand, i])
            new_tokens[cand[order[:k]], i] = mask_id
        return new_tokens

    # -- training ------------------------------------------------------------

    def forward(self, targets, lengths, enc_outs, src_lengths, context=None):
        """
        Masked-LM training forward: builds a (partially or fully) masked
        version of the gold target slate and returns logits for every
        position (not just masked ones -- ``loss`` selects the relevant
        subset). Takes care of padding/truncating to ``max_lemma_len``.
        """
        targets = self._pad_or_truncate(targets)
        lengths = lengths.clamp(max=self.max_lemma_len)

        mask_positions, full_mask_draw = self._sample_mask_positions(lengths)
        input_tokens = targets.masked_fill(mask_positions, self.label_encoder.get_mask())
        self._last_mask_positions = mask_positions
        self._last_full_mask_draw = full_mask_draw

        valid = self._valid_mask(lengths)
        tgt_key_padding_mask = ~valid.t()
        memory_key_padding_mask = ~torch_utils.make_length_mask(src_lengths)

        return self._decode(input_tokens, enc_outs, tgt_key_padding_mask,
                            memory_key_padding_mask, context=context)

    def loss(self, logits, targets):
        """
        Compute loss from logits (output of forward), over masked positions
        only -- unmasked positions are visible to the model as input and
        would otherwise reduce to a trivial near-zero auto-encoding signal.

        The "full mask" word draws (the harder, inference-relevant generate-
        from-scratch regime) and the "partial mask" draws (the easier
        reconstruct-with-visible-context regime) are weighted *evenly* here,
        rather than averaging uniformly over every masked token: partial
        draws contribute far more masked tokens in expectation (mask_ratio of
        a word vs. its entire span), so a token-uniform average would let the
        easier regime dominate the gradient and dilute the harder, inference-
        relevant signal.

        Parameters
        ===========
        logits : tensor(max_lemma_len x batch x vocab)
        targets : tensor(seq_len x batch), the same gold targets passed to
            the preceding forward() call.
        """
        if self._last_mask_positions is None:
            raise RuntimeError("MaskedCharacterDecoder.loss called before forward")

        targets = self._pad_or_truncate(targets)
        pad = self.label_encoder.get_pad()
        mask_positions = self._last_mask_positions
        full_mask_draw = self._last_full_mask_draw
        flat_targets = targets.masked_fill(~mask_positions, pad)

        def masked_ce(col_mask):
            if not col_mask.any():
                return None
            return F.cross_entropy(
                logits[:, col_mask].reshape(-1, len(self.label_encoder)),
                flat_targets[:, col_mask].reshape(-1),
                weight=self.nll_weight, reduction="mean", ignore_index=pad,
                label_smoothing=self.label_smoothing)

        group_losses = [
            l for l in (masked_ce(full_mask_draw), masked_ce(~full_mask_draw))
            if l is not None]

        return torch.stack(group_losses).mean()

    # -- inference -------------------------------------------------------------

    def predict_max(self, enc_outs, lengths, max_seq_len=None, bos=None, eos=None,
                    context=None):
        """
        Iterative (Mask-Predict) decoding: start from an all-<mask> slate,
        run ``n_refinement_steps`` parallel decode rounds, remasking the
        lowest-confidence slots (linear schedule) between rounds.

        Parameters
        ===========
        enc_outs : tensor(src_seq_len x batch x hidden_size)
        lengths : tensor(batch), source (char) lengths, used for cross-
            attention masking (same role as `src_lengths` in `forward`).
        max_seq_len : int (optional), overrides `self.max_lemma_len`.
        bos : accepted for interface symmetry with AttentionalDecoder;
            unused (no autoregressive priming).
        context : tensor(batch x context_dim), optional.
        """
        eos = eos or self.label_encoder.get_eos()
        mask_id = self.label_encoder.get_mask()
        L = max_seq_len or self.max_lemma_len
        batch = enc_outs.size(1)
        device = enc_outs.device

        tokens = torch.full((L, batch), mask_id, dtype=torch.int64, device=device)
        confidences = torch.zeros(L, batch, device=device)
        memory_key_padding_mask = ~torch_utils.make_length_mask(lengths)

        for step in range(self.n_refinement_steps):
            logits = self._decode(tokens, enc_outs, None, memory_key_padding_mask,
                                  context=context)
            logprobs = F.log_softmax(logits, dim=-1)
            step_scores, step_preds = logprobs.max(-1)

            is_masked = tokens == mask_id
            tokens = torch.where(is_masked, step_preds, tokens)
            confidences = torch.where(is_masked, step_scores, confidences)

            if step < self.n_refinement_steps - 1:
                n_mask_next = round(L * (1 - (step + 1) / self.n_refinement_steps))
                tokens = self._remask_lowest_confidence(
                    tokens, confidences, n_mask_next, mask_id, eos)

        active_len = self._active_length(tokens, eos, L)
        hyps, scores = [], []
        for i in range(batch):
            seq = tokens[:, i].tolist()
            hyps.append(self.label_encoder.stringify(seq))
            n_active = max(int(active_len[i].item()), 1)
            scores.append(float(confidences[:n_active, i].mean().item()))

        return hyps, scores

    def predict_beam(self, *args, **kwargs):
        raise NotImplementedError(
            "Beam search is not applicable to MaskedCharacterDecoder "
            "(non-autoregressive); use predict_max (iterative refinement).")
