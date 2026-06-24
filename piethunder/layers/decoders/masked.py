"""Non-autoregressive, Mask-Predict-style char-level decoder for lemmatization.

Unlike ``AttentionalDecoder`` (RNN, autoregressive, one char per step), this
decoder predicts every position of a lemma slate in parallel and refines
uncertain positions over a few rounds (Ghazvininejad et al. 2019, "Mask-Predict:
Parallel Decoding of Conditional Masked Language Models"). Not ported from PaPie
-- there is no upstream equivalent.

Termination is handled the CMLM/Mask-Predict way: a source-conditioned **length
head** predicts the target length (as an offset from the source length), and at
inference the slate is sized to exactly that many slots -- the positions past it
are frozen to ``<pad>`` and never decoded. This replaces the previous design,
which started from a fixed-width all-``<mask>`` slate and *hoped* the model would
emit ``<eos>`` at the right slot; with no reliable length signal that produced
non-terminating, repeated-character garbage tails ("utinam"->"utinummm") and
near-zero exact-match accuracy.

Each output slot's representation is a learnable positional embedding summed with
the embedding of that slot's current token (gold char during masked-LM training,
``<mask>``/a previous round's prediction at inference) and a gated projection of
the source word's same-index char encoder state (``_source_term``); the
source-copy term gives a monotonic "copy by default" prior so the model doesn't
have to discover the source<->lemma alignment from cross-attention alone. A stock
``nn.TransformerDecoder`` (self-attention among slots + cross-attention over the
per-word char encoder outputs) produces the per-slot logits; there is no causal
mask -- every slot may attend to every other slot.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from piethunder.layers import initialization
from piethunder.utils import torch_utils


class MaskedCharacterDecoder(nn.Module):
    """
    Non-autoregressive char-level decoder predicting a fixed-length lemma
    slate in parallel, with iterative (Mask-Predict) refinement at inference
    and a source-conditioned length head driving termination.

    Parameters
    ===========
    label_encoder : LabelEncoder of the task. Must have <pad>, <eos> and
        <mask> (the decoder raises if <mask> is missing; <eos> is required by
        ``label_encoder.stringify`` at inference).
    in_dim : int, embedding dimension of the task (char + position embedding
        width).
    hidden_size : int, width of enc_outs and of the transformer stack. Must
        match ``enc_outs``'s feature dim (as for ``AttentionalDecoder``).
    context_dim : int (optional), dimensionality of additional context vectors.
    max_lemma_len : int, maximum number of output slots (incl. <bos>/<eos>).
    num_layers : int, number of stacked TransformerDecoderLayers.
    num_heads : int, attention heads per layer.
    mask_ratio : float, fraction of valid positions masked at random during
        training (when not fully masking).
    full_mask_probability : float, *steady-state* probability (per word) of
        masking the word's entire valid span during training, mimicking the
        all-masked state inference starts from. With ``curriculum=True`` this
        is the *end* value, ramped from ``full_mask_start``.
    full_mask_start : float, curriculum start value for ``full_mask_probability``.
    n_refinement_steps : int, number of Mask-Predict rounds at inference.
    label_smoothing : float, label smoothing on the masked-position CE.
    pad_loss_weight : float, weight given to <pad> targets in the token CE. Kept
        small (not zero): the length head is the primary termination mechanism,
        so pad reconstruction is only a light safety net -- weighting it like a
        normal class would let the long pad tail of short words dominate the
        full-mask loss and collapse the model to predicting <pad> everywhere.
    max_off : int, half-width of the length head's offset classification range
        (predicts ``target_len - src_len`` clamped to ``[-max_off, +max_off]``).
    length_weight : float, weight of the length-head loss. With
        ``curriculum=True`` this is the *start* (early, high) value, ramped to
        ``length_weight_end`` so termination is learned first.
    length_weight_end : float, curriculum end value for ``length_weight``.
    curriculum : bool, whether ``update_curriculum`` ramps
        ``full_mask_probability``/``length_weight`` across training.
    copy_init : bool, source-copy initialization (Levenshtein-Transformer-style).
        When on, training fills a fraction of masked slots with the *source*
        character (index-aligned, in the lemma vocab) instead of ``<mask>`` so
        the model learns to *correct a copied surface form*, and inference seeds
        round 0 with the source slate rather than all-``<mask>``. Requires
        ``source_ids`` to be passed to ``forward``/``predict_max`` (built by
        ``PIEModel`` from the source char ids via a vocab translation table).
    copy_init_prob : float, per-word probability of a copy-init draw in training.
    length_beam : int, number of candidate lengths decoded in parallel at
        inference (top-k of the length head) and reranked by mean token log-prob
        + length log-prob. 1 = the single argmax length (no reranking). Only used
        when ``use_length_head=True``.
    """

    def __init__(self, label_encoder, in_dim, hidden_size, dropout=0.0,
                 context_dim=0,
                 max_lemma_len=20,
                 num_layers=2,
                 num_heads=4,
                 mask_ratio=0.3,
                 full_mask_probability=0.5,
                 full_mask_start=0.0,
                 n_refinement_steps=3,
                 label_smoothing=0.1,
                 pad_loss_weight=0.1,
                 use_length_head=True,
                 max_off=10,
                 length_weight=1.0,
                 length_weight_end=0.3,
                 curriculum=True,
                 curriculum_max_epochs=None,
                 copy_init=False,
                 copy_init_prob=0.5,
                 length_beam=1):

        if label_encoder.get_mask() is None:
            raise ValueError("MaskedCharacterDecoder needs <mask>")

        self.label_encoder = label_encoder
        self.context_dim = context_dim
        self.max_lemma_len = max_lemma_len
        self.dropout = dropout
        self.mask_ratio = mask_ratio
        self.full_mask_probability = full_mask_probability
        self.full_mask_start = full_mask_start
        self.n_refinement_steps = n_refinement_steps
        self.label_smoothing = label_smoothing
        self.use_length_head = use_length_head
        self.max_off = max_off
        self.length_weight = length_weight
        self.length_weight_end = length_weight_end
        self.curriculum = curriculum
        self.curriculum_max_epochs = None
        self.copy_init = copy_init
        self.copy_init_prob = copy_init_prob
        self.length_beam = length_beam
        super().__init__()

        if not (0.0 < mask_ratio <= 1.0):
            raise ValueError("`mask_ratio` must be in (0, 1]")
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError("`label_smoothing` must be in [0, 1)")

        # nll weight: <pad> down-weighted (see pad_loss_weight docstring) rather
        # than zeroed -- zeroing it removes all termination supervision.
        nll_weight = torch.ones(len(label_encoder))
        nll_weight[label_encoder.get_pad()] = pad_loss_weight
        self.register_buffer('nll_weight', nll_weight)

        self.embs = nn.Embedding(len(label_encoder), in_dim)
        self.pos_embs = nn.Embedding(max_lemma_len, in_dim)
        self.context_proj = nn.Linear(context_dim, in_dim) if context_dim > 0 else None
        # Projects the source word's per-char encoder states into query space so
        # slot i's query is seeded with source char i (see _source_term): a
        # monotonic "copy by default" prior instead of discovering the
        # source<->lemma alignment from cross-attention alone.
        self.source_proj = nn.Linear(hidden_size, in_dim, bias=False)
        self.source_gate = nn.Parameter(torch.tensor(0.0))  # sigmoid = 0.5
        self.input_proj = nn.Linear(in_dim, hidden_size)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_size, nhead=num_heads,
            dim_feedforward=hidden_size * 4, dropout=dropout, norm_first=True)
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.proj = nn.Linear(hidden_size, len(label_encoder))

        # Source-conditioned length head: pooled source word state (+ optional
        # sentence context) -> offset class in [-max_off, +max_off]. Optional
        # (``use_length_head``): when disabled, termination falls back to the
        # masked-LM <eos>/<pad> supervision and a full-width all-<mask> slate at
        # inference -- the ablation that tests whether pad/eos learning alone is
        # enough without an explicit length signal.
        self.n_length_classes = 2 * max_off + 1
        if use_length_head:
            self.length_head = nn.Sequential(
                nn.Linear(hidden_size + context_dim, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, self.n_length_classes))
        else:
            self.length_head = None

        # set during forward(), consumed by loss() -- keeps loss(logits, targets)
        # signature-compatible with AttentionalDecoder.loss
        self._last_mask_positions = None
        self._last_full_mask_draw = None
        self._last_length_logits = None
        self._last_gold_lengths = None
        self._last_src_lengths = None

        self.init()

    def init(self):
        initialization.init_embeddings(self.embs)
        nn.init.normal_(self.pos_embs.weight, mean=0.0, std=0.02)
        initialization.init_linear(self.input_proj)
        initialization.init_linear(self.proj)
        initialization.init_linear(self.source_proj)
        if self.context_proj is not None:
            initialization.init_linear(self.context_proj)
        if self.length_head is not None:
            for m in self.length_head:
                if isinstance(m, nn.Linear):
                    initialization.init_linear(m)

    # -- curriculum ----------------------------------------------------------

    def update_curriculum(self, progress):
        """Ramp training hyperparameters by ``progress`` in [0, 1] (epoch /
        (max_epochs-1)). Called from ``PieThunder.on_train_epoch_start``.

        - ``full_mask_probability``: ``full_mask_start`` -> ``full_mask_probability``
          (low -> high), so early epochs lean on easy partial denoising and
          gradually approach the all-masked inference regime.
        - ``length_weight``: ``length_weight`` -> ``length_weight_end``
          (high -> low), so termination/length is learned first then settles.
        """
        if not self.curriculum:
            return
        p = float(min(max(progress, 0.0), 1.0))
        self._fmp_current = self.full_mask_start + (
            self.full_mask_probability - self.full_mask_start) * p
        self._lw_current = self.length_weight + (
            self.length_weight_end - self.length_weight) * p

    @property
    def _full_mask_p(self):
        return getattr(self, "_fmp_current",
                       self.full_mask_start if self.curriculum else self.full_mask_probability)

    @property
    def _length_w(self):
        return getattr(self, "_lw_current", self.length_weight)

    # -- shared helpers ------------------------------------------------------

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

    def _align_source_ids(self, source_ids, L):
        """source_ids: (src_len, batch) lemma-vocab ids of the source chars,
        index-aligned to ``enc_outs`` (slot i <- source char i, as ``_source_term``
        does) -> (L, batch), pad-filled/truncated."""
        src_len, batch = source_ids.shape
        pad = self.label_encoder.get_pad()
        if src_len < L:
            tail = source_ids.new_full((L - src_len, batch), pad)
            return torch.cat([source_ids, tail], dim=0)
        return source_ids[:L]

    def _valid_mask(self, lengths):
        """(batch,) lengths -> (max_lemma_len, batch) bool, True = real slot."""
        pos = torch.arange(self.max_lemma_len, device=lengths.device).unsqueeze(1)
        return pos < lengths.clamp(max=self.max_lemma_len).unsqueeze(0)

    def _sample_mask_positions(self, lengths):
        """Build the random masked-LM training mask.

        Returns ``(mask, full_mask_draw)``. On a "full mask" draw every slot
        (valid span *and* pad tail) is masked, mimicking the all-masked slate
        inference starts from. Uses the curriculum-current full-mask probability.
        """
        L = self.max_lemma_len
        batch = lengths.size(0)
        device = lengths.device

        valid = self._valid_mask(lengths)
        full_mask_draw = (torch.rand(batch, device=device) < self._full_mask_p)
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

    def _source_term(self, enc_outs, L):
        """enc_outs: (src_len, batch, hidden_size) -> (L, batch, in_dim).

        Aligns by index (slot i <- source char i, like ``_pad_or_truncate``
        does for targets): a monotonic near-identity prior for spelling-
        normalization-style lemmatization. Scaled by a learnable sigmoid gate so
        the model can downweight it where copying the surface form is wrong.
        """
        src_len, batch, _ = enc_outs.shape
        if src_len < L:
            pad = enc_outs.new_zeros(L - src_len, batch, enc_outs.size(-1))
            aligned = torch.cat([enc_outs, pad], dim=0)
        else:
            aligned = enc_outs[:L]
        return torch.sigmoid(self.source_gate) * self.source_proj(aligned)

    def _source_summary(self, enc_outs, src_lengths, context):
        """Masked mean-pool the source char states (+ optional context) into a
        per-word summary for the length head. -> (batch, hidden_size+context_dim)."""
        valid = torch_utils.make_length_mask(src_lengths).t().unsqueeze(-1)  # (src_len, batch, 1)
        valid = valid.to(enc_outs.dtype)
        pooled = (enc_outs * valid).sum(0) / valid.sum(0).clamp(min=1.0)
        if self.context_dim > 0:
            if context is None:
                raise ValueError("Length head needs `context` when context_dim>0")
            pooled = torch.cat([pooled, context], dim=-1)
        return pooled

    def _predict_lengths(self, enc_outs, src_lengths, context=None):
        """-> (batch, n_length_classes) offset logits."""
        return self.length_head(self._source_summary(enc_outs, src_lengths, context))

    def length_loss(self, length_logits, gold_lengths, src_lengths):
        """Cross-entropy over the offset class ``target_len - src_len``."""
        offset = (gold_lengths - src_lengths).clamp(-self.max_off, self.max_off)
        return F.cross_entropy(length_logits, (offset + self.max_off).long())

    def _decode(self, input_tokens, enc_outs, tgt_key_padding_mask,
                memory_key_padding_mask, context=None):
        """input_tokens: (L, batch) -> logits: (L, batch, vocab)."""
        L, batch = input_tokens.shape
        pos_ids = torch.arange(L, device=input_tokens.device).unsqueeze(1).expand(L, batch)

        slot_repr = self.embs(input_tokens) + self.pos_embs(pos_ids)
        slot_repr = slot_repr + self._source_term(enc_outs, L)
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

    def _remask_lowest_confidence(self, tokens, confidences, valid, ratio, mask_id):
        """Re-mask the lowest-confidence ``round(n_valid * ratio)`` *valid* slots
        per word (Mask-Predict linear schedule), leaving the frozen pad tail
        untouched."""
        if ratio <= 0:
            return tokens
        new_tokens = tokens.clone()
        # never pick a frozen (non-valid) slot
        conf = confidences.masked_fill(~valid, float('inf'))
        for i in range(tokens.size(1)):
            n_valid = int(valid[:, i].sum().item())
            k = min(int(round(n_valid * ratio)), n_valid)
            if k <= 0:
                continue
            order = torch.argsort(conf[:, i])
            new_tokens[order[:k], i] = mask_id
        return new_tokens

    # -- training ------------------------------------------------------------

    def forward(self, targets, lengths, enc_outs, src_lengths, context=None,
                source_ids=None):
        """
        Masked-LM training forward: builds a (partially or fully) masked version
        of the gold target slate, returns char logits for every position
        (``loss`` selects the relevant subset), and stashes the length-head
        prediction + gold/src lengths for ``loss``.

        ``source_ids`` (src_len, batch): lemma-vocab ids of the source chars,
        only used (and required) when ``copy_init`` is on.
        """
        targets = self._pad_or_truncate(targets)
        lengths = lengths.clamp(max=self.max_lemma_len)

        mask_positions, full_mask_draw = self._sample_mask_positions(lengths)
        mask_id = self.label_encoder.get_mask()
        input_tokens = targets.masked_fill(mask_positions, mask_id)

        # copy-init: on a copy-draw, masked slots show the *source* char (to be
        # corrected toward the gold target) instead of <mask>, matching the
        # round-0 inference slate. Only where the source actually has a char.
        if self.copy_init and source_ids is not None:
            pad = self.label_encoder.get_pad()
            src_aligned = self._align_source_ids(source_ids, self.max_lemma_len)
            copy_draw = torch.rand(lengths.size(0), device=lengths.device) < self.copy_init_prob
            use_src = mask_positions & copy_draw.unsqueeze(0) & (src_aligned != pad)
            input_tokens = torch.where(use_src, src_aligned, input_tokens)

        self._last_mask_positions = mask_positions
        self._last_full_mask_draw = full_mask_draw

        valid = self._valid_mask(lengths)
        tgt_key_padding_mask = ~valid.t()
        memory_key_padding_mask = ~torch_utils.make_length_mask(src_lengths)

        if self.use_length_head:
            self._last_length_logits = self._predict_lengths(enc_outs, src_lengths, context)
            self._last_gold_lengths = lengths
            self._last_src_lengths = src_lengths
        else:
            self._last_length_logits = None

        return self._decode(input_tokens, enc_outs, tgt_key_padding_mask,
                            memory_key_padding_mask, context=context)

    def loss(self, logits, targets):
        if self._last_mask_positions is None:
            raise RuntimeError("loss called before forward")

        targets = self._pad_or_truncate(targets)
        mask_positions = self._last_mask_positions
        full_mask_draw = self._last_full_mask_draw

        # Cross-entropy over *only the masked positions* of the selected words,
        # gathered explicitly. This trains masked <pad>/<eos> slots toward their
        # true target (termination signal, down-weighted via nll_weight) without
        # ever touching the un-masked slots -- the previous masked_fill(~mask,
        # pad)+ignore_index trick conflated "un-masked" with "pad target" and so
        # dropped all termination gradient.
        def ce(col_mask):
            if not col_mask.any():
                return None
            pos = mask_positions[:, col_mask]
            sel_logits = logits[:, col_mask][pos]
            sel_targets = targets[:, col_mask][pos]
            if sel_targets.numel() == 0:
                return None
            return F.cross_entropy(
                sel_logits, sel_targets,
                weight=self.nll_weight, reduction="mean",
                label_smoothing=self.label_smoothing)

        # full-mask regime weighted to dominate (it matches inference)
        loss_full = ce(full_mask_draw)
        loss_partial = ce(~full_mask_draw)
        loss = 0.7 * (loss_full if loss_full is not None else 0.0) \
            + 0.3 * (loss_partial if loss_partial is not None else 0.0)

        if self._last_length_logits is not None:
            loss = loss + self._length_w * self.length_loss(
                self._last_length_logits, self._last_gold_lengths, self._last_src_lengths)

        return loss

    # -- inference -----------------------------------------------------------

    def _refine(self, valid, enc_outs, memory_key_padding_mask, context,
                src_seed=None):
        """Run ``n_refinement_steps`` Mask-Predict rounds over the active slots.

        ``valid`` (L, batch): active slots (the rest stay <pad>). ``src_seed``
        (L, batch) optional: copy-init tokens for the active slots at round 0 (a
        richer starting representation than all-<mask>); refinement still remasks
        with <mask>. Returns ``(tokens, confidences)``."""
        L, batch = valid.shape
        device = valid.device
        pad = self.label_encoder.get_pad()
        mask_id = self.label_encoder.get_mask()
        tgt_key_padding_mask = ~valid.t() if not valid.all() else None

        tokens = torch.full((L, batch), pad, dtype=torch.int64, device=device)
        if src_seed is not None:
            tokens = torch.where(valid, src_seed, tokens)
        else:
            tokens = tokens.masked_fill(valid, mask_id)
        confidences = torch.zeros(L, batch, device=device)
        update = valid.clone()  # round 0 predicts every active slot

        for step in range(self.n_refinement_steps):
            logits = self._decode(tokens, enc_outs, tgt_key_padding_mask,
                                  memory_key_padding_mask, context=context)
            logprobs = F.log_softmax(logits, dim=-1)
            step_scores, step_preds = logprobs.max(-1)

            tokens = torch.where(update, step_preds, tokens)
            confidences = torch.where(update, step_scores, confidences)

            if step < self.n_refinement_steps - 1:
                ratio = 1 - (step + 1) / self.n_refinement_steps
                tokens = self._remask_lowest_confidence(
                    tokens, confidences, valid, ratio, mask_id)
                update = tokens == mask_id

        return tokens, confidences

    def predict_max(self, enc_outs, lengths, max_seq_len=None, bos=None, eos=None,
                    context=None, source_ids=None):
        """
        Iterative (Mask-Predict) decoding sized by the length head: predict each
        word's target length, allocate exactly that many <mask> slots (freezing
        the rest to <pad>), run ``n_refinement_steps`` parallel decode rounds
        remasking the lowest-confidence slots between rounds.

        With ``length_beam>1`` the top-k lengths from the head are each decoded
        and reranked by mean token log-prob + length log-prob, so a single wrong
        argmax length no longer dooms the whole word. With ``copy_init`` the
        round-0 slate is seeded from ``source_ids`` (the source surface form) so
        the model edits a copy rather than generating from scratch.

        Parameters
        ===========
        enc_outs : tensor(src_seq_len x batch x hidden_size)
        lengths : tensor(batch), source (char) lengths, for cross-attention
            masking and the length head (same role as `src_lengths` in forward).
        max_seq_len : int (optional), overrides `self.max_lemma_len`.
        bos/eos : accepted for interface symmetry; termination is length-driven.
        context : tensor(batch x context_dim), optional.
        source_ids : tensor(src_seq_len x batch), lemma-vocab ids of the source
            chars; required when ``copy_init`` is on.
        """
        eos = eos or self.label_encoder.get_eos()
        pad = self.label_encoder.get_pad()
        L = max_seq_len or self.max_lemma_len
        batch = enc_outs.size(1)
        device = enc_outs.device

        memory_key_padding_mask = ~torch_utils.make_length_mask(lengths)
        src_seed = (self._align_source_ids(source_ids, L)
                    if (self.copy_init and source_ids is not None) else None)

        if not self.use_length_head:
            # no length signal: every slot active & masked; termination read off
            # the first decoded <eos>/<pad>.
            valid = torch.ones(L, batch, dtype=torch.bool, device=device)
            tokens, confidences = self._refine(
                valid, enc_outs, memory_key_padding_mask, context, src_seed)
            return self._stringify(tokens, confidences, None, eos, pad, L)

        # length head -> top-k candidate lengths, reranked by token confidence
        length_logits = self._predict_lengths(enc_outs, lengths, context)
        length_logprobs = F.log_softmax(length_logits, dim=-1)
        K = min(max(self.length_beam, 1), self.n_length_classes)
        topk = length_logprobs.topk(K, dim=-1)

        best_tokens = best_conf = best_len = None
        best_score = torch.full((batch,), float('-inf'), device=device)
        for k in range(K):
            offset = topk.indices[:, k] - self.max_off
            pred_len = (lengths + offset).clamp(1, L)
            valid = self._valid_mask(pred_len)
            tokens, confidences = self._refine(
                valid, enc_outs, memory_key_padding_mask, context, src_seed)
            # rerank: mean token log-prob over the active slots + length log-prob
            tok_mean = (confidences * valid).sum(0) / valid.sum(0).clamp(min=1)
            cand_score = tok_mean + topk.values[:, k]
            if best_tokens is None:
                best_tokens, best_conf, best_len = tokens, confidences, pred_len
                best_score = cand_score
            else:
                take = cand_score > best_score
                best_score = torch.where(take, cand_score, best_score)
                best_tokens = torch.where(take.unsqueeze(0), tokens, best_tokens)
                best_conf = torch.where(take.unsqueeze(0), confidences, best_conf)
                best_len = torch.where(take, pred_len, best_len)

        return self._stringify(best_tokens, best_conf, best_len, eos, pad, L)

    def _stringify(self, tokens, confidences, pred_len, eos, pad, L):
        hyps, scores = [], []
        for i in range(tokens.size(1)):
            if pred_len is not None:
                n = int(pred_len[i].item())
            else:
                # termination = first decoded <eos>/<pad>; whole slate otherwise
                term = (tokens[:, i] == eos) | (tokens[:, i] == pad)
                nz = torch.nonzero(term)
                n = int(nz[0].item()) if nz.numel() else L
            seq = tokens[:n, i].tolist()
            hyps.append(self.label_encoder.stringify(seq))
            scores.append(float(confidences[:max(n, 1), i].mean().item()))
        return hyps, scores

    def predict_beam(self, *args, **kwargs):
        raise NotImplementedError(
            "Beam search is not applicable to MaskedCharacterDecoder "
            "(non-autoregressive); use predict_max (iterative refinement).")
