"""Ported from pie.models.decoder.AttentionalDecoder:
https://github.com/emanjavacas/pie/blob/master/pie/models/decoder.py

Char-level seq2seq decoder with attention, used for lemmatization. Submodule
names (``nll_weight`` buffer, ``embs``, ``rnn``, ``attn``, ``proj``) are kept
identical to PaPie so converted ``state_dict`` keys line up. The greedy
``predict_max`` inference path is ported verbatim (it already keeps per-step
results on-device and stringifies once); ``predict_beam`` is not ported (no
Beam search in papie yet).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_packed_sequence as unpack

from papie.layers import initialization
from papie.layers.attention import Attention
from papie.utils import torch_utils
from papie.utils.constants import TINY


class AttentionalDecoder(nn.Module):
    """
    Decoder using attention over the entire input sequence

    Parameters
    ===========
    label_encoder : LabelEncoder of the task
    in_dim : int, embedding dimension of the task.
        It should be the same as the corresponding encoder to ensure that weights
        can be shared.
    hidden_size : int, hidden size of the encoder, decoder and attention modules.
    context_dim : int (optional), dimensionality of additional context vectors
    """
    def __init__(self, label_encoder, in_dim, hidden_size, dropout=0.0,
                 # rnn
                 num_layers=1, cell='LSTM', init_rnn='default',
                 # attention
                 scorer='general',
                 # sentence context
                 context_dim=0):

        self.label_encoder = label_encoder
        self.context_dim = context_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.init_rnn = init_rnn
        super().__init__()

        if label_encoder.get_eos() is None or label_encoder.get_bos() is None:
            raise ValueError("AttentionalDecoder needs <eos> and <bos>")

        # nll weight
        nll_weight = torch.ones(len(label_encoder))
        nll_weight[label_encoder.get_pad()] = 0.
        self.register_buffer('nll_weight', nll_weight)
        # emb
        self.embs = nn.Embedding(len(label_encoder), in_dim)
        # rnn
        self.rnn = getattr(nn, cell)(in_dim + context_dim, hidden_size,
                                     num_layers=num_layers,
                                     dropout=dropout if num_layers > 1 else 0)
        self.attn = Attention(hidden_size)
        self.proj = nn.Linear(hidden_size, len(label_encoder))

        self.init()

    def init(self):
        # embeddings
        initialization.init_embeddings(self.embs)
        # rnn
        initialization.init_rnn(self.rnn, scheme=self.init_rnn)
        # linear
        initialization.init_linear(self.proj)

    def forward(self, targets, lengths, enc_outs, src_lengths, context=None):
        """
        Decoding routine for training. Returns the logits corresponding to
        the targets for the `loss` method. Takes care of padding.
        """
        targets, lengths = targets[:-1], lengths - 1
        embs = self.embs(targets)

        if self.context_dim > 0:
            if context is None:
                raise ValueError("Contextual Decoder needs `context`")
            # (seq_len x batch x emb_dim) + (batch x context_dim)
            embs = torch.cat(
                [embs, context.unsqueeze(0).repeat(embs.size(0), 1, 1)],
                dim=2)

        embs, unsort = torch_utils.pack_sort(embs, lengths)

        outs, _ = self.rnn(embs)
        outs, _ = unpack(outs)
        outs = outs[:, unsort]

        context, _ = self.attn(outs, enc_outs, src_lengths)

        return self.proj(context)

    def loss(self, logits, targets):
        """
        Compute loss from logits (output of forward)

        Parameters
        ===========
        logits : tensor(seq_len x batch x vocab)
        targets : tensor(seq_len x batch)
        """
        targets = targets[1:]  # remove <bos> from targets

        loss = F.cross_entropy(
            logits.view(-1, len(self.label_encoder)), targets.view(-1),
            weight=self.nll_weight, reduction="mean",
            ignore_index=self.label_encoder.get_pad())

        # FIXME: normalize loss to be word-level

        return loss

    def predict_max(self, enc_outs, lengths,
                          max_seq_len=20, bos=None, eos=None,
                          context=None):
        """
        Decoding routine for inference with step-wise argmax procedure

        Parameters
        ===========
        enc_outs : tensor(src_seq_len x batch x hidden_size)
        context : tensor(batch x hidden_size), optional
        """
        eos = eos or self.label_encoder.get_eos()
        bos = bos or self.label_encoder.get_bos()
        hidden, batch, device = None, enc_outs.size(1), enc_outs.device
        inp = torch.zeros(batch, dtype=torch.int64, device=device) + bos
        hyps = []
        final_scores = torch.zeros(batch, dtype=torch.float64, device=device)

        # As we go, we'll reduce the tensor size by popping finished prediction
        #  To keep adding new characters to the right words, we
        #  store and keep updated a Tensor where Tensor Index -> Batch Original ID
        #  where Batch Original ID is the Word ID (batch_size = number of words)
        tensor_to_original_batch_indexes = torch.tensor(
            list(range(batch)),
            dtype=torch.int64,
            device=device
        )  # Tensor(batch_size)

        for _ in range(max_seq_len):

            # Prepare input
            #    Context is NEVER changed after the method has been called
            emb = self.embs(inp)  # Tensor(batch_size x emb_size)
            if context is not None:
                emb = torch.cat([emb, context], dim=1)  # Tensor(batch_size x (emb_size+context_size))

            # Run rnn
            emb = emb.unsqueeze(0)  # Tensor(1 x batch_size x emb size(+context))

            # hidden is gonna be reused by the next iteration
            #   outs is specific to the current run
            outs, hidden = self.rnn(emb, hidden)
            # Hidden : Tensor(1 x batch_size x emb_size)

            outs, _ = self.attn(outs, enc_outs, lengths)
            outs = self.proj(outs).squeeze(0)

            # Get logits
            probs = F.log_softmax(outs, dim=1)

            # Sample and accumulate
            #  Score are the probabilities
            #  Inp are the new characters (as int) we are adding to our predictions
            score, inp = probs.max(1)  # (Tensor(batch_size, dtype=float), Tensor(batch_size, dtype=int))

            # We create a mask of value that are not ending the string
            non_eos = (inp != eos)  # Tensor(batch_size, dtype=bool)

            # Using this mask, we retrieve the Indexes of items that are not EOS
            #  nonzero() returns a 2D Tensor where each row is an index
            #  not equal to 0. It can be use as a (mask) selector for other tensors (see below)
            keep = torch.nonzero(non_eos).squeeze(1)  # Tensor(dtype=int)

            # We prepare a sequence output made of EOS which we'll fill with predictions
            #   torch.full() takes size as tuple for first argument, filling value as second
            seq_output = torch.full((batch, ), eos, device=device, dtype=torch.int64)

            # We replace the value at indexes *tensor_to_original_batch_indexes* by the prediction
            #   of current sequence output
            seq_output[tensor_to_original_batch_indexes] = inp

            # We set the score where we have EOS predictions as 0
            score[inp == eos] = 0
            # So that we can add the score to finale scores
            final_scores[tensor_to_original_batch_indexes] += score.to(final_scores.dtype)

            # We add this new output to the final hypothesis (stays on device;
            # stringified once after the loop to avoid per-step CPU syncs)
            hyps.append(seq_output)

            # If there nothing else than EOS, it's the end of the prediction time
            if non_eos.sum() == 0:
                break

            # Otherwise, we update the tensor_to_batch_indexes by transferring
            #   the current associated index with the new indexes
            tensor_to_original_batch_indexes = tensor_to_original_batch_indexes[keep]

            # We use the Tensor of indexes that are not EOS to filter out
            #   Elements of the batch that are EOS.
            #   inp, context, lengths are all Tensor(batch_size x ....)
            #   so we filter them at the first dimension
            inp = inp[keep]
            if context is not None:
                context = context[keep]
            lengths = lengths[keep]

            # However, hidden is 3D (Tensor(1 x batch_size x _)
            #   So we filter at the second dimension directly
            if isinstance(hidden, tuple):  # LSTM
                hidden = tuple([hid[:, keep, :] for hid in hidden])
            else:  # GRU
                hidden = hidden[:, keep, :]

            # enc_outs is Tensor(max_seq_len x batch x hidden_size)
            #   Seq_len is supposed to be equal to max(lengths),
            #     but if the maximum length is popped, it is not in sync anymore.
            #   In order to keep wording, we remove extra dimension if lengths.max() has changed.
            # We then update the first (max_seq_len) and second (batch_size) dimensions accordingly.
            max_seq_len = lengths.max()
            enc_outs = enc_outs[:max_seq_len, keep, :]

        # (max_seq_len x batch) -> per-word list of char ids, stringified once
        hyps = torch.stack(hyps, dim=0).t().tolist()
        hyps = [self.label_encoder.stringify(hyp) for hyp in hyps]
        final_scores = [s / (len(hyp) + TINY) for s, hyp in zip(final_scores.tolist(), hyps)]

        return hyps, final_scores

    # -- single autoregressive step + beam search ------------------------------

    def _init_hidden(self, enc_outs, src_lengths):
        """Initial RNN state for free-running decoding (``None`` = zeros). Subclasses
        override it (e.g. source-conditioned init)."""
        return None

    def _step(self, inp, hidden, enc_outs, src_lengths, context, source_ids=None):
        """One decode step -> ``(log_probs (batch x vocab), hidden, weights)``.
        Same signature as ``AdvancedAttentionalDecoder._step`` (which overrides it
        with the copy mixture), so ``predict_beam`` serves both."""
        emb = self.embs(inp)
        if self.context_dim > 0:
            if context is None:
                raise ValueError("Contextual Decoder needs `context`")
            emb = torch.cat([emb, context], dim=1)
        dec_out, hidden = self.rnn(emb.unsqueeze(0), hidden)
        attn_out, weights = self.attn(dec_out, enc_outs, src_lengths)
        out = F.log_softmax(self.proj(attn_out).squeeze(0), dim=-1)
        return out, hidden, weights

    @staticmethod
    def _reorder_hidden(hidden, flat_idx):
        if hidden is None:
            return None
        if isinstance(hidden, tuple):  # LSTM
            return tuple(h.index_select(1, flat_idx) for h in hidden)
        return hidden.index_select(1, flat_idx)

    @torch.no_grad()
    def predict_beam(self, enc_outs, lengths, beam_size=5, max_seq_len=20,
                     bos=None, eos=None, context=None, source_ids=None,
                     length_penalty=0.0):
        """
        Beam search. Keeps the ``beam_size`` best partial lemmas of every word
        (ranked by summed log-prob), expanding all words and beams as one batch.

        A finished beam (it emitted <eos>) stays in the beam with a frozen score
        (it can only "continue" with <eos> at cost 0), so finished and unfinished
        hypotheses compete directly. ``length_penalty`` = alpha divides the final
        score by ``len ** alpha`` (0 = raw log-prob, the exact joint probability).
        With alpha = 0 the search stops as soon as every word's best beam is
        finished: scores only decrease, so no unfinished beam can overtake it.

        ``beam_size=1`` returns the same lemmas as ``predict_max``. Returns
        ``(hyps, scores)`` like it (score = log-prob per generated char, <eos> step
        included, as in ``AdvancedAttentionalDecoder.predict_max``; the plain
        ``predict_max`` leaves that step out of its score).
        """
        eos = eos or self.label_encoder.get_eos()
        bos = bos or self.label_encoder.get_bos()
        K = int(beam_size)
        _, B, _ = enc_outs.shape
        device = enc_outs.device
        V = len(self.label_encoder)
        if not 1 <= K <= V:
            raise ValueError(f"beam_size must be in [1, {V}], got {K}")

        hidden = self._init_hidden(enc_outs, lengths)
        # every word becomes K consecutive rows (row = word * K + beam)
        enc_outs = enc_outs.repeat_interleave(K, dim=1)
        lengths = lengths.repeat_interleave(K, dim=0)
        if context is not None:
            context = context.repeat_interleave(K, dim=0)
        if source_ids is not None:
            source_ids = source_ids.repeat_interleave(K, dim=1)
        if hidden is not None:
            rows = torch.arange(B, device=device).repeat_interleave(K)
            hidden = self._reorder_hidden(hidden, rows)

        inp = torch.full((B * K,), bos, dtype=torch.int64, device=device)
        scores = torch.zeros(B, K, dtype=torch.float32, device=device)
        scores[:, 1:] = -float('inf')  # one live beam at start, else K identical copies
        done = torch.zeros(B, K, dtype=torch.bool, device=device)
        hist = torch.empty(B, K, 0, dtype=torch.int64, device=device)
        word_base = (torch.arange(B, device=device) * K).unsqueeze(1)  # (B, 1)
        frozen = torch.full((V,), -float('inf'), device=device)
        frozen[eos] = 0.

        for t in range(max_seq_len):
            lp, hidden, _ = self._step(inp, hidden, enc_outs, lengths, context, source_ids)
            lp = lp.float().view(B, K, V)
            lp = torch.where(done.unsqueeze(-1), frozen, lp)
            scores, idx = (scores.unsqueeze(-1) + lp).view(B, K * V).topk(K, dim=1)
            prev, tok = idx // V, idx % V                          # parent beam, new symbol
            hist = torch.cat(
                [hist.gather(1, prev.unsqueeze(-1).expand(-1, -1, t)), tok.unsqueeze(-1)], dim=2)
            done = done.gather(1, prev) | (tok == eos)
            hidden = self._reorder_hidden(hidden, (prev + word_base).reshape(-1))
            inp = tok.reshape(-1)
            if bool(done.all()) or (length_penalty == 0 and bool(done[:, 0].all())):
                break

        # length of each hypothesis = symbols up to and including the first <eos>
        is_eos = hist == eos
        first_eos = torch.where(is_eos.any(2), is_eos.float().argmax(2) + 1,
                                torch.full_like(hist[..., 0], hist.size(2)))
        final = scores / first_eos.clamp(min=1).float().pow(length_penalty) \
            if length_penalty else scores
        best = final.argmax(1)
        rng = torch.arange(B, device=device)
        best_hist = hist[rng, best].tolist()
        best_scores = scores[rng, best].double().tolist()
        hyps = [self.label_encoder.stringify(h) for h in best_hist]
        return hyps, [s / (len(h) + TINY) for s, h in zip(best_scores, hyps)]
