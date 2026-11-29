"""Linear-chain CRF token decoder, ported from PaPie (``pie.models.decoder.CRFDecoder``).

A subclass of :class:`LinearDecoder` so every place that handles token heads (forward, loss, prediction, metrics) keeps
working. Differences from the softmax head:

* ``forward`` returns log-softmax emission scores (as PaPie does), shape (seq_len, batch, vocab);
* ``loss`` is the mean over sentences of ``log Z - score(gold)`` (PaPie's definition); the padding mask is derived from
  the targets (padding label), so ``loss(logits, targets)`` keeps the signature of the linear head;
* ``logits_to_preds`` runs Viterbi over emissions + ``transition``. Like PaPie, the learned start/end transitions are
  used in the loss only; they add a constant to every path and PaPie leaves them out at prediction, so we do too.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from piethunder.layers.decoders.linear import LinearDecoder


class CRFDecoder(LinearDecoder):
    decode_edges = False      # Viterbi with the learned start/end transitions (off = PaPie's behaviour)

    def __init__(self, label_encoder, in_features, loss_ignore_index=None):
        super().__init__(label_encoder, in_features, loss_ignore_index=loss_ignore_index)
        self._buffers.pop("nll_weight", None)      # the CRF loss has no class weights (and PaPie has no such buffer)
        vocab = len(label_encoder)
        self.transition = nn.Parameter(torch.empty(vocab, vocab))
        self.start_transition = nn.Parameter(torch.empty(vocab))
        self.end_transition = nn.Parameter(torch.empty(vocab))
        nn.init.xavier_normal_(self.transition)
        nn.init.normal_(self.start_transition)
        nn.init.normal_(self.end_transition)

    def forward(self, enc_outs):
        return F.log_softmax(super().forward(enc_outs), dim=-1)

    # -- training ---------------------------------------------------------------------------------------------
    def partition(self, logits, mask):
        """log Z per sentence. logits (T, B, V), mask (T, B) float."""
        seq_len, batch, vocab = logits.size()
        Z = self.start_transition.view(1, vocab) + logits[0]
        for t in range(1, seq_len):
            scores = Z.view(batch, vocab, 1) + logits[t].view(batch, 1, vocab) + self.transition.view(1, vocab, vocab)
            Z_t = torch.logsumexp(scores, dim=1)
            m = mask[t].view(batch, 1)
            Z = Z_t * m + Z * (1 - m)
        return torch.logsumexp(Z + self.end_transition.view(1, vocab), dim=-1)

    def score(self, logits, mask, targets):
        """Score of the gold path per sentence."""
        seq_len, batch, _ = logits.size()
        score = self.start_transition.index_select(0, targets[0])
        for t in range(seq_len - 1):
            cur, nxt = targets[t], targets[t + 1]
            trans = self.transition[cur, nxt]
            emit = logits[t].gather(1, cur.view(batch, 1)).squeeze(1)
            score = score + trans * mask[t + 1] + emit * mask[t]
        # emissions of t < T-1 were added in the loop (masked); the last padded position is added here, masked
        last_idx = (mask.sum(0).long() - 1).clamp(min=0)
        last_tag = targets.gather(0, last_idx.view(1, batch)).squeeze(0)
        last_emit = logits[-1].gather(1, last_tag.view(batch, 1)).squeeze(1)
        return score + self.end_transition.index_select(0, last_tag) + last_emit * mask[-1]

    def loss(self, logits, targets):
        mask = (targets != self.loss_ignore_index).float()
        return torch.mean(self.partition(logits, mask) - self.score(logits, mask, targets))

    # -- prediction -------------------------------------------------------------------------------------------
    def viterbi(self, emissions, edges=False):
        """Best tag path of one sentence: emissions (L, V) -> (list of ids, score). ``edges`` adds the learned
        start/end transitions (the exact MAP of the trained CRF); off by default, as in PaPie's predict."""
        trans = self.transition.detach()
        scores = [emissions[0] + (self.start_transition.detach() if edges else 0)]
        back = []
        for t in range(1, emissions.size(0)):
            best, idx = torch.max(scores[-1].unsqueeze(-1) + trans, dim=0)
            scores.append(emissions[t] + best)
            back.append(idx)
        score, tag = torch.max(scores[-1] + (self.end_transition.detach() if edges else 0), dim=0)
        path = [int(tag)]
        for idx in reversed(back):
            path.append(int(idx[path[-1]]))
        path.reverse()
        return path, float(score)

    @torch.no_grad()
    def logits_to_preds(self, logits, lengths, decode=True):
        out_preds, out_probs = [], []
        for b, length in enumerate(lengths.tolist()):
            path, _ = self.viterbi(logits[:length, b], edges=self.decode_edges)
            ids = torch.tensor(path, dtype=torch.long)
            out_preds.append(self.label_encoder.inverse_transform(ids) if decode else ids)
            out_probs.append(path)
        return out_preds, out_probs
