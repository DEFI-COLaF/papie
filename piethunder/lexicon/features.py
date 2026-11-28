"""Categorical encoding of candidate (lemma, POS) readings as model features.

For each word and each source the features are ::

    [ POS multi-hot (|pos_vocab|) | stats (4) | hashed lemma bag (lemma_hash_dim) ]

stats = [log1p(#lemmas), log1p(#pos), unknown (no candidate), ambiguous (>1 lemma or POS)].
Rows are concatenated across sources and projected (zero-initialised, so training starts
exactly at the no-candidates model) to the embedding dimension, then *added* to the word
vector (``inject: emb``) and/or to every byte/char state of the word (``inject: outs``).
``dropout`` zeroes a word's candidates in training (so the model copes with missing /
wrong analyses; the row then looks like an unknown word).
"""
import zlib
from typing import List, Optional, Sequence

import torch
from torch import nn

from piethunder.lexicon.sources import build_source
from piethunder.utils import torch_utils

N_STATS = 4


class CandidateFeatures(nn.Module):
    def __init__(self, sources: Sequence, emb_dim: int, outs_dim: Optional[int] = None,
                 pos_vocab: Optional[List[str]] = None, inject: Sequence[str] = ("emb",),
                 lemma_hash_dim: int = 0, dropout: float = 0.0, lowercase: bool = False):
        super().__init__()
        if not sources:
            raise ValueError("candidates.sources must list at least one source")
        inject = list(inject)
        if not set(inject) <= {"emb", "outs"} or not inject:
            raise ValueError("candidates.inject must be a non-empty subset of ['emb', 'outs']")
        self.sources = [build_source(s) for s in sources]
        if pos_vocab is None:
            tags = set()
            for s in self.sources:
                tags |= set(s.pos_tags() or [])
            pos_vocab = sorted(tags)
        self.pos_vocab = list(pos_vocab)
        self.pos_index = {p: i for i, p in enumerate(self.pos_vocab)}
        self.lemma_hash_dim = lemma_hash_dim
        self.dropout = dropout
        self.lowercase = lowercase
        self.inject = inject
        self.block = len(self.pos_vocab) + N_STATS + lemma_hash_dim
        self.feature_dim = self.block * len(self.sources)
        self._rows = [dict() for _ in self.sources]  # form -> row (CPU tensor), per source
        self.proj_emb = nn.Linear(self.feature_dim, emb_dim) if "emb" in inject else None
        self.proj_outs = nn.Linear(self.feature_dim, outs_dim or emb_dim) if "outs" in inject else None
        for m in (self.proj_emb, self.proj_outs):
            if m is not None:
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    # --- featurisation ---------------------------------------------------

    def _row(self, k, form):
        cache = self._rows[k]
        row = cache.get(form)
        if row is None:
            cands = self.sources[k].candidates(form.lower() if self.lowercase else form)
            row = torch.zeros(self.block)
            P = len(self.pos_vocab)
            lemmas = {c.lemma for c in cands}
            tags = {c.pos for c in cands if c.pos is not None}
            for t in tags:
                if t in self.pos_index:
                    row[self.pos_index[t]] = 1.0
            row[P] = torch.log1p(torch.tensor(float(len(lemmas))))
            row[P + 1] = torch.log1p(torch.tensor(float(len(tags))))
            row[P + 2] = 0.0 if cands else 1.0
            row[P + 3] = 1.0 if (len(lemmas) > 1 or len(tags) > 1) else 0.0
            if self.lemma_hash_dim:
                for l in lemmas:
                    row[P + N_STATS + zlib.crc32(l.encode("utf8")) % self.lemma_hash_dim] = 1.0
            cache[form] = row
        return row

    def featurize(self, raw_words, device=None):
        """(N words, feature_dim), sentence-major flat order (same as the char/byte encoders)."""
        rows = []
        for sent in raw_words:
            for w in sent:
                rows.append(torch.cat([self._row(k, w) for k in range(len(self.sources))]))
        feats = torch.stack(rows) if rows else torch.zeros(0, self.feature_dim)
        feats = feats.to(device) if device is not None else feats
        if self.training and self.dropout > 0 and len(feats):
            drop = torch.rand(len(feats), device=feats.device) < self.dropout
            if drop.any():
                unk = torch.zeros(self.feature_dim, device=feats.device)
                for k in range(len(self.sources)):
                    unk[k * self.block + len(self.pos_vocab) + 2] = 1.0  # looks like an unknown word
                feats = torch.where(drop[:, None], unk[None, :], feats)
        return feats

    # --- injection ---------------------------------------------------------

    def forward(self, emb, cemb_outs, src_lengths, raw_words, wlen):
        """Return ``(emb, cemb_outs)`` with the candidate features added.

        ``emb`` is (words, batch, d) time-major; ``cemb_outs`` is (T, N flat words, d_outs)."""
        feats = self.featurize(raw_words, device=emb.device).to(emb.dtype)
        if self.proj_emb is not None:
            add = torch_utils.pad_flat_batch(self.proj_emb(feats), wlen, maxlen=emb.size(0))
            emb = emb + add
        if self.proj_outs is not None and cemb_outs is not None:
            T = cemb_outs.size(0)
            keep = (torch.arange(T, device=emb.device)[:, None] < src_lengths[None, :]).to(cemb_outs.dtype)
            cemb_outs = cemb_outs + self.proj_outs(feats).to(cemb_outs.dtype)[None] * keep[:, :, None]
        return emb, cemb_outs
