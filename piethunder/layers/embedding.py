"""Largely taken from pie.models.embedding: https://github.com/emanjavacas/pie/blob/0ca4311a57b2439994e5fcdc02f4d008ee268a9c/pie/models/embedding.py"""

from collections import OrderedDict

import torch
from torch import nn

from piethunder.layers import initialization
from piethunder.utils import torch_utils


class WordEmbedding(nn.Module):
    """Module for word embeddings"""
    def __init__(
            self,
            num_embeddings,
            embedding_dim,
            label_encoder,
            dropout=0.0
    ):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.wemb = nn.Embedding(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            padding_idx=label_encoder.get_pad()
        )
        initialization.init_embeddings(self.wemb)

        self.label_encoder = label_encoder
        self.dropout = dropout

    def forward(self, word):
        if self.training and self.dropout:
            word = self.word_dropout(word)
        return self.wemb(word)

    def word_dropout(self, inp):
        """
        Drop input words based on frequency

        Originally, this method was in pie.torch_utils
        """
        # (seq_len x batch)
        seq_len, batch = inp.size()
        # get batch of word frequencies
        mask = torch.tensor(
            [[self.label_encoder.freqs[self.label_encoder.inverse_table[inp[i, j].item()]]
              for j in range(batch)] for i in range(seq_len)]
        ).float().to(inp.device)
        # compute bernoulli mask
        # PyTorch 1.2 and 1.3 :
        #   - Deprecated masked_fill_ used with int.
        #   - Mask should be booleans in general
        mask = (1 - torch.bernoulli(mask / (self.dropout + mask))).bool()
        # don't drop padding
        mask.masked_fill_(inp.eq(self.label_encoder.get_pad()).bool(), 0)
        # set words to unknowns
        return inp.masked_fill(mask, self.label_encoder.get_unk())


class RNNEmbedding(nn.Module):
    """
    Create module with 1 Embeddings layer followed with a bidirectional RNN-like module (1+ layer(s))
    """
    def __init__(
            self,
            num_embeddings,
            embedding_dim,
            padding_idx=None,
            num_layers=1,
            dropout=0.0,
            cell="GRU"
    ):
        self.num_embeddings = num_embeddings
        self.num_layers = num_layers
        self.embedding_dim = embedding_dim * 2  # bidirectional
        super().__init__()

        # Optional inference-time cache mapping a word's char-id tuple to its
        # (per-word embedding, per-char states). Disabled by default; only used
        # for inference (the char encoding is a pure function of the char ids).
        self._cache = None
        self._cache_maxsize = 0

        self.emb = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
        initialization.init_embeddings(self.emb)

        self.rnn = getattr(nn, cell)(
            embedding_dim,
            embedding_dim,
            bidirectional=True,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0
        )
        initialization.init_rnn(self.rnn, scheme="xavier_uniform")

    def enable_cache(self, maxsize=100000):
        """Enable the inference char-embedding cache (e.g. for serving)."""
        self._cache = OrderedDict()
        self._cache_maxsize = maxsize

    def disable_cache(self):
        self._cache = None
        self._cache_maxsize = 0

    def clear_cache(self):
        if self._cache is not None:
            self._cache.clear()

    def _encode_words(self, char, nchars):
        """Run the char BiRNN over each word column (no sentence padding).

        Returns
        =======
        emb : tensor(total_words x 2 * hidden), per-word summary (last hidden)
        outs : tensor(max_char_len x total_words x 2 * hidden), per-char states
        """
        nwords = char.size(1)
        # Embed
        char = self.emb(char)

        # RNN
        # Sort by sequence lengths (i.e. word lengths) - required for pack_padded_sequence()
        _, sort = torch.sort(nchars, descending=True)
        _, unsort = sort.sort()  # restores original (word) order afterwards
        char, nchars = char[:, sort], nchars[sort]

        # Pass through the RNN. Standard nn.LSTM/GRU here (also covers the
        # INT8-quantized variants, which are not nn.RNNBase subclasses but
        # accept a PackedSequence just the same).
        hidden = None
        outs, emb = self.rnn(
            nn.utils.rnn.pack_padded_sequence(char, nchars.cpu()),
            hidden
        )
        if isinstance(emb, tuple):  # (h_n, c_n) for LSTM, only h_n for GRU
            emb = emb[0]

        # Convert output back into a padded tensor
        outs, _ = nn.utils.rnn.pad_packed_sequence(outs)

        # Restore original order
        # (max_seq_len x total_words x emb_dim)
        outs, emb = outs[:, unsort], emb[:, unsort]

        # Extract the last layer
        # (layers * 2 x batch x hidden) -> (layers x 2 x batch x hidden)
        emb = emb.view(self.num_layers, 2, nwords, -1)
        # use only last layer
        emb = emb[-1]

        # Merge forward/backward hidden states
        # (2 x batch x hidden) - > (batch x 2 * hidden)
        emb = emb.transpose(0, 1).contiguous().view(nwords, -1)

        return emb, outs

    def _encode_words_cached(self, char, nchars):
        """Cache-aware variant of ``_encode_words``.

        The char encoding is a pure function of a word's char ids, so identical
        word-forms are encoded once: cache misses (deduplicated) are run through
        the BiRNN, the rest is reassembled from the cache. Produces output
        identical to ``_encode_words``.
        """
        cache = self._cache
        nchars_list = nchars.tolist()
        keys = [tuple(char[:n, j].tolist()) for j, n in enumerate(nchars_list)]

        # gather the (deduplicated) cache misses
        miss_cols, seen = [], set()
        for j, key in enumerate(keys):
            if key not in cache and key not in seen:
                seen.add(key)
                miss_cols.append(j)

        if miss_cols:
            idx = torch.tensor(miss_cols, dtype=torch.int64, device=char.device)
            emb_miss, outs_miss = self._encode_words(char[:, idx], nchars[idx])
            for i, j in enumerate(miss_cols):
                n = nchars_list[j]
                cache[keys[j]] = (emb_miss[i].clone(), outs_miss[:n, i].clone())
            while len(cache) > self._cache_maxsize:
                cache.popitem(last=False)

        # reassemble the full batch from the cache
        sample = next(iter(cache.values()))[0]
        out_len = max(nchars_list)
        emb = torch.zeros(
            (len(keys), self.embedding_dim), dtype=sample.dtype, device=sample.device)
        outs = torch.zeros(
            (out_len, len(keys), self.embedding_dim),
            dtype=sample.dtype, device=sample.device)
        for j, key in enumerate(keys):
            word_emb, word_outs = cache[key]
            cache.move_to_end(key)  # LRU: mark as recently used
            emb[j] = word_emb
            outs[:word_outs.size(0), j] = word_outs

        return emb, outs

    def forward(self, char, nchars, nwords):
        """
        Forward pass of the RNNEmbedding module.

        Parameters
        ===========
        char : torch.Tensor
            Tensor of shape ((longest_word x) batch_words) containing the character indices
            for each word in the batch.
        nchars : torch.Tensor
            Tensor of shape (batch_words,) representing the number of characters per word.
        nwords : torch.Tensor
            Tensor of shape (batch_sentences,) representing the number of words per sentence.

        Returns
        =======
        emb : torch.Tensor
            Tensor of shape (longest_sentence, batch_sentences, 2 * hidden_dim) containing
            the final word embeddings, where longest_sentence = max(nwords).
        outs : torch.Tensor
            Tensor of shape (longest_word, batch_words, 2 * hidden_dim) containing
            the character-level RNN outputs, where longest_word = max(nchars).
        """
        if self._cache is None:
            emb, outs = self._encode_words(char, nchars)
        else:
            emb, outs = self._encode_words_cached(char, nchars)

        # Reshape in 3D at sentence-level
        # (batch x 2 * hidden) -> (nwords x batch x 2 * hidden)
        emb = torch_utils.pad_flat_batch(emb, nwords, maxlen=max(nwords).item())

        return emb, outs


class PIEEmbedding(nn.Module):
    """Embedding module consisting of an optional word embedding layer and a mandatory RNNEmbedding module"""
    def __init__(self, wemb_embedding, cemb_rnn_embedding):
        # TODO Docstring + typing
        super().__init__()
        self.wemb = wemb_embedding
        self.cemb_rnn = cemb_rnn_embedding

        self.embedding_dim = 0
        if self.wemb is not None:
            self.embedding_dim += self.wemb.embedding_dim
        self.embedding_dim += self.cemb_rnn.embedding_dim

    def forward(self, word, wlen, char, clen):
        # TODO Add docstring
        wemb, cemb, cemb_outs = None, None, None

        if self.wemb is not None:
            wemb = self.wemb(word)

        # cemb_outs: (seq_len x batch x emb_dim)
        cemb, cemb_outs = self.cemb_rnn(char, clen, wlen)

        if wemb is None:
            emb = cemb
        else:
            # Concatenate
            emb = torch.cat([wemb, cemb], dim=-1)

        return emb, (wemb, cemb, cemb_outs)

