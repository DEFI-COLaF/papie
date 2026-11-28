"""Largely taken from pie.models.embedding: https://github.com/emanjavacas/pie/blob/0ca4311a57b2439994e5fcdc02f4d008ee268a9c/pie/models/embedding.py"""

import unicodedata
from collections import OrderedDict

import torch
from torch import nn

from piethunder.layers import initialization
from piethunder.layers.soter import SoterEmbedding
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


class ByT5Embedding(nn.Module):
    """Frozen ByT5 (HuggingFace) source encoder, a drop-in replacement for
    ``RNNEmbedding``.

    Encodes each sentence's raw bytes *contextually* (the whole sentence at
    once, so every byte attends over the full sentence) with the **first
    ``num_layers`` encoder blocks** of a frozen ByT5, then derives the per-word
    representations the rest of the model expects:

    - ``emb``  : ``(longest_sentence_words, batch_sentences, output_dim)`` -- a
      masked mean-pool of each word's byte states (feeds the sentence encoder or,
      with the encoder bypassed, the decoders directly).
    - ``outs`` : ``(longest_word_bytes, batch_words, output_dim)`` -- the per-byte
      states sliced per word, for the lemma decoder's cross-attention.
    - ``src_lengths`` : ``(batch_words,)`` -- per-word byte length (replaces the
      char lengths for the decoder's attention masking / length head).

    ByT5 maps a UTF-8 byte ``b`` to id ``b + 3`` (``pad=0, eos=1, unk=2``). The
    byte ids and per-word spans are built manually (not via the tokenizer) so the
    byte->word alignment is exact. The frozen ByT5 weights are **not** saved in
    our checkpoint (re-loaded from HF at construction); only the trainable
    projection head is. Context-dependent, so the inference cache does not apply.
    """

    # ByT5 byte vocabulary offset and reserved ids.
    _PAD_ID = 0
    _EOS_ID = 1
    _BYTE_OFFSET = 3
    _SPACE_ID = 32 + 3  # space byte (0x20) -> id 35

    def __init__(self, model_name="google/byt5-small", num_layers=1,
                 output_dim=400, dropout=0.0, normalization=None):
        super().__init__()
        from transformers import T5EncoderModel  # lazy: optional dependency

        # Unicode normalisation applied to raw_words before byte encoding (e.g. NFD
        # for comma-project/normalization-byt5-small, which was trained on NFD).
        self.normalization = normalization

        self.model_name = model_name
        self.num_layers = num_layers
        self.embedding_dim = output_dim

        byt5 = T5EncoderModel.from_pretrained(model_name)
        # keep only the first ``num_layers`` encoder blocks
        byt5.encoder.block = byt5.encoder.block[:num_layers]
        byt5.config.num_layers = num_layers
        for p in byt5.parameters():
            p.requires_grad_(False)
        byt5.eval()
        self.byt5 = byt5

        byt5_hidden = byt5.config.d_model
        # trainable adaptation head (truncated T5 states aren't final-depth scaled)
        self.proj = nn.Linear(byt5_hidden, output_dim)
        self.norm = nn.LayerNorm(output_dim)
        self.drop = nn.Dropout(dropout)

    def train(self, mode=True):
        # keep the frozen ByT5 in eval mode (no dropout) regardless of the
        # parent module's train/eval state.
        super().train(mode)
        self.byt5.eval()
        return self

    def enable_cache(self, maxsize=100000):
        import warnings
        warnings.warn("ByT5Embedding encodes per-sentence (context-dependent); "
                      "the char-embedding cache is not applicable and stays off.")

    def disable_cache(self):
        pass

    # -- checkpoint: exclude the frozen ByT5 weights -------------------------

    def state_dict(self, *args, **kwargs):
        sd = super().state_dict(*args, **kwargs)
        for k in [k for k in sd if ".byt5." in f".{k}"]:
            del sd[k]
        return sd

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # ByT5 is frozen and rebuilt from HF in __init__, so it is absent from
        # saved checkpoints. Re-inject its current weights so strict loading
        # doesn't flag them as missing.
        for k, v in self.byt5.state_dict().items():
            state_dict.setdefault(f"{prefix}byt5.{k}", v)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    # -- forward -------------------------------------------------------------

    def _build_byte_inputs(self, raw_words, device):
        """Build padded ByT5 byte ids + attention mask for each sentence and the
        flat (sentence-major) list of per-word ``(sent_idx, start, end)`` byte
        spans."""
        seqs, word_index = [], []
        for s_idx, words in enumerate(raw_words):
            ids = []
            for w_i, w in enumerate(words):
                if self.normalization:
                    w = unicodedata.normalize(self.normalization, w)
                if w_i > 0:
                    ids.append(self._SPACE_ID)
                start = len(ids)
                ids.extend(b + self._BYTE_OFFSET for b in w.encode("utf-8"))
                word_index.append((s_idx, start, len(ids)))
            ids.append(self._EOS_ID)
            seqs.append(ids)

        # pad on the CPU and upload once (per-row uploads are far slower)
        max_len = max(len(s) for s in seqs)
        cpu = torch.full((len(seqs), max_len), self._PAD_ID, dtype=torch.int64)
        lens = torch.tensor([len(s) for s in seqs], dtype=torch.int64)
        for i, s in enumerate(seqs):
            cpu[i, :len(s)] = torch.tensor(s, dtype=torch.int64)
        input_ids = cpu.to(device)
        attn = (torch.arange(max_len) < lens[:, None]).to(device, torch.int64)
        return input_ids, attn, word_index

    def forward(self, raw_words, nwords):
        """raw_words: List[List[str]] (sentence-major). nwords: (batch_sentences,).

        Returns ``(emb, outs, src_lengths)`` -- see the class docstring."""
        device = nwords.device
        input_ids, attn, word_index = self._build_byte_inputs(raw_words, device)

        with torch.no_grad():
            hidden = self.byt5(input_ids=input_ids,
                               attention_mask=attn).last_hidden_state
        proj = self.drop(self.norm(self.proj(hidden)))  # (B, max_len, output_dim)

        # vectorised per-word pooling / slicing (no per-word Python loop on the GPU)
        sent = torch.tensor([w[0] for w in word_index], device=device)
        start = torch.tensor([w[1] for w in word_index], device=device)
        end = torch.tensor([w[2] for w in word_index], device=device)
        n = end - start
        n_eff = n.clamp(min=1)  # an empty word keeps one (zero) state
        T = int(n_eff.max().item())
        ar = torch.arange(T, device=device)[None, :]
        idx = (start[:, None] + ar).clamp(max=proj.size(1) - 1)
        keep = (ar < n[:, None]).to(proj.dtype)  # (W, T)
        gathered = proj[sent[:, None], idx] * keep[:, :, None]  # (W, T, d)
        emb_flat = gathered.sum(1) / n.clamp(min=1)[:, None].to(proj.dtype)
        outs = gathered.transpose(0, 1).contiguous()  # (T, W, d)
        src_lengths = n_eff.to(torch.int64)
        emb = torch_utils.pad_flat_batch(emb_flat, nwords, maxlen=int(nwords.max().item()))
        return emb, outs, src_lengths


class PIEEmbedding(nn.Module):
    """Embedding module consisting of an optional word embedding layer and a
    mandatory char-level module (``RNNEmbedding`` or ``ByT5Embedding``)."""
    def __init__(self, wemb_embedding, cemb_rnn_embedding, candidates=None):
        # TODO Docstring + typing
        super().__init__()
        self.wemb = wemb_embedding
        self.cemb_rnn = cemb_rnn_embedding
        # optional CandidateFeatures (piethunder.lexicon): external lemma/POS candidates
        self.candidates = candidates

        self.embedding_dim = 0
        if self.wemb is not None:
            self.embedding_dim += self.wemb.embedding_dim
        self.embedding_dim += self.cemb_rnn.embedding_dim

    def forward(self, word, wlen, char, clen, raw_words=None):
        # TODO Add docstring
        wemb, cemb, cemb_outs = None, None, None

        if self.wemb is not None:
            wemb = self.wemb(word)

        # cemb_outs: (seq_len x batch x emb_dim); src_lengths: per-word source
        # (char or byte) lengths for the lemma decoder's attention masking.
        if isinstance(self.cemb_rnn, (ByT5Embedding, SoterEmbedding)):
            cemb, cemb_outs, src_lengths = self.cemb_rnn(raw_words, wlen)
        else:
            cemb, cemb_outs = self.cemb_rnn(char, clen, wlen)
            src_lengths = clen

        if wemb is None:
            emb = cemb
        else:
            # Concatenate
            emb = torch.cat([wemb, cemb], dim=-1)

        if self.candidates is not None:
            if raw_words is None:
                raise ValueError("candidate features need raw_words in the batch")
            emb, cemb_outs = self.candidates(emb, cemb_outs, src_lengths, raw_words, wlen)

        return emb, (wemb, cemb, cemb_outs, src_lengths)

