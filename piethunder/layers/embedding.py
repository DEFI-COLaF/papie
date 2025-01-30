"""Largely taken from pie.models.embedding: https://github.com/emanjavacas/pie/blob/0ca4311a57b2439994e5fcdc02f4d008ee268a9c/pie/models/embedding.py"""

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
        self.embedding_dim = embedding_dim * 2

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
        # Embed
        char = self.emb(char)

        # RNN
        # Sort by sequence lengths (i.e. word lengths) - required for pack_padded_sequence()
        _, sort = torch.sort(nchars, descending=True)
        _, unsort = sort.sort()  # unsort will be used later to restore original order of the batch (i.e. word order)
        char, nchars = char[:, sort], nchars[sort]

        # Pass through the RNN
        # outs = bidirectional output of all timesteps (seq_len, batch, emb_dim * 2)??
        # emb = final hidden state from all layers and directions (num_layers * 2, batch, emb_dim)??
        hidden = None
        outs, emb = self.rnn(
            nn.utils.rnn.pack_padded_sequence(char, nchars.cpu()),
            hidden
        )
        if self.rnn.__name__ == "LSTM":  # emb out is a tuple (h_n, c_n) for LSTM, only h_n for GRU
            emb = emb[0]

        # Convert output back into a padded tensor
        outs, _ = nn.utils.rnn.pad_packed_sequence(outs)

        # Restore original order
        # (max_seq_len x batch * nwords x emb_dim)
        outs, emb = outs[:, unsort], emb[:, unsort]

        # Extract the last layer
        # (layers * 2 x batch x hidden) -> (layers x 2 x batch x hidden)
        emb = emb.view(self.num_layers, 2, len(nchars), -1)
        # use only last layer
        emb = emb[-1]

        # Merge forward/backward hidden states
        # (2 x batch x hidden) - > (batch x 2 * hidden)
        emb = emb.transpose(0, 1).contiguous().view(len(nchars), -1)

        # Reshape in 3D at sentence-level
        # (batches of sentences=word sequences whereas input was batches of words=char sequences)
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

