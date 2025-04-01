"""Inspired from pie.models.encoder: https://github.com/emanjavacas/pie/blob/0ca4311a57b2439994e5fcdc02f4d008ee268a9c/pie/models/encoder.py"""
import torch
import torch.nn as nn

from piethunder.layers import initialization
from piethunder.utils import torch_utils


class RNNEncoder(nn.Module):
    """Sentence-level RNN Encoder with one or multiple layers"""

    def __init__(
            self,
            in_size,
            hidden_size,
            num_layers=1,
            dropout=0.0,
            cell='GRU'
    ):
        """Build and initialize layers of RNN encoder"""
        super().__init__()

        self.in_size = in_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cell = cell
        self.dropout = dropout

        rnn = []
        for layer in range(self.num_layers):
            rnn_inp_size = self.in_size if layer == 0 else self.hidden_size * 2
            rnn_layer = getattr(nn, cell)(  # TODO batch_first=False ?
                rnn_inp_size,
                hidden_size,
                bidirectional=True
            )
            initialization.init_rnn(rnn_layer, scheme='xavier_uniform')
            rnn.append(rnn_layer)
        self.rnn = nn.ModuleList(rnn)

    def forward(self, inp, lengths, hidden=None):

        if hidden is None:
            hidden = [
                torch_utils.init_hidden_for(
                    inp, 2, 1, self.hidden_size, self.cell, add_init_jitter=False)
                for _ in range(len(self.rnn))]

        _, sort = torch.sort(lengths, descending=True)
        _, unsort = sort.sort()
        inp = nn.utils.rnn.pack_padded_sequence(inp[:, sort], lengths[sort].cpu())
        outs, hiddens = [], []

        for layer, rnn in enumerate(self.rnn):
            # apply dropout only in between layers (not on the output)
            if layer > 0:
                inp, lengths = nn.utils.rnn.pad_packed_sequence(inp)
                inp = torch_utils.sequential_dropout(inp, self.dropout, self.training)
                inp = nn.utils.rnn.pack_padded_sequence(inp, lengths.cpu())
            # run layer
            louts, lhidden = rnn(inp, hidden[layer])
            # unpack
            louts_, _ = nn.utils.rnn.pad_packed_sequence(louts)
            outs.append(louts_[:, unsort])
            if isinstance(lhidden, tuple):
                lhidden = lhidden[0][:, unsort, :], lhidden[1][:, unsort, :]
            else:
                lhidden = lhidden[:, unsort, :]
            hiddens.append(lhidden)
            # recur
            inp = louts

        return outs
