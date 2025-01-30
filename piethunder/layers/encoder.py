"""Inspired from pie.models.encoder: https://github.com/emanjavacas/pie/blob/0ca4311a57b2439994e5fcdc02f4d008ee268a9c/pie/models/encoder.py"""
import torch
import torch.nn as nn

from piethunder.layers import initialization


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
        self.in_size = in_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cell = cell
        self.dropout = dropout
        super().__init__()

        self.rnn = getattr(nn, cell)(
            in_size,
            hidden_size,
            bidirectional=True,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0
        )
        initialization.init_rnn(self.rnn, scheme='xavier_uniform')

    def forward(self, inp, lengths):

        # Sort by sequence lengths (i.e. word lengths) - required for pack_padded_sequence()
        _, sort = torch.sort(lengths, descending=True)
        _, unsort = sort.sort()  # unsort will be used later to restore original order of the batch (i.e. word order)
        inp = nn.utils.rnn.pack_padded_sequence(inp[:, sort], lengths[sort].cpu())

        # Pass through RNN
        hidden = None
        outs, _ = self.rnn(inp, hidden)

        # TODO Reformat outs ?

        return outs





