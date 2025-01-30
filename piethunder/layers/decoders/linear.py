"""Largely taken from pie.models.decoder.LinearDecoder: https://github.com/emanjavacas/pie/blob/master/pie/models/decoder.py"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from piethunder.layers import initialization


class LinearDecoder(nn.Module):
    """
    Simple Linear Decoder that outputs a probability distribution
    over the vocabulary

    Parameters
    ===========
    label_encoder : LabelEncoder
    in_features : int, input dimension
    """
    def __init__(
            self,
            label_encoder,
            in_features,
            loss_ignore_index=None
    ):
        super().__init__()

        self.label_encoder = label_encoder

        # nll weight
        nll_weight = torch.ones(len(label_encoder))
        nll_weight[label_encoder.get_pad()] = 0.
        self.register_buffer('nll_weight', nll_weight)

        # build and initialize decoder
        self.decoder = nn.Linear(in_features, len(label_encoder))
        initialization.init_linear(self.decoder)

        # set loss indexes to ignore
        if loss_ignore_index is not None:
            self.loss_ignore_index = loss_ignore_index
        else:
            self.loss_ignore_index = self.label_encoder.get_pad()

    def forward(self, enc_outs):
        return self.decoder(enc_outs)

    def loss(self, logits, targets):
        loss = F.cross_entropy(
            logits.view(-1, len(self.label_encoder)),
            targets.view(-1),
            weight=self.nll_weight, reduction="mean",
            ignore_index=self.loss_ignore_index)

        return loss

    def predict(self, enc_outs, lengths):
        """
        Parameters
        ==========
        enc_outs : torch.tensor(seq_len x batch x hidden_size)
        """
        probs = F.softmax(self.decoder(enc_outs), dim=-1)
        probs, preds = torch.max(probs.transpose(0, 1), dim=-1)
        output_probs, output_preds = [], []
        for idx, length in enumerate(lengths.tolist()):
            output_preds.append(
                self.label_encoder.inverse_transform(preds[idx])[:length])
            output_probs.append(probs[idx].tolist())

        return output_preds, output_probs
