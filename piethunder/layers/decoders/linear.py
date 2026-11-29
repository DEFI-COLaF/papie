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
    hidden_size : int, if >0 a hidden layer (Linear -> GELU -> Dropout) precedes the
        output projection (a 2-layer head). The output layer stays ``self.decoder`` so
        label-wise weight transfer keeps working.
    dropout : float, dropout inside the hidden layer
    """
    def __init__(
            self,
            label_encoder,
            in_features,
            loss_ignore_index=None,
            hidden_size=0,
            dropout=0.0
    ):
        super().__init__()

        self.label_encoder = label_encoder

        # nll weight
        nll_weight = torch.ones(len(label_encoder))
        nll_weight[label_encoder.get_pad()] = 0.
        self.register_buffer('nll_weight', nll_weight)

        # build and initialize decoder
        self.hidden = None
        out_in = in_features
        if hidden_size and hidden_size > 0:
            self.hidden = nn.Sequential(
                nn.Linear(in_features, hidden_size), nn.GELU(), nn.Dropout(dropout))
            initialization.init_linear(self.hidden[0])
            out_in = hidden_size
        self.decoder = nn.Linear(out_in, len(label_encoder))
        initialization.init_linear(self.decoder)

        # set loss indexes to ignore
        if loss_ignore_index is not None:
            self.loss_ignore_index = loss_ignore_index
        else:
            self.loss_ignore_index = self.label_encoder.get_pad()

    def forward(self, enc_outs):
        if self.hidden is not None:
            enc_outs = self.hidden(enc_outs)
        return self.decoder(enc_outs)

    def loss(self, logits, targets):
        loss = F.cross_entropy(
            logits.view(-1, len(self.label_encoder)),
            targets.view(-1),
            weight=self.nll_weight, reduction="mean",
            ignore_index=self.loss_ignore_index)

        return loss

    def logits_to_preds(self, logits, lengths, decode=True):
        """

        :param logits: torch.tensor output of self.forward() (batch x seq_len x vocab)?  # TODO Check shape
        :param lengths: torch.tensor(batch,): length of each sequence of the batch (to ignore padding)
        :return:
        """
        # Compute softmax
        probs = F.softmax(logits, dim=-1)

        # Get max and argmax values
        probs, preds = torch.max(probs.transpose(0, 1), dim=-1)

        # Decode and strip padding
        output_probs, output_preds = [], []
        for idx, length in enumerate(lengths.tolist()):
            pred_stripped = preds[idx, :length]  # [1, 2, 1, 1, 3, PAD_idx, PAD_idx, PAD_idx] -> [1, 2, 1, 1, 3]
            if decode:
                pred_decoded = self.label_encoder.inverse_transform(pred_stripped)
                output_preds.append(pred_decoded)
            else:
                output_preds.append(pred_stripped)
            output_probs.append(pred_stripped.tolist())

        return output_preds, output_probs

    def decode_preds(self, preds):
        """

        :param preds: list of tensors (batch of predictions)
        :return: list of decoded (string) predictions
        """
        decoded_preds = []
        for sample in preds:
            decoded = self.label_encoder.inverse_transform(sample)
            decoded_preds.append(decoded)
        return decoded_preds

    def predict(self, enc_outs, lengths):
        """
        Parameters
        ==========
        enc_outs : torch.tensor(seq_len x batch x hidden_size): output logits of the previous layer
        lengths: torch.tensor(batch,): length of each sequence of the batch (to ignore padding)
        """
        logits = self(enc_outs)
        output_preds, output_probs = self.logits_to_preds(logits, lengths)
        return output_preds, output_probs
