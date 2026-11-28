"""Frozen T5 teacher: per-word byte-span states from plain (un-prompted) sentences."""

import torch

from piethunder.layers.soter import BYTE_OFFSET, EOS_ID, PAD_ID, SPACE_ID


def span_index(sent_or_row, starts, ends):
    """Flat gather indices for many ``[start, end)`` spans at once.

    ``sent_or_row``/``starts``/``ends`` are 1-D tensors (one entry per span). Returns
    ``(span_id, row, pos)`` with one entry per covered position, in span order, so
    ``hidden[row, pos]`` concatenates every span's states with a single gather instead
    of a Python loop of tiny slices."""
    n = ends - starts
    span_id = torch.repeat_interleave(torch.arange(len(n), device=n.device), n)
    first = torch.cumsum(n, 0) - n
    offs = torch.arange(int(n.sum()), device=n.device) - torch.repeat_interleave(first, n)
    return span_id, sent_or_row[span_id], starts[span_id] + offs


class TeacherEncoder:
    """Wraps a frozen ``T5EncoderModel`` (decoder discarded).

    ``word_states(sentences, layers)`` encodes each sentence as
    ``" ".join(words)`` bytes (+ ``</s>``) and returns, per requested hidden-state
    layer, the flat concatenation of every word's byte-span states in
    sentence-major word order -- the same order/length as the student's target
    spans, which makes the two byte-aligned 1:1.

    ``layers`` index ``hidden_states`` (0 = embeddings, ``num_layers`` = final).
    """

    def __init__(self, model_name, device="cuda", dtype=torch.bfloat16):
        from transformers import T5EncoderModel
        self.model = T5EncoderModel.from_pretrained(model_name, dtype=dtype).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        self.hidden_size = self.model.config.d_model
        self.num_layers = self.model.config.num_layers

    @torch.no_grad()
    def word_states(self, sentences, layers):
        seqs, spans = [], []  # spans: (sent_idx, start, end) per word
        for s_idx, words in enumerate(sentences):
            ids = []
            for w_i, w in enumerate(words):
                if w_i:
                    ids.append(SPACE_ID)
                start = len(ids)
                ids.extend(b + BYTE_OFFSET for b in w.encode("utf-8"))
                spans.append((s_idx, start, len(ids)))
            ids.append(EOS_ID)
            seqs.append(ids)
        L = max(map(len, seqs))
        input_ids = torch.full((len(seqs), L), PAD_ID, dtype=torch.int64)
        attn = torch.zeros_like(input_ids)
        for i, s in enumerate(seqs):
            input_ids[i, :len(s)] = torch.tensor(s)
            attn[i, :len(s)] = 1
        out = self.model(input_ids=input_ids.to(self.device), attention_mask=attn.to(self.device),
                         output_hidden_states=True)
        t = torch.tensor(spans, device=self.device)  # (W, 3): sentence, start, end
        _, row, pos = span_index(t[:, 0], t[:, 1], t[:, 2])
        return {l: out.hidden_states[l][row, pos].float() for l in layers}
