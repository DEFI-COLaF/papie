"""Pruned greedy decoding (finished words leave the batch) must equal the unpruned decode."""
import pytest
import torch

from piethunder.data.label_encoder import LabelEncoder
from piethunder.layers.decoders.advanced_attentional import AdvancedAttentionalDecoder

WORDS = ["cantar", "amava", "dwalhièr", "façò", "a", "bonamen", "lo"]


def make(use_copy, source_init, cell):
    le = LabelEncoder(level="char", name="lemma", eos=True, bos=True)
    le.add(WORDS)
    le.compute_vocab()
    torch.manual_seed(0)
    dec = AdvancedAttentionalDecoder(le, in_dim=8, hidden_size=8, cell=cell, use_copy=use_copy,
                                     source_init=source_init, context_dim=4).eval()
    return le, dec


def stop_at_own_length(dec, le):
    """An untrained model never emits <eos>, so force it: word i stops at step context[i, 0] (carried with the row,
    so it survives the pruning of other rows). Returns the list of batch sizes seen by each step."""
    orig, sizes, eos = dec._step, [], le.get_eos()
    state = {"t": 0}

    def step(inp, hidden, enc_outs, src_lengths, context, source_ids):
        out, hidden, w = orig(inp, hidden, enc_outs, src_lengths, context, source_ids)
        out = out.clone()
        out[:, eos] = torch.where(context[:, 0] <= state["t"], 1e4, -1e4)
        state["t"] += 1
        sizes.append(inp.size(0))
        return out, hidden, w
    dec._step = step
    return state, sizes


@pytest.mark.parametrize("use_copy,source_init,cell", [(True, True, "LSTM"), (False, False, "LSTM"),
                                                       (True, False, "GRU"), (False, True, "GRU")])
def test_pruned_equals_unpruned(use_copy, source_init, cell):
    le, dec = make(use_copy, source_init, cell)
    batch, src = 9, 7
    torch.manual_seed(1)
    enc = torch.randn(src, batch, 8)
    lengths = torch.tensor([7, 3, 5, 1, 7, 2, 4, 6, 3])        # unequal source lengths -> words finish at different steps
    context = torch.randn(batch, 4)
    context[:, 0] = torch.tensor([0, 3, 1, 5, 2, 8, 4, 1, 6]).float()      # step at which each word emits <eos>
    ids = torch.randint(4, len(le), (src, batch))
    kw = dict(max_seq_len=12, context=context, source_ids=ids)
    state, _ = stop_at_own_length(dec, le)
    a, sa = dec.predict_max(enc, lengths, prune=False, **kw)
    state["t"] = 0
    b, sb = dec.predict_max(enc, lengths, prune=True, **kw)
    assert a == b and sa == pytest.approx(sb, abs=1e-5)
    assert len({len(x) for x in a}) > 3                                    # words really ended at different steps


def test_pruning_actually_shrinks_the_batch():
    le, dec = make(True, True, "LSTM")
    state, sizes = stop_at_own_length(dec, le)
    torch.manual_seed(2)
    context = torch.randn(8, 4)
    context[:, 0] = torch.tensor([6, 1, 2, 6, 3, 1, 2, 6]).float()
    enc, lengths = torch.randn(6, 8, 8), torch.tensor([6, 1, 2, 6, 3, 1, 2, 6])
    hyps, _ = dec.predict_max(enc, lengths, max_seq_len=10, context=context,
                              source_ids=torch.randint(4, len(le), (6, 8)))
    assert sizes[0] == 8 and sizes == sorted(sizes, reverse=True) and sizes[-1] < 8
    assert len(sizes) == 7                                                 # stops once the longest word (6 chars + <eos>) is done
