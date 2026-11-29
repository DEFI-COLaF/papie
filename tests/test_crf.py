"""CRFDecoder (ported from PaPie): loss and Viterbi against brute-force enumeration, wiring into the model, converter."""
import itertools

import pytest
import torch

from piethunder.data.label_encoder import MultiLabelEncoder
from piethunder.layers.decoders import CRFDecoder, LinearDecoder
from piethunder.model import PIEModel
from piethunder.scripts.convert_papie import convert_tasks, remap_state_dict
from piethunder.utils.task import Task

SENTS = [(["a", "b", "c"], {"pos": ["X", "Y", "Z"]}), (["a", "b"], {"pos": ["Y", "X"]})]


def make(vocab_tags=("X", "Y", "Z")):
    tasks = [Task(name="pos", level="token", decoder="crf")]
    mle = MultiLabelEncoder(tasks=tasks, word_min_freq=1, char_min_freq=1)
    mle.fit(SENTS)
    return mle, tasks


def brute_score(dec, em, path, with_edges=True):
    s = sum(em[t, y] for t, y in enumerate(path)) + sum(dec.transition[a, b] for a, b in zip(path, path[1:]))
    if with_edges:
        s = s + dec.start_transition[path[0]] + dec.end_transition[path[-1]]
    return s


def test_loss_matches_brute_force_with_padding():
    mle, _ = make()
    torch.manual_seed(0)
    dec = CRFDecoder(mle.tasks["pos"], 5)
    V, pad = len(mle.tasks["pos"]), mle.tasks["pos"].get_pad()
    em = torch.log_softmax(torch.randn(3, 2, V), -1)                 # (T, B, V)
    gold = [[2, 3, 4], [3, 2]]                                         # second sentence has length 2
    targets = torch.tensor([[2, 3], [3, 2], [4, pad]])
    loss = dec.loss(em, targets)
    expected = []
    for b, g in enumerate(gold):
        L = len(g)
        logZ = torch.logsumexp(torch.stack([brute_score(dec, em[:L, b], p)
                                            for p in itertools.product(range(V), repeat=L)]), 0)
        expected.append(logZ - brute_score(dec, em[:L, b], g))
    assert torch.allclose(loss, torch.stack(expected).mean(), atol=1e-4)


def test_viterbi_matches_brute_force():
    mle, _ = make()
    torch.manual_seed(1)
    dec = CRFDecoder(mle.tasks["pos"], 5)
    V = len(mle.tasks["pos"])
    em = torch.randn(4, V)
    path, score = dec.viterbi(em)
    best = max(itertools.product(range(V), repeat=4), key=lambda p: float(brute_score(dec, em, list(p), with_edges=False)))
    assert path == list(best)
    assert score == pytest.approx(float(brute_score(dec, em, list(best), with_edges=False)), abs=1e-4)


def test_decoder_in_the_model_and_is_a_linear_head():
    mle, tasks = make()
    model = PIEModel(label_encoder=mle, tasks={t.name: t for t in tasks}, wemb_dim=0, cemb_dim=8, cemb_layers=1,
                     sent_layers=1, sent_hidden_size=8, include_lm=False, rnn_cell="GRU", dropout=0.0)
    dec = model.decoders["pos"]
    assert isinstance(dec, CRFDecoder) and isinstance(dec, LinearDecoder)
    assert "nll_weight" not in dec.state_dict() and "transition" in dec.state_dict()
    out = dec(torch.randn(3, 2, 16))
    assert out.shape == (3, 2, len(mle.tasks["pos"]))
    assert torch.allclose(out.exp().sum(-1), torch.ones(3, 2), atol=1e-5)          # log-softmax emissions
    preds, _ = dec.logits_to_preds(out, torch.tensor([3, 2]), decode=False)
    assert [len(p) for p in preds] == [3, 2]


def test_converter_accepts_token_crf_and_renames_projection():
    assert convert_tasks([{"name": "POS", "level": "token", "decoder": "crf"}])[0]["decoder"] == "crf"
    with pytest.raises(ValueError):
        convert_tasks([{"name": "lemma", "level": "char", "decoder": "crf"}])
    sd = {"POS_decoder.projection.weight": torch.zeros(2, 2), "POS_decoder.transition": torch.zeros(2, 2),
          "encoder.rnn.0.weight_ih_l0": torch.zeros(1)}
    inner = remap_state_dict(sd)
    assert "POS_decoder.decoder.weight" in inner and "POS_decoder.projection.weight" not in inner
    assert "POS_decoder.transition" in inner
