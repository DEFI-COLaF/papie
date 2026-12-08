"""Beam search for the attentional decoders: beam_size=1 == greedy, wider beams never score worse than narrower
ones on the model's own log-prob, exhaustive-search agreement on a tiny horizon, edge cases.

The decoders are trained for a few hundred steps on a toy copy task whose length is *uncertain* (the target drops
0-2 random trailing chars), so greedy and beam have real decisions to disagree about."""
import random

import pytest
import torch

from papie.data.label_encoder import LabelEncoder
from papie.layers.decoders.attentional import AttentionalDecoder
from papie.layers.decoders.advanced_attentional import AdvancedAttentionalDecoder

ALPHA, H = "abcde", 12
KINDS = ["plain", "copy", "init", "both"]


def make_le():
    le = LabelEncoder(level="char", name="lemma", eos=True, bos=True)
    le.add(list(ALPHA))
    le.compute_vocab()
    return le


def make_dec(le, kind, cell="LSTM"):
    torch.manual_seed(0)
    if kind == "plain":
        return AttentionalDecoder(le, in_dim=H, hidden_size=H, cell=cell)
    return AdvancedAttentionalDecoder(le, in_dim=H, hidden_size=H, cell=cell,
                                      use_copy=kind in ("copy", "both"), source_init=kind in ("init", "both"))


def sample(le, table, rng, n):
    """n random words -> (enc_outs, lengths, source_ids, gold targets (T x n), target lengths)."""
    words = ["".join(rng.choice(ALPHA) for _ in range(rng.randint(2, 6))) for _ in range(n)]
    src = max(len(w) for w in words)
    ids = torch.full((src, n), le.get_pad())
    for j, w in enumerate(words):
        ids[:len(w), j] = torch.tensor([le.table[c] for c in w])
    lengths = torch.tensor([len(w) for w in words])
    tgts = [w[:len(w) - rng.randint(0, 2)] if len(w) > 2 else w for w in words]
    T = max(len(t) for t in tgts) + 2
    tg = torch.full((T, n), le.get_pad())
    for j, t in enumerate(tgts):
        seq = [le.get_bos()] + [le.table[c] for c in t] + [le.get_eos()]
        tg[:len(seq), j] = torch.tensor(seq)
    return table[ids], lengths, ids, tg, torch.tensor([len(t) + 2 for t in tgts])


@pytest.fixture(scope="module", params=KINDS)
def trained(request):
    kind = request.param
    le = make_le()
    g = torch.Generator().manual_seed(0)
    table = torch.randn(len(le), H, generator=g)
    dec = make_dec(le, kind)
    opt = torch.optim.Adam(dec.parameters(), lr=0.01)
    rng = random.Random(0)
    dec.train()
    for _ in range(250):
        enc, lengths, ids, tg, tl = sample(le, table, rng, 48)
        kw = dict(source_ids=ids) if kind in ("copy", "both") else {}
        loss = dec.loss(dec(tg, tl, enc, lengths, **kw), tg)
        opt.zero_grad(); loss.backward(); opt.step()
    dec.eval()
    return kind, le, table, dec


def eval_batch(le, table, n=40, seed=123):
    enc, lengths, ids, _, _ = sample(le, table, random.Random(seed), n)
    return enc, lengths, ids


def seq_logprob(dec, le, enc, lengths, ids, i, text, T):
    """Independent teacher-forced log-prob of `text` (+ <eos> unless cut by T) for word i, alone and un-padded."""
    toks = ([le.table[c] for c in text] + [le.get_eos()])[:T]
    n = int(lengths[i])
    e, ln, sid = enc[:n, i:i + 1], lengths[i:i + 1], ids[:n, i:i + 1]
    hidden, inp, total = dec._init_hidden(e, ln), torch.tensor([le.get_bos()]), 0.0
    for tok in toks:
        out, hidden, _ = dec._step(inp, hidden, e, ln, None, sid)
        total += out[0, tok].item()
        inp = torch.tensor([tok])
    return total


def test_beam1_equals_greedy(trained):
    kind, le, table, dec = trained
    enc, lengths, ids = eval_batch(le, table)
    extra = dict(source_ids=ids) if kind in ("copy", "both") else {}
    greedy, gs = dec.predict_max(enc, lengths, max_seq_len=8, **extra)
    beam, bs = dec.predict_beam(enc, lengths, beam_size=1, max_seq_len=8, **extra)
    assert greedy == beam
    assert len({len(x) for x in greedy}) > 2                    # trained model: words end at different steps
    if kind != "plain":    # plain greedy leaves the <eos> step out of its score, beam (and Advanced) keep it
        assert gs == pytest.approx(bs, abs=1e-4)


def test_wider_beam_finds_higher_probability_lemmas(trained):
    kind, le, table, dec = trained
    enc, lengths, ids = eval_batch(le, table, n=80, seed=7)
    extra = dict(source_ids=ids) if kind in ("copy", "both") else {}
    T, mean = 8, {}
    for k in (1, 2, 4, 8):
        hyps, _ = dec.predict_beam(enc, lengths, beam_size=k, max_seq_len=T, **extra)
        mean[k] = sum(seq_logprob(dec, le, enc, lengths, ids, i, h, T) for i, h in enumerate(hyps)) / len(hyps)
    assert mean[2] >= mean[1] - 1e-5 and mean[4] >= mean[2] - 1e-5 and mean[8] >= mean[4] - 1e-5
    assert mean[8] > mean[1]                                    # strictly better on at least some words


def test_full_width_beam_is_exhaustive_on_tiny_horizon(trained):
    """With a beam as wide as the vocab and T=2 decoding steps, the search is exhaustive over every 2-step
    sequence: it must return the true argmax of the model's own distribution."""
    kind, le, table, dec = trained
    enc, lengths, ids = eval_batch(le, table, n=12, seed=9)
    extra = dict(source_ids=ids) if kind in ("copy", "both") else {}
    hyps, _ = dec.predict_beam(enc, lengths, beam_size=len(le), max_seq_len=2, **extra)
    syms = [c for c in ALPHA]
    cands = [""] + syms + [a + b for a in syms for b in syms]
    for i, h in enumerate(hyps):
        best = max(seq_logprob(dec, le, enc, lengths, ids, i, c, 2) for c in cands)
        assert seq_logprob(dec, le, enc, lengths, ids, i, h, 2) == pytest.approx(best, abs=1e-4)


def test_length_penalty_favours_longer_hypotheses(trained):
    kind, le, table, dec = trained
    enc, lengths, ids = eval_batch(le, table, n=60, seed=11)
    extra = dict(source_ids=ids) if kind in ("copy", "both") else {}
    raw, _ = dec.predict_beam(enc, lengths, beam_size=6, max_seq_len=8, **extra)
    norm, _ = dec.predict_beam(enc, lengths, beam_size=6, max_seq_len=8, length_penalty=1.0, **extra)
    assert len(raw) == len(norm) == 60
    assert sum(map(len, norm)) >= sum(map(len, raw))


@pytest.mark.parametrize("kind,cell", [("plain", "GRU"), ("both", "GRU"), ("init", "LSTM")])
def test_context_and_gru_shapes(kind, cell):
    """Untrained smoke test: sentence context + GRU/LSTM hidden reordering run and honour batch/beam sizes."""
    le = make_le()
    torch.manual_seed(0)
    cls = AttentionalDecoder if kind == "plain" else AdvancedAttentionalDecoder
    kw = {} if kind == "plain" else dict(use_copy=kind == "both", source_init=kind in ("both", "init"))
    dec = cls(le, in_dim=H, hidden_size=H, cell=cell, context_dim=5, **kw).eval()
    n, src = 9, 6
    lengths = torch.randint(1, src + 1, (n,)); lengths[0] = src
    hyps, scores = dec.predict_beam(torch.randn(src, n, H), lengths, beam_size=3, max_seq_len=5,
                                    context=torch.randn(n, 5), source_ids=torch.randint(4, len(le), (src, n)))
    assert len(hyps) == len(scores) == n and all(len(h) <= 5 for h in hyps)


def test_bad_beam_size():
    le = make_le()
    dec = AttentionalDecoder(le, in_dim=H, hidden_size=H).eval()
    with pytest.raises(ValueError):
        dec.predict_beam(torch.randn(3, 2, H), torch.tensor([3, 2]), beam_size=len(le) + 1)


def test_greedy_is_the_default():
    """Beam search is opt-in: an untouched Task decodes greedily, and PIEModel.predict only calls predict_beam
    when `beam_size` > 1."""
    from papie.utils.task import Task
    t = Task(name="lemma", level="char", decoder="attentional", eos=True, bos=True)
    assert t.beam_size == 1 and t.beam_length_penalty == 0.0
    import inspect
    from papie.model import PIEModel
    src = inspect.getsource(PIEModel.predict)
    assert "beam > 1" in src and src.index("beam > 1") < src.index("decoder.predict_beam(") < src.index("decoder.predict_max(")
