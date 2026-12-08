import json

import pytest
import torch

from papie.layers.embedding import PIEEmbedding, RNNEmbedding
from papie.layers.soter import SoterEmbedding
from papie.lexicon import (CachedSource, Candidate, CandidateFeatures, CandidateSource,
                                DictionarySource, build_source)
from papie.lexicon.sources import CallableSource

TINY = {"d_model": 16, "d_kv": 4, "d_ff": 32, "num_layers": 1, "num_heads": 2}
TSV = "token\tlemma\tpos\narma\tarma\tNOMcom\narma\tarmo\tVER\nvirum\tvir\tNOMcom\nCano\tcano\tVER\n"


class Fake(CandidateSource):
    def candidates(self, form):
        return [Candidate("x", "A"), Candidate("y", "B")] if form == "arma" else []

    def pos_tags(self):
        return ["A", "B"]


def test_dictionary_source(tmp_path):
    p = tmp_path / "d.tsv"; p.write_text(TSV)
    d = DictionarySource(str(p))
    assert {(c.lemma, c.pos) for c in d.candidates("arma")} == {("arma", "NOMcom"), ("armo", "VER")}
    assert d.candidates("zzz") == []
    assert d.candidates("cano")[0].lemma == "cano"
    assert d.pos_tags() == ["NOMcom", "VER"]
    assert DictionarySource(str(p), min_count=2).candidates("arma") == []


def test_cached_source_persists(tmp_path):
    calls = []

    class S(Fake):
        def candidates(self, form):
            calls.append(form); return super().candidates(form)
    c = CachedSource(S(), str(tmp_path / "c.json"))
    c.candidates("arma"); c.candidates("arma")
    assert calls == ["arma"]
    c.save()
    c2 = CachedSource(S(), str(tmp_path / "c.json"))
    assert c2.candidates("arma")[1].pos == "B" and calls == ["arma"]


def test_build_source_from_config(tmp_path):
    p = tmp_path / "d.tsv"; p.write_text(TSV)
    s = build_source({"name": "dictionary", "path": str(p)})
    assert s.candidates("virum")[0].lemma == "vir"
    s2 = build_source({"class_path": "tests.test_candidates.Fake"})
    assert s2.pos_tags() == ["A", "B"]
    with pytest.raises(ValueError):
        build_source({"name": "nope"})


def test_features_encoding():
    f = CandidateFeatures([Fake()], emb_dim=4, lemma_hash_dim=8, inject=["emb"])
    rows = f.featurize([["arma", "zzz"]])
    assert rows.shape == (2, f.feature_dim) == (2, 2 + 4 + 8)
    assert rows[0, :2].tolist() == [1.0, 1.0]            # POS multi-hot
    assert rows[0, 4 + 2].item() == 0.0 and rows[0, 2 + 3].item() == 1.0  # known, ambiguous
    assert rows[1, 2 + 2].item() == 1.0 and rows[1, :2].sum() == 0       # unknown word


def test_candidate_dropout_looks_unknown():
    f = CandidateFeatures([Fake()], emb_dim=4, dropout=1.0)
    f.train()
    r = f.featurize([["arma"]])
    assert r[0, :2].sum() == 0 and r[0, 2 + 2] == 1.0
    f.eval()
    assert f.featurize([["arma"]])[0, :2].sum() == 2


def _soter_embedding(inject):
    soter = SoterEmbedding(t5_config=TINY, output_dim=8, outs_scope="target")
    feats = CandidateFeatures([Fake()], emb_dim=8, outs_dim=8, inject=inject)
    return soter, PIEEmbedding(None, soter, candidates=feats), feats


@pytest.mark.parametrize("inject", [["emb"], ["outs"], ["emb", "outs"]])
def test_zero_init_is_identity_then_changes(inject):
    soter, emb, feats = _soter_embedding(inject)
    soter.eval(); raw = [["arma", "virum"], ["cano"]]; wl = torch.tensor([2, 1])
    base = soter(raw, wl)
    out, (_, _, outs, lens) = emb(None, wl, None, None, raw_words=raw)
    assert torch.allclose(out, base[0]) and torch.allclose(outs, base[1])  # zero-init == baseline
    for m in (feats.proj_emb, feats.proj_outs):
        if m is not None:
            torch.nn.init.normal_(m.weight, std=1.0)
    out2, (_, _, outs2, _) = emb(None, wl, None, None, raw_words=raw)
    if "emb" in inject:
        assert not torch.allclose(out2, base[0])
        assert torch.allclose(out2[1, 1], base[0][1, 1])  # padded slot (sentence 2, word 2) untouched? zero feats
    if "outs" in inject:
        assert not torch.allclose(outs2, base[1])
        pad = torch.arange(outs2.size(0))[:, None] >= lens[None, :]
        assert torch.all(outs2.transpose(0, 1)[pad.T] == base[1].transpose(0, 1)[pad.T])  # padding untouched


def test_candidates_need_raw_words():
    _, emb, _ = _soter_embedding(["emb"])
    with pytest.raises(Exception):
        emb(None, torch.tensor([1]), None, None, raw_words=None)


def test_rnn_embedding_with_candidates_and_gradients():
    rnn = RNNEmbedding(20, 6, padding_idx=0, dropout=0.0, num_layers=1, cell="GRU")
    feats = CandidateFeatures([Fake()], emb_dim=rnn.embedding_dim, outs_dim=rnn.embedding_dim,
                              inject=["emb", "outs"])
    pe = PIEEmbedding(None, rnn, candidates=feats)
    char = torch.randint(1, 20, (4, 3)); clen = torch.tensor([4, 3, 2]); wl = torch.tensor([2, 1])
    emb, (_, _, outs, _) = pe(None, wl, char, clen, raw_words=[["arma", "x"], ["y"]])
    (emb.sum() + outs.sum()).backward()
    assert feats.proj_emb.weight.grad is not None and feats.proj_outs.weight.grad.abs().sum() > 0



# ----------------------------------------------------------------------------- Ikelos source (ikelos itself is mocked)
class _An:
    def __init__(self, lemma, pos, stemtype=""):
        self.lemma, self.pos, self.stemtype = lemma, pos, stemtype


def _fake_ikelos(table):
    import types
    m = types.ModuleType("ikelos")

    def analyze(form):
        if form == "boom":
            raise RuntimeError("unanalysable")
        return table.get(form, [])
    m.analyze = analyze
    return m


TAGS = [["^noun", ["NOUN", "ADJ"]], ["^verb", ["VERB", "AUX"]], ["^indeclinable article", "DET"],
        ["^indeclinable prep", "ADP"], ["^indeclinable", ["ADV", "PART"]]]


def test_ikelos_source_with_an_optional_tag_map(monkeypatch):
    import sys
    table = {"ἐράω": [_An("ἐράω1", "verb"), _An("ἐράω2", "verb")], "τὰ": [_An("ὁ", "indeclinable", "article")],
             "ἐν": [_An("ἐν", "indeclinable", "prep")], "μέν": [_An("μέν", "indeclinable", "particle")],
             "λόγος": [_An("λόγος", "noun", "os_ou")]}
    monkeypatch.setitem(sys.modules, "ikelos", _fake_ikelos(table))
    from papie.lexicon import IkelosSource
    s = IkelosSource(tag_map=TAGS)
    got = {(c.lemma, c.pos) for c in s.candidates("ἐράω")}
    assert got == {("ἐράω", "VERB"), ("ἐράω", "AUX")}                       # homograph digits stripped, duplicates merged
    assert [(c.lemma, c.pos) for c in s.candidates("τὰ")] == [("ὁ", "DET")]
    assert [(c.lemma, c.pos) for c in s.candidates("ἐν")] == [("ἐν", "ADP")]
    assert {c.pos for c in s.candidates("μέν")} == {"ADV", "PART"}            # stem class decides for indeclinables
    assert {c.pos for c in s.candidates("λόγος")} == {"NOUN", "ADJ"}
    assert s.candidates("unknown") == [] and s.candidates("boom") == []       # no analysis / an exception -> no candidates
    assert s.pos_tags() == ["ADJ", "ADP", "ADV", "AUX", "DET", "NOUN", "PART", "VERB"]


def test_ikelos_source_from_config_and_export_rules(monkeypatch):
    import sys
    from papie import hub
    monkeypatch.setitem(sys.modules, "ikelos", _fake_ikelos({}))
    src = build_source({"name": "ikelos", "tag_map": TAGS, "cache_path": None})
    assert src.pos_tags() and src.candidates("x") == []
    pub = hub.public_candidates({"sources": [{"name": "ikelos", "tag_map": TAGS, "cache_path": "runs/c.json"}]})
    assert "cache_path" not in pub["sources"][0] and hub.PACKAGES["ikelos"].startswith("ikelos @ git+https://github.com/jmyerston/ikelos@")
    assert hub.pip_line([hub.PACKAGES["ikelos"], "pycollatinus"]).startswith("pip install 'ikelos @ git+")   # quoted: it has spaces


def test_ikelos_native_labels_without_a_tag_map(monkeypatch):
    import sys
    table = {"τὰ": [_An("ὁ", "indeclinable", "article")], "ἦν": [_An("εἰμί", "verb"), _An("εἰμί", "verb")],
             "λόγος": [_An("λόγος", "noun", "os_ou")]}
    monkeypatch.setitem(sys.modules, "ikelos", _fake_ikelos(table))
    from papie.lexicon import IkelosSource
    s = IkelosSource()                                                   # no tag_map: the native labels are the features
    assert [(c.lemma, c.pos) for c in s.candidates("τὰ")] == [("ὁ", "indeclinable article")]
    assert [(c.lemma, c.pos) for c in s.candidates("ἦν")] == [("εἰμί", "verb")]
    assert [(c.lemma, c.pos) for c in s.candidates("λόγος")] == [("λόγος", "noun")]     # stem class only for indeclinables
    f = CandidateFeatures([s], emb_dim=4, pos_vocab=["noun", "verb", "indeclinable article"])
    row = f.featurize([["τὰ", "λόγος", "zzz"]])
    assert row[0, 2] == 1.0 and row[1, 0] == 1.0 and row[2, :3].sum() == 0      # the vocabulary is the label set
