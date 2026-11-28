import unicodedata

import pytest
import torch

from piethunder.layers.soter import (
    BYTE_OFFSET, EOS_ID, ETGT_ID, SEP_ID, SPACE_ID, TGT_ID,
    SoterEmbedding, build_soter_prompt_ids,
)

TINY = {"d_model": 16, "d_kv": 4, "d_ff": 32, "num_layers": 1, "num_heads": 2}


def b(s):
    return [x + BYTE_OFFSET for x in s.encode("utf-8")]


def reference(words, i, ctx=8):
    left, right = " ".join(words[max(0, i - ctx):i]), " ".join(words[i + 1:i + 1 + ctx])
    return (b(" ".join(words[i])) + [SPACE_ID, SEP_ID, SPACE_ID] + b(left)
            + [SPACE_ID, TGT_ID, SPACE_ID] + b(words[i])
            + [SPACE_ID, ETGT_ID, SPACE_ID] + b(right) + [EOS_ID])


@pytest.mark.parametrize("i", [0, 1, 2])
def test_prompt_matches_reference(i):
    words = ["arma", "virumque", "cano"]
    ids, (s, e) = build_soter_prompt_ids(words, i, normalization="NFC")
    assert ids == reference(words, i)
    assert ids[s:e] == b(words[i])
    assert ids[s - 1] == SPACE_ID and ids[s - 2] == TGT_ID


def test_empty_left_gives_double_space():
    ids, _ = build_soter_prompt_ids(["a", "b"], 0, normalization="NFC")
    k = ids.index(SEP_ID)
    assert ids[k:k + 3] == [SEP_ID, SPACE_ID, SPACE_ID]


def test_no_space_letters_drops_prefix():
    ids, (s, e) = build_soter_prompt_ids(["a", "b"], 1, space_letters=False, normalization="NFC")
    assert SEP_ID not in ids and ids[s:e] == b("b")


def test_normalization_changes_bytes():
    w = ["é"]
    nfc, (s1, e1) = build_soter_prompt_ids(w, 0, normalization="NFC")
    nfd, (s2, e2) = build_soter_prompt_ids(w, 0, normalization="NFD")
    assert e1 - s1 == 2 and e2 - s2 == 3
    assert nfd[s2:e2] == b(unicodedata.normalize("NFD", "é"))


def test_truncation_drops_context_not_words():
    words = ["abcdefgh"] * 30
    ids, (s, e) = build_soter_prompt_ids(words, 15, max_bytes=120, normalization="NFC")
    assert len(ids) <= 120 and ids[s:e] == b("abcdefgh")


def test_pretrained_requires_nfc():
    with pytest.raises(ValueError):
        SoterEmbedding(soter_model_name="x", soter_init="pretrained", normalization="NFD")


@pytest.mark.parametrize("scope", ["target", "prompt"])
def test_embedding_contract(scope):
    m = SoterEmbedding(t5_config=TINY, output_dim=8, outs_scope=scope)
    raw = [["arma", "virum"], ["cano"]]
    emb, outs, lens = m(raw, torch.tensor([2, 1]))
    assert emb.shape == (2, 2, 8) and outs.shape[1:] == (3, 8)
    assert lens.shape == (3,) and outs.shape[0] == lens.max()
    if scope == "target":
        assert lens.tolist() == [4, 5, 4]


def test_chunking_invariance():
    torch.manual_seed(0)
    a = SoterEmbedding(t5_config=TINY, output_dim=8, encode_chunk_size=1).eval()
    c = SoterEmbedding(t5_config=TINY, output_dim=8, encode_chunk_size=64).eval()
    c.load_state_dict(a.state_dict())
    raw, n = [["arma", "virum", "cano"]], torch.tensor([3])
    assert torch.allclose(a(raw, n)[0], c(raw, n)[0], atol=1e-5)


def test_frozen_excluded_from_state_dict():
    m = SoterEmbedding(t5_config=TINY, output_dim=8, freeze=True)
    assert not any(".encoder." in f".{k}" for k in m.state_dict())
    m.load_state_dict(m.state_dict())
    assert all(not p.requires_grad for p in m.encoder.parameters())


@pytest.mark.parametrize("scope", ["target", "prompt"])
def test_vectorised_outputs_match_naive(scope):
    torch.manual_seed(0)
    m = SoterEmbedding(t5_config=TINY, output_dim=8, outs_scope=scope).eval()
    raw = [["arma", "virum", "cano"], ["Troiae", "qui"]]
    nw = torch.tensor([3, 2])
    emb, outs, lens = m(raw, nw)
    hidden, prompts, spans = m.encode_words(raw, nw.device)
    proj = m.norm(m.proj(hidden))
    for k, (s, e) in enumerate(spans):
        tgt = proj[k, s:e]
        st = tgt if scope == "target" else proj[k, :len(prompts[k])]
        assert lens[k] == st.size(0)
        assert torch.allclose(outs[:st.size(0), k], st, atol=1e-5)
        assert torch.all(outs[st.size(0):, k] == 0)
    flat = emb.transpose(0, 1)  # (batch, words, d)
    ref = proj[0, spans[0][0]:spans[0][1]].mean(0)
    assert torch.allclose(flat[0, 0], ref, atol=1e-5)
