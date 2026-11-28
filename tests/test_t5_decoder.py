import copy
import random

import pytest
import torch
from transformers import T5Config, T5EncoderModel

from piethunder.data.label_encoder import LabelEncoder
from piethunder.layers.decoders import AttentionalDecoder, T5LemmaDecoder
from piethunder.layers.embedding import ByT5Embedding
from piethunder.layers.soter import SoterEmbedding, build_soter_prompt_ids
from piethunder.pretrain import distill

SMALL = dict(d_model=16, d_kv=4, d_ff=32, num_layers=1, num_heads=2)


def byte_le(mask=False):
    le = LabelEncoder(level="char", encoding="byte", eos=True, bos=True, mask=mask)
    le.compute_vocab()
    return le


def batch_of(le, words):
    seqs = [[le.get_bos()] + [le.table[chr(b)] for b in w.encode()] + [le.get_eos()] for w in words]
    tg = torch.full((max(map(len, seqs)), len(seqs)), le.get_pad())
    for i, s in enumerate(seqs):
        tg[:len(s), i] = torch.tensor(s)
    return tg, torch.tensor([len(s) for s in seqs])


def make_decoder(le):
    return T5LemmaDecoder(le, memory_dim=8, d_model=16, d_kv=4, d_ff=32, num_layers=1, num_heads=2)


def test_overfits_and_greedy_decodes():
    torch.manual_seed(0)
    le, words = byte_le(), ["arma", "virum", "Troiae"]
    d = make_decoder(le)
    assert isinstance(d, AttentionalDecoder)
    tg, ln = batch_of(le, words)
    mem, sl = torch.randn(6, 3, 8), torch.tensor([6, 4, 3])
    opt = torch.optim.Adam(d.parameters(), lr=5e-3)
    for _ in range(250):
        loss = d.loss(d(tg, ln, mem, sl), tg)
        opt.zero_grad(); loss.backward(); opt.step()
    d.eval()
    hyps, scores = d.predict_max(mem, sl)
    assert [''.join(h) for h in hyps] == words and len(scores) == 3


def test_memory_padding_is_masked():
    torch.manual_seed(0)
    d = make_decoder(byte_le()).eval()
    tg, ln = batch_of(byte_le(), ["abc", "abc"])
    mem = torch.randn(5, 2, 8)
    sl = torch.tensor([3, 3])
    a = d(tg, ln, mem, sl)
    mem2 = mem.clone(); mem2[3:] = 99.0  # garbage beyond the valid length must not matter
    assert torch.allclose(a, d(tg, ln, mem2, sl), atol=1e-5)


def test_pretrained_roundtrip_and_vocab_guard(tmp_path):
    le = byte_le()
    d = make_decoder(le)
    d.save(str(tmp_path / "dec.pt"))
    d2 = make_decoder(le)
    d2.load_pretrained(str(tmp_path / "dec.pt"))
    assert all(torch.equal(a, b) for a, b in zip(d.state_dict().values(), d2.state_dict().values()))
    with pytest.raises(ValueError):  # a lemma task with <mask> has a different vocabulary
        make_decoder(byte_le(mask=True)).load_pretrained(str(tmp_path / "dec.pt"))


def test_masked_prompt_has_no_form_and_no_prefix():
    ids, (s, e) = build_soter_prompt_ids(["arma", "virum", "cano"], 1, mask_target=True, normalization="NFC")
    assert s == e  # empty target span
    assert 384 not in ids  # no <sep>/spelled prefix
    assert b"virum" not in bytes(i - 3 for i in ids if 3 <= i < 259)


def test_encode_masked_shapes():
    m = SoterEmbedding(t5_config=SMALL, output_dim=8)
    mem, lens, golds = m.encode_masked([["arma", "virum", "cano"]], [(0, 0), (0, 2)], "cpu")
    assert mem.shape[1:] == (2, 8) and lens.shape == (2,) and golds == ["arma", "cano"]


def test_joint_distill_checkpoint_feeds_t5_decoder(tmp_path):
    from tests.test_distill_embeddings import FakeTeacher, SENTS, TINY
    distill.TeacherEncoder = FakeTeacher
    cfg = copy.deepcopy(distill.DEFAULTS)
    cfg.update(t5_config=dict(TINY), teacher_layers=[1], device="cpu", amp=False, decoder_infill=True,
               student_output_dim=8, fill_words=4, decoder_cfg=dict(d_model=16, d_kv=4, d_ff=32, num_layers=1, num_heads=2))
    torch.manual_seed(0)
    m = distill.Distiller(cfg)
    rng = random.Random(0)
    loss, mt = m(SENTS, rng)
    assert "fill" in mt and loss.requires_grad
    loss.backward()
    assert any(p.grad is not None for p in m.decoder.parameters())
    assert any(p.grad is not None for p in m.student.encoder.parameters())  # encoder gets fill gradients too
    distill.save_student(m, cfg, str(tmp_path))
    d = T5LemmaDecoder(byte_le(), memory_dim=8, **cfg["decoder_cfg"])
    d.load_pretrained(str(tmp_path / "student_decoder.pt"))  # vocab + shape checks pass
    s = SoterEmbedding(t5_config=TINY, soter_init="checkpoint", checkpoint=str(tmp_path / "student.pt"),
                       head_checkpoint=str(tmp_path / "student_head.pt"), output_dim=8)
    assert torch.equal(s.proj.weight, m.student.proj.weight)  # the memory-space head round-trips
    ok, n = m.fill_exact(SENTS, rng)
    assert n > 0


def test_byt5_embedding_vectorised_matches_naive(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "tiny_t5"
    T5EncoderModel(T5Config(vocab_size=384, **SMALL)).save_pretrained(path)
    m = ByT5Embedding(model_name=str(path), num_layers=1, output_dim=8, normalization="NFD").eval()
    raw, nw = [["Ǽ", "ré", "cano"], ["arma"]], torch.tensor([3, 1])
    emb, outs, lens = m(raw, nw)
    # naive reference: the original per-word loops
    import unicodedata
    ids, attn, widx = m._build_byte_inputs([[unicodedata.normalize("NFD", w) for w in s] for s in raw], "cpu")
    with torch.no_grad():
        proj = m.norm(m.proj(m.byt5(input_ids=ids, attention_mask=attn).last_hidden_state))
    flat = emb.transpose(0, 1)  # (sentences, words, d)
    first_word_of = {0: 0, 1: 0}
    seen = {0: 0, 1: 0}
    for k, (si, a, b) in enumerate(widx):
        span = proj[si, a:b]
        assert lens[k] == span.size(0)
        assert torch.allclose(outs[:span.size(0), k], span, atol=1e-5)
        assert torch.allclose(flat[si, seen[si]], span.mean(0), atol=1e-5)
        seen[si] += 1


def test_warmup_ramps_then_leaves_lr_alone():
    from piethunder.model import apply_warmup
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1e-3)
    lrs = []
    for step in range(6):
        apply_warmup(opt, step, 4)
        lrs.append(opt.param_groups[0]["lr"])
    assert lrs[:4] == pytest.approx([2.5e-4, 5e-4, 7.5e-4, 1e-3]) and lrs[4:] == [1e-3, 1e-3]
    opt.param_groups[0]["lr"] = 5e-4  # e.g. ReduceLROnPlateau after warmup must stick
    apply_warmup(opt, 10, 4)
    assert opt.param_groups[0]["lr"] == 5e-4
