import copy

import pytest
import torch
from transformers import T5Config, T5EncoderModel

from piethunder.layers.soter import SoterEmbedding, build_soter_prompt_ids
from piethunder.pretrain import distill
from piethunder.pretrain.data import batched, split_sentences
from piethunder.pretrain.teacher import TeacherEncoder

TINY = dict(d_model=16, d_kv=4, d_ff=32, num_layers=1, num_heads=2)


class FakeTeacher(TeacherEncoder):
    """Tiny random T5 encoder standing in for the HF teacher (no download)."""
    def __init__(self, model_name, device="cpu"):
        torch.manual_seed(1)
        self.model = T5EncoderModel(T5Config(vocab_size=387, **{**TINY, "d_model": 24, "num_layers": 2})).eval()
        self.device, self.hidden_size, self.num_layers = "cpu", 24, 2


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setattr(distill, "TeacherEncoder", FakeTeacher)
    c = copy.deepcopy(distill.DEFAULTS)
    c.update(t5_config=dict(TINY), teacher_layers=[1, 2], device="cpu", amp=False)
    return c


SENTS = [["Ǽ", "ré", "cano"], ["arma", "virum"]]


def test_split_sentences_normalises_and_chunks():
    out = split_sentences("é " * 5, "NFD", max_words=2)
    assert [len(s) for s in out] == [2, 2, 1] and out[0][0] == "é"


def test_batched_keeps_everything():
    assert sorted(x for b in batched(iter(range(10)), 3, shuffle_buffer=4) for x in b) == list(range(10))


def test_norm_mismatch_raises(cfg):
    cfg["teacher_normalization"] = "NFC"
    with pytest.raises(ValueError):
        distill.Distiller(cfg)


def test_student_teacher_spans_aligned(cfg):
    m = distill.Distiller(cfg)
    import unicodedata
    sents = [[unicodedata.normalize("NFD", w) for w in s] for s in SENTS]
    hidden, _, spans = m.student.encode_words(sents, "cpu")
    t = m.teacher.word_states(sents, [1])[1]
    assert sum(b - a for a, b in spans) == t.size(0)
    flat = [w for s in sents for w in s]
    for w, (a, b) in zip(flat, spans):
        assert b - a == len(w.encode("utf-8"))


def test_loss_decreases_and_checkpoint_loads(cfg, tmp_path):
    cfg["lambda_rel"] = 0.5
    torch.manual_seed(0)
    m = distill.Distiller(cfg)
    params = list(m.student.parameters()) + list(m.heads.parameters())
    opt = torch.optim.Adam(params, lr=3e-3)
    first = None
    for _ in range(60):
        loss, _ = m(SENTS)
        first = first if first is not None else float(loss)
        opt.zero_grad(); loss.backward(); opt.step()
    assert float(loss) < first * 0.8
    distill.save_student(m, cfg, str(tmp_path))
    loaded = SoterEmbedding(t5_config=TINY, soter_init="checkpoint", output_dim=16,
                            checkpoint=str(tmp_path / "student.pt"))
    for (k, a), (_, b) in zip(m.student.encoder.state_dict().items(), loaded.encoder.state_dict().items()):
        assert torch.equal(a, b), k


def test_plain_text_mixture_split_and_weights(tmp_path):
    from piethunder.pretrain.data import PlainTextMixture
    a, b = tmp_path / "a.txt", tmp_path / "CEMA.txt"
    a.write_text("\n".join(f"alpha beta gamma delta {i}. epsilon zeta eta theta" for i in range(200)))
    b.write_text("\n".join(f"omega psi chi phi {i}" for i in range(200)))
    src = [{"glob": str(tmp_path / "*.txt"), "exclude": ["CEMA"], "weight": 1.0},
           {"glob": str(b), "weight": 1.0}]
    mix = PlainTextMixture(src, max_words=6, seed=0)
    tr = list(mix.stream("train", 300))
    assert all(3 <= len(s) <= 6 for s in tr)
    firsts = {s[0] for s in tr}
    assert {"alpha", "epsilon", "omega"} & firsts and "omega" in firsts  # both sources drawn
    nums = lambda split: {int(w.rstrip(".")) for s in mix.stream(split, 200) for w in s if w.rstrip(".").isdigit()}
    assert max(nums("train")) < 200 * 0.99 and min(nums("val")) >= 190  # held-out tail
