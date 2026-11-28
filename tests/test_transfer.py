"""Vocabulary-aware warm start (`PIEModel.load_state_dict_from_pretrained`) for the attentional family."""
import pytest
import torch

from piethunder.data.label_encoder import MultiLabelEncoder
from piethunder.model import PIEModel
from piethunder.utils.task import Task

SENTS_A = [(["cano", "arma"], {"lemma": ["cano", "arma"], "pos": ["VER", "NOM"]})]
SENTS_B = [(["cano", "arma", "viri"], {"lemma": ["cano", "arma", "vir"], "pos": ["VER", "NOM", "ADJ"]})]  # +tag, +chars


def build(sents, decoder):
    tasks = [Task(name="lemma", level="char", decoder=decoder, eos=True, bos=True,
                  **({"use_copy": True, "source_init": True} if decoder == "advanced_attentional" else {})),
             Task(name="pos", level="token", decoder="linear")]
    mle = MultiLabelEncoder(tasks=tasks, word_min_freq=1, char_min_freq=1)
    mle.fit(sents)
    torch.manual_seed(0)
    model = PIEModel(label_encoder=mle, tasks={t.name: t for t in tasks}, wemb_dim=0, cemb_dim=8, cemb_layers=1,
                     sent_layers=1, sent_hidden_size=8, include_lm=False, rnn_cell="GRU", dropout=0.0)
    return mle, model


@pytest.mark.parametrize("decoder", ["attentional", "advanced_attentional"])
def test_transfer_to_larger_vocab(decoder):
    mle_a, a = build(SENTS_A, decoder)
    mle_b, b = build(SENTS_B, decoder)
    for p in b.parameters():  # make sure B differs before the transfer
        p.data.add_(1.0)
    b.load_state_dict_from_pretrained(mle_a, a.state_dict())
    sa, sb = a.state_dict(), b.state_dict()
    # vocabulary-independent blocks are copied verbatim, including the copy gate of the advanced decoder
    for k in sa:
        if k.startswith(("cemb.rnn", "encoder.rnn", "lemma_decoder.rnn", "lemma_decoder.attn", "lemma_decoder.p_gen")):
            assert torch.equal(sa[k], sb[k]), k
    # shared labels keep their rows (POS tag VER), the new tag ADJ keeps its fresh row
    ia, ib = mle_a.tasks["pos"].table["VER"], mle_b.tasks["pos"].table["VER"]
    assert torch.equal(sa["pos_decoder.decoder.weight"][ia], sb["pos_decoder.decoder.weight"][ib])
    new = mle_b.tasks["pos"].table["ADJ"]
    assert not torch.equal(sb["pos_decoder.decoder.weight"][new], torch.zeros_like(sb["pos_decoder.decoder.weight"][new]))


def test_same_vocab_is_exact():
    mle_a, a = build(SENTS_A, "advanced_attentional")
    _, b = build(SENTS_A, "advanced_attentional")
    for p in b.parameters():
        p.data.add_(1.0)
    b.load_state_dict_from_pretrained(mle_a, a.state_dict())
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
