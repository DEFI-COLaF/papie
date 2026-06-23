"""Tests for the byte-type vocabulary (`encoding='byte'`) on LabelEncoder and
its plumbing through MultiLabelEncoder."""

import torch

from piethunder.data.label_encoder import LabelEncoder, MultiLabelEncoder
from piethunder.layers.decoders.masked import MaskedCharacterDecoder
from piethunder.utils import constants


WORDS = ["cantar", "amava", "dwalhièr", "façò"]  # incl. multi-byte UTF-8 chars


def byte_le(eos=True, bos=True, mask=False):
    le = LabelEncoder(level="char", name="lemma", encoding="byte",
                      eos=eos, bos=bos, mask=mask)
    le.add(WORDS)          # no-op-ish for byte (fixed vocab)
    le.compute_vocab()
    return le


def test_byte_vocab_is_fixed_size():
    le = byte_le()
    # reserved (<unk>,<eos>,<pad>,<bos>) + 256 bytes
    assert len(le) == len(le.reserved) + 256
    # reserved are multi-char, byte symbols are single latin-1 chars
    assert all(len(le.inverse_table[i]) == 1 for i in range(len(le.reserved), len(le)))


def test_byte_requires_char_level():
    try:
        LabelEncoder(level="token", name="x", encoding="byte")
    except ValueError as exc:
        assert "byte" in str(exc).lower()
    else:
        raise AssertionError("expected ValueError for byte + token level")


def test_byte_roundtrip_ascii_and_multibyte():
    le = byte_le()
    for w in WORDS + [" % # 1234", "Iūlius"]:
        ids = le.transform([w])[0]          # char-level -> list of word encodings
        # strip bos/eos for a clean reconstruction
        body = [i for i in ids if i not in (le.get_bos(), le.get_eos())]
        assert "".join(le.inverse_transform(body)) == w


def test_byte_has_no_unk_miss():
    le = byte_le()
    # a character never "seen" at fit time still encodes (every byte is in vocab)
    ids = le.transform(["ζ"])[0]            # Greek zeta, unseen, multi-byte
    body = [i for i in ids if i not in (le.get_bos(), le.get_eos())]
    assert le.get_unk() not in body
    assert "".join(le.inverse_transform(body)) == "ζ"


def test_byte_stringify_trims_eos_bos():
    le = byte_le()
    ids = le.transform(["façò"])[0]         # has bos ... eos
    assert "".join(le.stringify(ids)) == "façò"


def test_byte_json_roundtrip_equal():
    le = byte_le(mask=True)
    le2 = LabelEncoder.from_json(le.jsonify())
    assert le2.encoding == "byte"
    assert le == le2
    assert "".join(le2.stringify(le2.transform(["dalhièr"])[0])) == "dalhièr"


def test_multilabelencoder_char_encoding_byte():
    mle = MultiLabelEncoder(tasks=[], char_encoding="byte")
    assert mle.char.encoding == "byte"
    mle.char.compute_vocab()
    assert len(mle.char) == len(mle.char.reserved) + 256
    # word encoder stays char/normal
    assert mle.word.encoding == "char"


def test_byte_le_drives_masked_decoder():
    le = byte_le(mask=True)
    dec = MaskedCharacterDecoder(le, 8, 16, max_lemma_len=20, num_layers=1,
                                 num_heads=2, n_refinement_steps=2, curriculum=False,
                                 max_off=5)
    enc_outs = torch.randn(6, len(WORDS), 16)
    src_lengths = torch.tensor([6, 5, 6, 4])
    dec.eval()
    with torch.no_grad():
        hyps, scores = dec.predict_max(enc_outs, src_lengths)
    assert len(hyps) == len(WORDS)
    assert all(isinstance("".join(h), str) for h in hyps)
