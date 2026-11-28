import random

import pytest

from piethunder.data.noise import STRATEGIES, apply_noise, validate
from piethunder.data.sampling import describe, sentence_weights

W = ["Arma", "virumque", "cano", "Troiae"]


def test_uppercase_whole_sentence_ratio_one():
    assert apply_noise(W, {"uppercase": {"ratio": 1.0}}, random.Random(0)) == [w.upper() for w in W]


def test_ratio_zero_is_identity_and_input_untouched():
    w = list(W)
    assert apply_noise(w, {"uppercase": {"ratio": 0.0}}, random.Random(0)) == W and w == W


def test_ratio_is_a_sentence_probability():
    rng = random.Random(1)
    n = sum(apply_noise(W, {"uppercase": {"ratio": 0.3}}, rng) != W for _ in range(2000))
    assert 450 < n < 750


def test_drop_diacritics_and_titlecase():
    assert apply_noise(["dwalhièr", "façò"], {"drop_diacritics": {"ratio": 1, "word_ratio": 1}}) == ["dwalhier", "faco"]
    assert apply_noise(["cano", "arma"], {"titlecase": {"ratio": 1, "word_ratio": 1}}) == ["Cano", "Arma"]


def test_char_map_orthography():
    out = apply_noise(["uirum", "iulius"], {"char_map": {"ratio": 1, "word_ratio": 1, "map": {"u": "v", "i": "j"}}})
    assert out == ["vjrvm", "jvljvs"]


def test_char_noise_never_empties_a_word():
    rng = random.Random(0)
    for _ in range(300):
        out = apply_noise(["a", "ab", "cano"], {"char_noise": {"ratio": 1, "char_ratio": 1.0}}, rng)
        assert all(len(w) >= 1 for w in out) and len(out) == 3


def test_char_noise_changes_some_words():
    out = apply_noise(["virumque"] * 50, {"char_noise": {"ratio": 1, "char_ratio": 0.3}}, random.Random(0))
    assert any(w != "virumque" for w in out)


def test_unknown_strategy_and_ops_rejected():
    with pytest.raises(ValueError):
        validate({"nope": {}})
    with pytest.raises(ValueError):
        STRATEGIES["char_noise"](["a"], random.Random(0), ops=["explode"])


LABELS = [["et", "et", "arma"], ["et", "cano"], ["et", "et", "et", "rarus"], ["et", "arma", "cano"]]


def test_power_weights_favour_rare_lemmas():
    w = sentence_weights(LABELS, method="power", alpha=1.0, reference_count=4, aggregate="max")
    assert w[2] == max(w) == 4.0 and w[0] == 2.0 and min(w) >= 1.0   # 'rarus' seen once -> 4/1


def test_alpha_zero_is_uniform():
    assert set(sentence_weights(LABELS, method="power", alpha=0.0)) == {1.0}


def test_threshold_boost_and_aggregate():
    w = sentence_weights(LABELS, method="threshold", rare_threshold=1, boost=5.0, aggregate="max")
    assert w == [1.0, 1.0, 5.0, 1.0]
    m = sentence_weights(LABELS, method="threshold", rare_threshold=1, boost=5.0, aggregate="mean")
    assert m[2] == pytest.approx((1 + 1 + 1 + 5) / 4)


def test_max_weight_clips_and_frequent_labels_keep_weight_one():
    w = sentence_weights([["a"] * 100 + ["z"], ["a"] * 100], method="power", alpha=2.0, reference_count=50, max_weight=3.0)
    assert w == [3.0, 1.0]


def test_describe_shows_upsampling():
    w = sentence_weights(LABELS, method="threshold", rare_threshold=1, boost=5.0)
    d = describe(LABELS, w, rare_threshold=1)
    assert d["rare_token_share_weighted"] > d["rare_token_share_uniform"]


def test_invalid_options():
    with pytest.raises(ValueError):
        sentence_weights(LABELS, method="x")
    with pytest.raises(ValueError):
        sentence_weights(LABELS, aggregate="sum")
