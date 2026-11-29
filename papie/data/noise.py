"""Input noise for training (data augmentation): the input words are perturbed, the gold labels are not.

Configure under ``data.noise`` (training set only)::

  data:
    noise:
        uppercase:      {ratio: 0.1}                      # whole sentence in capitals (PaPie's strategy)
        titlecase:      {ratio: 0.1, word_ratio: 0.3}     # capitalise some words
        drop_diacritics: {ratio: 0.1, word_ratio: 0.5}    # strip combining marks
        char_noise:     {ratio: 0.1, char_ratio: 0.03, ops: [delete, duplicate, swap, substitute]}
        char_map:       {ratio: 0.2, word_ratio: 0.5, map: {u: v, v: u, i: j, j: i}}   # orthographic variants

``ratio`` is the probability that a strategy is applied to a given sentence; the other ratios act inside the
sentence. Strategies run in the order listed. With a character (non-byte) vocabulary, ``uppercase`` and
``titlecase`` need the upper-case characters in the vocabulary (``multilabelencoder.noise_strategies.uppercase``
registers them, as in PaPie); byte encoding needs nothing.
"""
import random
import unicodedata
from typing import Callable, Dict, List, Optional

DEFAULT_RATIO = 0.1


def uppercase(words, rng, **_):
    return [w.upper() for w in words]


def lowercase(words, rng, **_):
    return [w.lower() for w in words]


def titlecase(words, rng, word_ratio=0.3, **_):
    return [w[:1].upper() + w[1:] if rng.random() < word_ratio else w for w in words]


def drop_diacritics(words, rng, word_ratio=0.5, **_):
    def strip(w):
        s = "".join(c for c in unicodedata.normalize("NFD", w) if unicodedata.category(c) != "Mn")
        return unicodedata.normalize("NFC", s) or w
    return [strip(w) if rng.random() < word_ratio else w for w in words]


def _perturb(word, rng, char_ratio, ops, pool):
    out, i = [], 0
    while i < len(word):
        c = word[i]
        if rng.random() < char_ratio:
            op = rng.choice(ops)
            if op == "delete":
                pass
            elif op == "duplicate":
                out += [c, c]
            elif op == "swap" and i + 1 < len(word):
                out += [word[i + 1], c]
                i += 1
            elif op == "substitute" and pool:
                out.append(rng.choice(pool))
            else:
                out.append(c)
        else:
            out.append(c)
        i += 1
    return "".join(out) or word  # never produce an empty word


def char_noise(words, rng, char_ratio=0.03, ops=("delete", "duplicate", "swap", "substitute"), **_):
    unknown = set(ops) - {"delete", "duplicate", "swap", "substitute"}
    if unknown:
        raise ValueError(f"char_noise: unknown ops {sorted(unknown)}")
    pool = [c for w in words for c in w]
    return [_perturb(w, rng, char_ratio, list(ops), pool) for w in words]


def char_map(words, rng, map=None, word_ratio=0.5, char_ratio=1.0, **_):  # noqa: A002 (config key)
    table = map or {}
    def sub(w):
        return "".join(table.get(c, c) if rng.random() < char_ratio else c for c in w)
    return [sub(w) if rng.random() < word_ratio else w for w in words]


STRATEGIES: Dict[str, Callable] = {
    "uppercase": uppercase, "lowercase": lowercase, "titlecase": titlecase,
    "drop_diacritics": drop_diacritics, "char_noise": char_noise, "char_map": char_map,
}


def validate(noise: Optional[dict]):
    for name in (noise or {}):
        if name not in STRATEGIES:
            raise ValueError(f"unknown noise strategy {name!r}; available: {sorted(STRATEGIES)}")


def apply_noise(words: List[str], noise: Optional[dict], rng: Optional[random.Random] = None) -> List[str]:
    """Return the (possibly) perturbed copy of a sentence's words; ``noise`` as described above."""
    if not noise:
        return words
    rng = rng or random
    for name, params in noise.items():
        params = dict(params or {})
        if rng.random() < params.pop("ratio", DEFAULT_RATIO):
            params.pop("apply", None)  # legacy PaPie key
            words = STRATEGIES[name](words, rng, **params)
    return words
