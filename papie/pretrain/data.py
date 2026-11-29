"""Raw-text reader for embedding distillation.

Streams parquet files (e.g. ``comma-project/pen-alignment-pairs``), takes one text
field, optionally filters on a ``lang`` column, normalises it and chops each row
into pseudo-sentences of at most ``max_words`` whitespace-separated words.
"""

import glob
import random
import unicodedata
from typing import Iterator, List, Optional

import pyarrow.parquet as pq


def split_sentences(text: str, normalization: str, max_words: int, min_words: int = 1) -> List[List[str]]:
    words = unicodedata.normalize(normalization, text).split()
    out = [words[i:i + max_words] for i in range(0, len(words), max_words)]
    return [s for s in out if len(s) >= min_words]


def iter_parquet_sentences(
        pattern: str,
        field: str = "target",
        normalization: str = "NFD",
        max_words: int = 24,
        lang: Optional[List[str]] = None,
        lang_field: str = "lang",
        shuffle_files: bool = False,
        seed: int = 0,
        skip_rows: int = 0,
) -> Iterator[List[str]]:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No parquet file matches {pattern!r}")
    if shuffle_files:
        random.Random(seed).shuffle(files)
    columns = [field] + ([lang_field] if lang else [])
    seen = 0
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            table = pf.read_row_group(rg, columns=columns).to_pydict()
            for i, text in enumerate(table[field]):
                if lang and table[lang_field][i] not in lang:
                    continue
                seen += 1
                if seen <= skip_rows or not text:
                    continue
                yield from split_sentences(text, normalization, max_words)


def batched(it: Iterator, size: int, shuffle_buffer: int = 0, seed: int = 0) -> Iterator[list]:
    """Group an iterator into lists of ``size``, with an optional shuffle buffer."""
    rng = random.Random(seed)
    buf, batch = [], []
    for x in it:
        if shuffle_buffer:
            buf.append(x)
            if len(buf) < shuffle_buffer:
                continue
            x = buf.pop(rng.randrange(len(buf)))
        batch.append(x)
        if len(batch) == size:
            yield batch
            batch = []
    rng.shuffle(buf)
    for x in buf:
        batch.append(x)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


# --------------------------------------------------------------------------
# Random-access mixture over plain-text corpora (one document/paragraph per line)
# --------------------------------------------------------------------------

import os
import re

_SENT_SPLIT = re.compile(r"(?<=[.;:?!])\s+")


class PlainTextMixture:
    """i.i.d. sampler of pseudo-sentences from weighted plain-text corpora.

    ``sources``: list of ``{glob: str | [str], weight: float, exclude: [substr]}``.
    Each draw picks a source (by weight), a file **uniformly** within it (so a huge
    file does not swamp small ones), a random byte offset in that file, reads the
    next full line, picks one sentence (random ``max_words`` window if longer).

    The last ``val_fraction`` of every file is held out: ``split='train'`` only
    starts lines in ``[0, 1-val_fraction)`` of a file, ``split='val'`` in the tail.
    """

    def __init__(self, sources, normalization="NFD", max_words=24, min_words=3,
                 val_fraction=0.02, seed=0):
        self.norm, self.max_words, self.min_words = normalization, max_words, min_words
        self.val_fraction = val_fraction
        self.rng = random.Random(seed)
        self.sources, weights = [], []
        for src in sources:
            pats = src["glob"] if isinstance(src["glob"], list) else [src["glob"]]
            files = sorted({f for p in pats for f in glob.glob(os.path.expanduser(p))})
            files = [f for f in files if not any(x in os.path.basename(f) for x in src.get("exclude", []))]
            files = [f for f in files if os.path.getsize(f) > 0]
            if not files:
                raise FileNotFoundError(f"No file matches {pats} (exclude={src.get('exclude')})")
            self.sources.append([(f, os.path.getsize(f)) for f in files])
            weights.append(float(src.get("weight", 1.0)))
        self.weights = weights

    def _draw(self, split):
        files = self.rng.choices(self.sources, weights=self.weights)[0]
        path, size = self.rng.choice(files)
        cut = int(size * (1 - self.val_fraction))
        lo, hi = (0, cut) if split == "train" else (min(cut, size - 1), size)
        if hi <= lo:
            return None
        off = self.rng.randrange(lo, hi)
        with open(path, "rb") as f:
            f.seek(off)
            if off > 0:
                f.readline()  # discard the partial line
            start = f.tell()
            if start >= hi and split == "train":
                return None
            line = f.readline().decode("utf-8", errors="replace").strip()
        sents = [s for s in _SENT_SPLIT.split(line) if s.strip()]
        if not sents:
            return None
        words = unicodedata.normalize(self.norm, self.rng.choice(sents)).split()
        if len(words) > self.max_words:
            a = self.rng.randrange(0, len(words) - self.max_words + 1)
            words = words[a:a + self.max_words]
        return words if len(words) >= self.min_words else None

    def stream(self, split="train", n=None):
        """Infinite (``n=None``) or ``n``-long stream of sentences (lists of words)."""
        count = 0
        while n is None or count < n:
            s = self._draw(split)
            if s:
                count += 1
                yield s
