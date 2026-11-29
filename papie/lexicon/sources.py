"""Candidate sources: external analyzers or dictionaries that propose the possible
(lemma, POS) readings of a word form.

A source is anything with ``candidates(form) -> list[Candidate]`` (and optionally
``pos_tags()`` to advertise its tagset). Sources are described in YAML as ::

    - name: dictionary            # built-in: dictionary | collatinus | callable
      path: latin/train.tsv       # ... + that source's own options
    - class_path: my_pkg.MySource # or any importable class (Lightning style)
      init_args: {...}

``build_source(spec)`` turns one such spec into an instance; ``CachedSource`` wraps it
so each distinct form is analysed once (and can be persisted to JSON for offline
precomputation).
"""
import importlib
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional


@dataclass(frozen=True)
class Candidate:
    lemma: str
    pos: Optional[str] = None
    count: int = 1


class CandidateSource:
    """Interface. Implement ``candidates``; ``pos_tags`` is optional."""

    def candidates(self, form: str) -> List[Candidate]:  # pragma: no cover
        raise NotImplementedError

    def pos_tags(self) -> Optional[List[str]]:
        return None


def _norm(form, normalization):
    return unicodedata.normalize(normalization, form) if normalization else form


class DictionarySource(CandidateSource):
    """form -> {(lemma, pos): count} read from a TSV (e.g. the training data).

    Leakage warning: built from the *training* set, a word's own gold reading is always
    in its candidates, so the model can learn to over-trust them. Mitigate with
    ``min_count`` (drop rare readings), candidate dropout in ``CandidateFeatures``, or by
    pointing ``path`` at a *different* split/corpus than the one being trained on.
    """

    def __init__(self, path=None, form_col=0, lemma_col=1, pos_col=2, header=True, sep="\t",
                 lowercase_fallback=True, min_count=1, normalization=None, table=None):
        self.lowercase_fallback = lowercase_fallback
        self.normalization = normalization
        self.table: Dict[str, Dict[tuple, int]] = table if table is not None else defaultdict(dict)
        if path is not None:
            self._read(path, form_col, lemma_col, pos_col, header, sep)
        if min_count > 1:
            self.table = {f: {k: c for k, c in d.items() if c >= min_count} for f, d in self.table.items()}
            self.table = {f: d for f, d in self.table.items() if d}
        self._pos = sorted({p for d in self.table.values() for (_, p) in d if p is not None})
        self._lower: Dict[str, Dict[tuple, int]] = defaultdict(dict)  # case-insensitive fallback index
        if lowercase_fallback:
            for f, d in self.table.items():
                for k, c in d.items():
                    self._lower[f.lower()][k] = self._lower[f.lower()].get(k, 0) + c

    def _read(self, path, form_col, lemma_col, pos_col, header, sep):
        with open(path, encoding="utf8") as f:
            if header:
                next(f, None)
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                fields = line.split(sep)
                form = _norm(fields[form_col], self.normalization)
                pos = fields[pos_col] if pos_col is not None else None
                d = self.table[form]
                key = (fields[lemma_col], pos)
                d[key] = d.get(key, 0) + 1

    def pos_tags(self):
        return self._pos

    def candidates(self, form):
        form = _norm(form, self.normalization)
        d = self.table.get(form)
        if d is None and self.lowercase_fallback:
            d = self._lower.get(form.lower())
        if not d:
            return []
        return [Candidate(l, p, c) for (l, p), c in sorted(d.items(), key=lambda kv: -kv[1])]


class CollatinusSource(CandidateSource):
    """Latin candidates from ``pycollatinus`` (a port of Collatinus; ``pip install pycollatinus``).

    ``tag_map`` maps Collatinus' POS / morphology strings onto the model's tagset: a list of
    ``[regex, tag-or-list-of-tags]`` applied in order to ``"<pos> <morph>[ UPPER]"`` (first match wins); unmatched
    readings keep ``pos=None`` (they still count for lemma features). ``lemma_map`` is an
    optional ``{collatinus_lemma: dataset_lemma}`` alias table (conventions differ).
    """

    def __init__(self, tag_map=None, lemma_map=None, compiled=True, normalization=None, lowercase=False,
                 package_path=None):
        import collections, collections.abc, sys
        if package_path:  # a source checkout of pycollatinus (not pip-installed)
            sys.path.insert(0, str(package_path))
        for name in ("Callable", "Mapping", "MutableMapping", "Iterable", "Sequence"):
            if not hasattr(collections, name):  # pycollatinus predates Python 3.10
                setattr(collections, name, getattr(collections.abc, name))
        from pycollatinus import Lemmatiseur  # lazy: optional dependency
        try:
            self.analyzer = Lemmatiseur.load() if compiled else Lemmatiseur()
        except Exception:
            self.analyzer = Lemmatiseur()
        # value: one tag or a list of tags (one reading then expands to several candidates)
        self.tag_map = [(re.compile(r), [t] if isinstance(t, str) else list(t)) for r, t in (tag_map or [])]
        self.lemma_map = lemma_map or {}
        self.normalization, self.lowercase = normalization, lowercase
        self._pos = sorted({t for _, ts in self.tag_map for t in ts})

    def pos_tags(self):
        return self._pos or None

    def _tags(self, pos, morph, lemma):
        """Text matched by the regexes: ``"<pos> <morph>"`` plus a trailing ``UPPER`` when the
        lemma starts with a capital (proper nouns), e.g. ``"n nominatif singulier UPPER"``."""
        text = f"{pos or ''} {morph or ''}".strip() + (" UPPER" if lemma[:1].isupper() else "")
        for rx, tags in self.tag_map:
            if rx.search(text):
                return tags
        return [None]

    def candidates(self, form):
        form = _norm(form, self.normalization)
        if self.lowercase:
            form = form.lower()
        seen, out = set(), []
        for r in self.analyzer.lemmatise(form, pos=True):
            lemma = self.lemma_map.get(r["lemma"], r["lemma"])
            for tag in self._tags(r.get("pos"), r.get("morph"), r["lemma"]):
                if (lemma, tag) not in seen:
                    seen.add((lemma, tag))
                    out.append(Candidate(lemma, tag))
        return out


class IkelosSource(CandidateSource):
    """Ancient Greek candidates from ``ikelos`` (a Python port of the Morpheus analyzer; ``pip install ikelos``).

    Each reading's label is ``"<pos> <stem class>"`` (``noun``, ``verb``, ``participle``, or for indeclinable words
    ``indeclinable article`` / ``indeclinable prep`` / ``indeclinable conj`` ...). **Without ``tag_map`` these native labels
    are used as they are** (the feature vocabulary is then given by ``pos_vocab`` in the candidates config); a ``tag_map`` (a
    list of ``[regex, tag-or-list-of-tags]``, first match wins) can map them onto another tagset instead, but a learned
    projection does not need that. Lemmas lose Morpheus' trailing homograph digit (``ἐράω1`` -> ``ἐράω``); input is NFC.
    """

    def __init__(self, tag_map=None, normalization="NFC", strip_homograph_digits=True):
        import ikelos  # lazy: optional dependency
        self._ikelos = ikelos
        self.tag_map = [(re.compile(r), [t] if isinstance(t, str) else list(t)) for r, t in (tag_map or [])]
        self.normalization, self.strip = normalization, strip_homograph_digits
        self._pos = sorted({t for _, ts in self.tag_map for t in ts})

    def pos_tags(self):
        return self._pos or None

    def _tags(self, pos, stem):
        text = f"{pos or ''} {stem or ''}".strip()
        if not self.tag_map:
            return [text or None]
        for rx, tags in self.tag_map:
            if rx.search(text):
                return tags
        return [None]

    def candidates(self, form):
        form = _norm(form, self.normalization)
        try:
            analyses = self._ikelos.analyze(form)
        except Exception:  # an unanalysable form simply has no candidates
            return []
        seen, out = set(), []
        for a in analyses or []:
            lemma = _norm(a.lemma, self.normalization)
            if self.strip:
                lemma = lemma.rstrip("0123456789")
            stem = getattr(a, "stemtype", "") if a.pos == "indeclinable" else ""
            for tag in self._tags(a.pos, stem):
                if (lemma, tag) not in seen:
                    seen.add((lemma, tag))
                    out.append(Candidate(lemma, tag))
        return out


class CallableSource(CandidateSource):
    """Wrap any ``module:function`` mapping a form to a list of ``lemma``, ``(lemma, pos)``,
    or ``{"lemma":..,"pos":..}`` readings."""

    def __init__(self, function, pos_tags=None):
        mod, _, fn = function.partition(":")
        self.fn: Callable = getattr(importlib.import_module(mod), fn)
        self._pos = pos_tags

    def pos_tags(self):
        return self._pos

    def candidates(self, form):
        out = []
        for r in self.fn(form) or []:
            if isinstance(r, str):
                out.append(Candidate(r))
            elif isinstance(r, dict):
                out.append(Candidate(r["lemma"], r.get("pos")))
            else:
                out.append(Candidate(r[0], r[1] if len(r) > 1 else None))
        return out


class CachedSource(CandidateSource):
    """Analyse every distinct form once; optionally load/persist the results as JSON."""

    def __init__(self, source: CandidateSource, cache_path=None):
        self.source, self.cache_path = source, cache_path
        self.cache: Dict[str, List[Candidate]] = {}
        if cache_path and Path(cache_path).exists():
            raw = json.loads(Path(cache_path).read_text(encoding="utf8"))
            self.cache = {f: [Candidate(*c) for c in cs] for f, cs in raw.items()}

    def pos_tags(self):
        return self.source.pos_tags()

    def candidates(self, form):
        if form not in self.cache:
            self.cache[form] = self.source.candidates(form)
        return self.cache[form]

    def save(self, path=None):
        path = path or self.cache_path
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(json.dumps(
                {f: [[c.lemma, c.pos, c.count] for c in cs] for f, cs in self.cache.items()},
                ensure_ascii=False), encoding="utf8")


BUILTIN = {"dictionary": DictionarySource, "collatinus": CollatinusSource, "ikelos": IkelosSource,
           "callable": CallableSource}


def build_source(spec) -> CandidateSource:
    """Instantiate a source from a config dict (see module docstring); instances pass through."""
    if isinstance(spec, CandidateSource):
        return spec
    spec = dict(spec)
    cache = spec.pop("cache", True)
    cache_path = spec.pop("cache_path", None)
    if "class_path" in spec:
        mod, _, cls = spec["class_path"].rpartition(".")
        src = getattr(importlib.import_module(mod), cls)(**spec.get("init_args", {}))
    else:
        name = spec.pop("name")
        if name not in BUILTIN:
            raise ValueError(f"unknown candidate source {name!r}; use one of {sorted(BUILTIN)} or class_path")
        src = BUILTIN[name](**spec)
    return CachedSource(src, cache_path) if (cache or cache_path) else src
