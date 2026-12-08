"""Share trained models: export to a self-contained folder, push it to the Hugging Face Hub, pull it back.

A published model is a folder of plain files, with no pickles (so loading one downloaded from the Hub cannot run code):

    config.json         architecture: tasks, model options, inference options, format version
    label_encoder.json  vocabularies (characters/bytes, words, one per task)
    model.safetensors   weights
    README.md           model card

    python -m papie.cli export-model --ckpt best.ckpt --out my-model --license cc-by-4.0 --language grc
    python -m papie.cli push-model my-model org/pie-thunder-grc-lemma-pos          # private by default
    >>> from papie.hub import from_pretrained
    >>> tagger = from_pretrained("org/pie-thunder-grc-lemma-pos", revision="<commit sha>")
    >>> tagger.annotate([["τὰ", "γὰρ", "πρὸ"]])

Models with a frozen external encoder (``byt5`` or ``soter``) are not supported yet: their encoder weights are not part
of the checkpoint.
"""
import dataclasses
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

FORMAT_VERSION = 1
WEIGHTS, CONFIG, LABELS, CARD = "model.safetensors", "config.json", "label_encoder.json", "README.md"
MANIFEST = "papie.json"
LEGACY_MANIFEST = "pie_thunder.json"   # name used before the project became papie: still read, never written
# Ikelos is not on PyPI: the features depend on its exact output, so the install line pins the commit the models were trained with
PACKAGES = {"collatinus": "pycollatinus",
            "ikelos": "ikelos @ git+https://github.com/jmyerston/ikelos@d0f98292840e7eb827626b4961672ced51e7fcf3"}


def pip_line(requires):
    """``pip install ...`` for requirement strings; the ones with a space (``name @ url``) are quoted."""
    return "pip install " + " ".join(f"'{r}'" if " " in r else r for r in sorted(set(requires)))   # pip package each exportable candidate source needs
# PIEEmbedding re-registers the char/word embeddings under these prefixes (duplicate tensors, not saved);
# its other children (e.g. the candidate-feature layers) are NOT aliases and are kept.
ALIAS_PREFIXES = ("model.embedding.cemb_rnn.", "model.embedding.wemb.")


def _library_version():
    try:
        from importlib.metadata import version
        return version("papie")
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------------------------- export
def _slim_label_encoder(mle):
    """JSON of the label encoder without the training-set statistics (known / ambiguous tokens), which only
    serve the known/unknown accuracy splits and make the file large."""
    d = mle.jsonify()
    d["known_tokens"], d["ambiguous_tokens"], d["known_targets"] = [], {t: [] for t in d["ambiguous_tokens"]}, {}
    return d


def public_candidates(cfg):
    """Candidate-feature config safe to publish: only self-contained sources (Collatinus, importable callables) are
    allowed, and local paths (``package_path``, ``cache_path``) are removed."""
    if not cfg:
        return None
    cfg = json.loads(json.dumps(cfg))
    for src in cfg.get("sources", []):
        name = src.get("name")
        if name not in ("collatinus", "ikelos", "callable"):
            raise ValueError(f"candidate source {name or src.get('class_path')!r} cannot be exported: only 'collatinus', "
                             "'ikelos' and 'callable' sources are self-contained (dictionaries are local files)")
        src.pop("package_path", None)
        src.pop("cache_path", None)
    return cfg


def export_model(ckpt, out_dir, *, license=None, languages=(), description="", metrics=None, dataset_note="",
                 max_sent_len=None, keep_stats=False, name=None, base_model=None):
    """Write the publishable folder for a trained Lightning checkpoint (or a ``PaPie`` instance)."""
    from safetensors.torch import save_file
    if isinstance(ckpt, (str, os.PathLike)):
        data = torch.load(ckpt, map_location="cpu", weights_only=False)   # a local, trusted file
        hp, state = data["hyper_parameters"], data["state_dict"]
    else:                                                                    # a PaPie
        hp = dict(ckpt.hparams)
        hp.update(multilabelencoder=ckpt.multilabelencoder, tasks_dict=ckpt.tasks)
        state = ckpt.state_dict()
    model_config = dict(hp["model_config"])
    if model_config.get("use_byt5") or model_config.get("source_encoder") in ("byt5", "soter"):
        raise ValueError("Models with a frozen external encoder (byt5 / soter) cannot be exported yet.")
    candidates = public_candidates(hp.get("candidates"))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mle = hp["multilabelencoder"]
    tasks = {n: dataclasses.asdict(t) for n, t in hp["tasks_dict"].items()}
    weights = {k: v.detach().cpu().contiguous() for k, v in state.items() if not k.startswith(ALIAS_PREFIXES)}
    save_file(weights, str(out / WEIGHTS), metadata={"format": "pt", "library": "papie"})
    labels = mle.jsonify() if keep_stats else _slim_label_encoder(mle)
    (out / LABELS).write_text(json.dumps(labels, ensure_ascii=False, default=list), encoding="utf8")
    config = {
        "format_version": FORMAT_VERSION,
        "library": "papie",
        "library_version": _library_version(),
        "tasks": tasks,
        "include_lm": bool(hp.get("include_lm", False)),
        "model_config": model_config,
        "candidates": candidates,
        "requires": [PACKAGES[src["name"]] for src in (candidates or {}).get("sources", []) if src.get("name") in PACKAGES],
        "inference": {"max_sent_len": max_sent_len},
        "languages": list(languages),
    }
    (out / CONFIG).write_text(json.dumps(config, indent=1, ensure_ascii=False), encoding="utf8")
    n_params = sum(v.numel() for v in weights.values())
    (out / CARD).write_text(render_card(config, mle, n_params, license=license, description=description,
                                        metrics=metrics, dataset_note=dataset_note, name=name or out.name,
                                        base_model=base_model), encoding="utf8")
    return out


def render_card(config, mle, n_params, *, license, description, metrics, dataset_note, name, base_model=None):
    """Model card. Only states what is known: the license is whatever the publisher passes (none is assumed)."""
    langs = config.get("languages") or []
    front = ["---", "library_name: papie", "pipeline_tag: token-classification"]
    if license:
        front.append(f"license: {license}")
    if langs:
        front += ["language:"] + [f"- {l}" for l in langs]
    if base_model:
        front.append(f"base_model: {base_model}")
    front += ["tags:", "- lemmatization", "- pos-tagging", "- papie", "---", ""]
    tasks = config["tasks"]
    lines = [f"# {name}", "", description or "Lemmatizer and tagger trained with papie.", ""]
    lines += ["## Tasks", "", "| Task | Type | Decoder |", "|---|---|---|"]
    for n, t in tasks.items():
        lines.append(f"| `{n}` | {t['level']} | {t['decoder']} |")
    for n, t in tasks.items():
        if t["level"] == "token":
            tags = [s for s in mle.tasks[n].inverse_table if isinstance(s, str) and not s.startswith("<")]
            lines += ["", f"**`{n}` tagset ({len(tags)}):** " + ", ".join(f"`{x}`" for x in tags[:80]) + (" …" if len(tags) > 80 else "")]
    mc = config["model_config"]
    if config.get("requires"):
        lines += ["", f"**Requires:** `{pip_line(config['requires'])}` (candidate features are computed at inference time).", ""]
    lines += ["", "## Model", "",
              f"{n_params / 1e6:.1f} M parameters; character encoder `{mc.get('cemb_dim')}` × {mc.get('cemb_layers')} layers"
              f" ({mc.get('rnn_cell', 'GRU')}), sentence encoder {mc.get('sent_hidden_size')} × {mc.get('sent_layers')}."]
    if dataset_note:
        lines += ["", "## Training data", "", dataset_note]
    if metrics:
        lines += ["", "## Results", "", "| Set | Metric | Value |", "|---|---|---|"]
        for k, v in metrics.items():
            lines.append(f"| {k.split(':')[0]} | {k.split(':')[-1]} | {v:.4f} |" if isinstance(v, float) else f"| {k} | | {v} |")
    lines += ["", "## Usage", "", "```python", "from papie.hub import from_pretrained",
              "", "tagger = from_pretrained(\"<repo id>\")   # pin a revision (commit sha) for reproducibility",
              "tagger.annotate([[\"word\", \"word\", \"…\"]])", "```", "",
              "The model uses [papie](https://github.com/DEFI-COLaF/papie). Weights are stored as safetensors; "
              "no pickled objects are loaded.", ""]
    return "\n".join(front + lines)


# --------------------------------------------------------------------------------------------- variants
def update_manifest(root, variant, *, description="", requires=(), metrics=None, make_default=False, languages=(), dataset_note="", license=None):
    """Register ``variant`` (a sub-folder of ``root`` written by ``export_model``) in ``root/papie.json`` and
    refresh the repository card. A repository with a manifest holds several models that ``from_pretrained`` can pick
    between with ``variant=``; the first registered one is the default unless another is marked."""
    root = Path(root)
    path = root / MANIFEST
    m = _read_manifest(root) or {"format_version": FORMAT_VERSION, "variants": {}}
    m["variants"][variant] = {"path": variant, "description": description, "requires": sorted(set(requires)),
                              "metrics": metrics or {}, "dataset_note": dataset_note}
    m["languages"] = sorted(set(m.get("languages", [])) | set(languages))
    if license:
        m["license"] = license
    if make_default or "default" not in m:
        m["default"] = variant
    path.write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf8")
    (root / CARD).write_text(render_repo_card(root.name, m, license=m.get("license")), encoding="utf8")
    return m


def render_repo_card(name, manifest, license=None):
    lines = ["---", "library_name: papie", "pipeline_tag: token-classification"]
    if license:
        lines.append(f"license: {license}")
    if manifest.get("languages"):
        lines += ["language:"] + [f"- {l}" for l in manifest["languages"]]
    lines += ["tags:", "- lemmatization", "- pos-tagging", "- papie", "---", "", f"# {name}", "",
              "Several variants of one model are stored in this repository, each in its own folder. Choose one when loading:", "",
              "| Variant | Description | Requires | Results |", "|---|---|---|---|"]
    for v, info in manifest["variants"].items():
        res = "; ".join(f"{k.split(':')[0]} {k.split(':')[-1]} {x:.4f}" for k, x in info.get("metrics", {}).items())
        star = " *(default)*" if v == manifest.get("default") else ""
        lines.append(f"| `{v}`{star} | {info.get('description', '')} | {', '.join(info.get('requires') or []) or '-'} | {res or '-'} |")
    notes = list(dict.fromkeys(v.get("dataset_note") for v in manifest["variants"].values() if v.get("dataset_note")))
    if notes:
        lines += ["", "## Training data", ""] + notes
    first = next(iter(manifest["variants"]))
    lines += ["", "## Usage", "", "```python", "from papie.hub import from_pretrained, available_variants", "",
              f"available_variants(\"<repo id>\")                      # {', '.join(manifest['variants'])}",
              f"tagger = from_pretrained(\"<repo id>\", variant=\"{first}\", revision=\"<commit sha>\")",
              "tagger.annotate([[\"word\", \"word\"]])", "```", "",
              "Without `variant`, the default one is loaded. Each folder has its own model card (`README.md`).", ""]
    return "\n".join(lines)


def _read_manifest(folder):
    for name in (MANIFEST, LEGACY_MANIFEST):
        f = Path(folder) / name
        if f.exists():
            return json.loads(f.read_text(encoding="utf8"))
    return None


def _hub_manifest(repo, revision=None, cache_dir=None, token=None):
    """Manifest of a Hub repo (``papie.json``, else the legacy ``pie_thunder.json``); ``None`` for a single-model repo."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    for name in (MANIFEST, LEGACY_MANIFEST):
        try:
            return json.loads(Path(hf_hub_download(repo, name, revision=revision, cache_dir=cache_dir, token=token)).read_text(encoding="utf8"))
        except EntryNotFoundError:
            continue
    return None


def _pick(manifest, variant, where):
    names = list(manifest["variants"])
    variant = variant or manifest.get("default") or names[0]
    if variant not in manifest["variants"]:
        raise ValueError(f"{where} has no variant {variant!r}; available: {names}")
    return manifest["variants"][variant]["path"], variant


def available_variants(repo_or_path, revision=None, token=None):
    """Names of the variants of a local folder or Hub repo (``[]`` for a single-model repository)."""
    if Path(repo_or_path).is_dir():
        m = _read_manifest(repo_or_path)
    else:
        m = _hub_manifest(str(repo_or_path), revision=revision, token=token)
    return list(m["variants"]) if m else []


# --------------------------------------------------------------------------------------------- load
def _check_tasks(names, available, where):
    unknown = [t for t in names if t not in available]
    if unknown:
        raise ValueError(f"{where} has no head {unknown}; available: {list(available)}")


class Annotator:
    """A loaded model that tags tokenised sentences."""

    def __init__(self, model, max_sent_len=None, device="cpu"):
        self.model = model.eval().to(device)
        self.mle = model.multilabelencoder
        self.max_sent_len = max_sent_len
        self.device = device
        self.variant = None
        self.folder = None          # the exported folder it was loaded from (needed by ``workers > 1``)
        self.quantized = False
        self.all_tasks = [t for t in model.tasks if t != "lm"]
        self.tasks = list(self.all_tasks)           # the heads that run and appear in the output
        self.lexicon = None                         # see set_lexicon

    def only(self, *tasks):
        """Keep only these heads (a head that is not run costs nothing; one that feeds another via ``inputs_from`` is
        still computed inside it). Returns ``self``."""
        _check_tasks(tasks, self.all_tasks, self.variant or "model")
        self.tasks = [t for t in self.all_tasks if t in tasks]
        return self

    def set_max_lemma_len(self, n):
        """Longest lemma the greedy decoder may write, in symbols (bytes for byte-encoded lemmas: a Greek letter is 2).
        The exported value is used by default; raise it when long lemmas come out cut."""
        for t in self.all_tasks:
            if self.model.tasks[t].level == "char":
                self.model.tasks[t].max_lemma_len = int(n)
        return self

    def set_lexicon(self, lexicon, unknown="model", max_candidates=8, pos_task="pos"):
        """Restrict the lemmas to those of an external lexicon / analyzer (see ``papie.lexicon.restrict``).

        ``lexicon``: a function ``form -> readings`` (a reading is a lemma or a ``(lemma, pos)`` pair), a
        ``{form: readings}`` dict or ``"module:function"``. A token the lexicon knows gets one of its lemmas (the model's
        own if the lexicon has it, else the candidate the model scores highest); its POS is still predicted by the model,
        restricted to the lexicon's POS for that lemma when it gives some. Other tokens keep the model's lemma
        (``unknown="model"``) or get their form (``"form"``). Returns ``self``; ``clear_lexicon()`` undoes it."""
        from papie.lexicon.restrict import LexiconRestriction
        self.lexicon = LexiconRestriction(lexicon, unknown=unknown, max_candidates=max_candidates, pos_task=pos_task)
        return self

    def clear_lexicon(self):
        self.lexicon = None
        return self

    def _max_lemma_len(self):
        return next((self.model.tasks[t].max_lemma_len for t in self.all_tasks if self.model.tasks[t].level == "char"), None)

    def disable(self, *tasks):
        """Switch these heads off (they are neither run nor returned). Returns ``self``; ``enable_all()`` undoes it."""
        _check_tasks(tasks, self.all_tasks, self.variant or "model")
        keep = [t for t in self.tasks if t not in tasks]
        if not keep:
            raise ValueError("cannot disable every head")
        self.tasks = keep
        return self

    def enable_all(self):
        self.tasks = list(self.all_tasks)
        return self

    def quantize(self):
        """INT8 dynamic quantization (CPU only; about 1.5x faster, accuracy unchanged in our tests)."""
        self.model.quantize()
        self.quantized = True
        return self

    def _batch(self, sents):
        from papie.utils.torch_utils import pad_batch
        mle = self.mle
        word_ids, wlen = pad_batch([mle.word.transform(s) for s in sents], mle.word.get_pad(), return_lengths=True)
        chars = [c for s in sents for c in mle.char.transform(s)]
        char_ids, clen = pad_batch(chars, mle.char.get_pad(), return_lengths=True)
        return {"word_ids": word_ids.to(self.device), "word_lengths": wlen.to(self.device),
                "char_ids": char_ids.to(self.device), "char_lengths": clen.to(self.device), "raw_words": sents}

    def annotate(self, sentences: Sequence[Sequence[str]], batch_size: int = 64,
                 workers: int = 1, shard_size: int = 512) -> List[List[Dict[str, str]]]:
        """Tag tokenised sentences. Returns, per sentence, one dict per token: ``{"token": ..., "<task>": label}``.
        Sentences longer than ``max_sent_len`` are cut into chunks and re-joined.

        ``workers > 1`` (CPU) spreads the sentences over that many single-thread processes, each holding its own copy of
        the model: these models are small, so this scales far better than giving one process many threads. The result is
        the same as with ``workers=1`` in fp32; with INT8 a few tokens can differ (dynamic quantization scales each batch). Needs an annotator loaded with ``load_model`` / ``from_pretrained``."""
        if workers > 1 and len(sentences) > 1:
            if self.lexicon is not None:
                raise ValueError("a lexicon restriction is not supported with workers > 1 (the function cannot be sent to the processes)")
            return self._annotate_parallel(sentences, batch_size, workers, shard_size)
        chunks, owners = [], []
        for si, s in enumerate(sentences):
            s = list(s)
            step = self.max_sent_len or max(len(s), 1)
            for i in range(0, max(len(s), 1), step):
                chunks.append(s[i:i + step])
                owners.append(si)
        order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))   # similar lengths per batch
        out_chunks = [None] * len(chunks)
        for b in range(0, len(order), batch_size):
            ids = [i for i in order[b:b + batch_size] if chunks[i]]
            if not ids:
                continue
            batch = self._batch([chunks[i] for i in ids])
            with torch.inference_mode():
                preds = self.model.model.predict(batch, self.tasks, return_probs=False, use_lm=False)
                if self.lexicon is not None:
                    self.lexicon.apply(self, batch, preds, [chunks[i] for i in ids])
            offsets = [0]
            for i in ids:
                offsets.append(offsets[-1] + len(chunks[i]))
            for k, i in enumerate(ids):
                row = []
                for j, tok in enumerate(chunks[i]):
                    d = {"token": tok}
                    for t in self.tasks:
                        d[t] = preds[t][offsets[k] + j] if self.model.tasks[t].level == "char" else preds[t][k][j]
                    row.append(d)
                out_chunks[i] = row
        result = [[] for _ in sentences]
        for i, owner in enumerate(owners):
            result[owner].extend(out_chunks[i] or [])
        return result


    def _annotate_parallel(self, sentences, batch_size, workers, shard_size):
        import concurrent.futures as cf
        import multiprocessing as mp
        if self.folder is None:
            raise ValueError("workers > 1 needs an annotator loaded from an exported model (load_model / from_pretrained)")
        if self.device != "cpu":
            raise ValueError("workers > 1 is for CPU inference")
        order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))      # similar lengths per shard/batch
        shard_size = max(1, min(shard_size, -(-len(order) // (workers * 2))))        # at least 2 shards per worker
        shards = [order[i:i + shard_size] for i in range(0, len(order), shard_size)]
        result = [None] * len(sentences)
        with cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_worker_init,
                                    initargs=(str(self.folder), self.quantized, list(self.tasks), self._max_lemma_len())) as pool:
            jobs = [([list(sentences[i]) for i in shard], batch_size) for shard in shards]
            for shard, rows in zip(shards, pool.map(_worker_run, *zip(*jobs))):
                for i, row in zip(shard, rows):
                    result[i] = row
        return result


_WORKER = None


def _worker_init(folder, quantized, tasks=None, max_lemma_len=None):
    """Per-process setup: one thread, the model loaded once."""
    global _WORKER
    torch.set_num_threads(1)
    _WORKER = load_model(folder)
    if max_lemma_len:
        _WORKER.set_max_lemma_len(max_lemma_len)
    if tasks:
        _WORKER.only(*tasks)
    if quantized:
        _WORKER.quantize()


def _worker_run(sentences, batch_size):
    return _WORKER.annotate(sentences, batch_size=batch_size)


def load_model(path, device="cpu") -> Annotator:
    """Load an exported folder."""
    from safetensors.torch import load_file
    from papie.data.label_encoder import MultiLabelEncoder
    from papie.model import PaPie
    from papie.utils.task import Task
    p = Path(path)
    config = json.loads((p / CONFIG).read_text(encoding="utf8"))
    if config.get("format_version", 0) > FORMAT_VERSION:
        raise ValueError(f"{p} uses format version {config['format_version']}; upgrade papie to read it.")
    mle = MultiLabelEncoder.from_json(str(p / LABELS))
    tasks = {n: Task(**t) for n, t in config["tasks"].items()}
    try:
        model = PaPie(multilabelencoder=mle, tasks_dict=tasks, include_lm=config["include_lm"],
                           model_config=config["model_config"], task_scheduler_config={}, optimizer_config={},
                           lr_scheduler_config={}, candidates=config.get("candidates"))
    except ImportError as e:
        need = pip_line(config["requires"]) if config.get("requires") else "pip install the missing package"
        raise ImportError(f"{p} needs an extra dependency: {need} ({e})") from e
    state = load_file(str(p / WEIGHTS))
    missing, unexpected = model.load_state_dict(state, strict=False)
    real_missing = [k for k in missing if not k.startswith(ALIAS_PREFIXES)]
    if real_missing or unexpected:
        raise ValueError(f"weights do not match the architecture: missing {real_missing[:5]}, unexpected {list(unexpected)[:5]}")
    tagger = Annotator(model, max_sent_len=config.get("inference", {}).get("max_sent_len"), device=device)
    tagger.folder = p
    return tagger


def from_pretrained(repo_or_path, variant: Optional[str] = None, revision: Optional[str] = None, cache_dir=None,
                    token=None, device="cpu", tasks=None, disable=None, max_lemma_len=None,
                    lexicon=None, unknown="model") -> Annotator:
    """Load a model from a local folder or a Hugging Face repo id.

    A repository may hold several ``variants`` (see ``available_variants``); ``variant`` picks one, the default is used
    otherwise. Pin ``revision`` (a commit sha) for reproducibility. Only the model files of the chosen variant are
    downloaded. ``tasks`` keeps only those heads, ``disable`` switches heads off (see ``Annotator.only`` /
    ``Annotator.disable``)."""
    tagger = _from_pretrained(repo_or_path, variant, revision, cache_dir, token, device)
    if max_lemma_len:
        tagger.set_max_lemma_len(max_lemma_len)
    if lexicon is not None:
        tagger.set_lexicon(lexicon, unknown=unknown)
    if tasks:
        tagger.only(*tasks)
    if disable:
        tagger.disable(*disable)
    return tagger


def _from_pretrained(repo_or_path, variant: Optional[str] = None, revision: Optional[str] = None, cache_dir=None,
                    token=None, device="cpu") -> Annotator:
    """Load a model from a local folder or a Hugging Face repo id.

    A repository may hold several ``variants`` (see ``available_variants``); ``variant`` picks one, the default is used
    otherwise. Pin ``revision`` (a commit sha) for reproducibility. Only the model files of the chosen variant are
    downloaded."""
    files = [CONFIG, LABELS, WEIGHTS, CARD]
    if Path(repo_or_path).is_dir():
        root = Path(repo_or_path)
        m = _read_manifest(root)
        if m is None:
            if variant:
                raise ValueError(f"{root} is a single-model folder; it has no variant {variant!r}")
            return load_model(root, device)
        sub, name = _pick(m, variant, str(root))
        tagger = load_model(root / sub, device)
        tagger.variant = name
        return tagger
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import EntryNotFoundError
    repo = str(repo_or_path)
    m = _hub_manifest(repo, revision=revision, cache_dir=cache_dir, token=token)   # None: a single-model repository
    if m is None:
        if variant:
            raise ValueError(f"{repo} is a single-model repository; it has no variant {variant!r}")
        return load_model(snapshot_download(repo_id=repo, revision=revision, cache_dir=cache_dir, token=token,
                                            allow_patterns=files), device)
    sub, name = _pick(m, variant, repo)
    folder = snapshot_download(repo_id=repo, revision=revision, cache_dir=cache_dir, token=token,
                               allow_patterns=[f"{sub}/{f}" for f in files] + [MANIFEST, LEGACY_MANIFEST])
    tagger = load_model(Path(folder) / sub, device)
    tagger.variant = name
    return tagger


# --------------------------------------------------------------------------------------------- combining models
class CombinedAnnotator:
    """Several models behind the ``Annotator`` interface: each one tags the sentences and the labels are merged token by
    token into one record. Use it to put a lemmatizer from one model next to the POS of another, or to run all the
    single-task networks of a legacy PaPie pack.

    ``conflict`` says what happens when two models predict the same head: ``"prefix"`` (the later one is kept apart as
    ``"<name>:<head>"``), ``"first"`` / ``"last"`` (that model wins), ``"error"``. Heads can be switched off
    (``disable``) or restricted (``only``) by their output name; a model whose heads are all off is not run. Each model
    reads the raw tokens itself, so cost grows with the number of models that still have an active head."""

    def __init__(self, annotators, conflict="prefix"):
        if conflict not in ("prefix", "first", "last", "error"):
            raise ValueError(f"conflict must be prefix, first, last or error, not {conflict!r}")
        self.annotators = dict(annotators)          # name -> Annotator
        self.conflict = conflict
        self._off = set()
        self._only = None
        self._plan = self._build_plan()

    def _build_plan(self):
        plan, owner = {}, {}                        # output name -> (model name, head)
        for v, a in self.annotators.items():
            for t in a.tasks:
                out = t
                if out in plan:
                    if self.conflict == "error":
                        raise ValueError(f"head {t!r} is predicted by both {owner[out]!r} and {v!r}; set conflict=")
                    if self.conflict == "first":
                        continue
                    if self.conflict == "prefix":
                        out = f"{v}:{t}"
                plan[out], owner[out] = (v, t), v
        return plan

    @property
    def tasks(self):
        return [o for o in self._plan if o not in self._off and (self._only is None or o in self._only)]

    @tasks.setter
    def tasks(self, names):                         # lets a combination be nested inside another one
        self._only = set(names)

    def only(self, *names):
        _check_tasks(names, list(self._plan), "the combination")
        self._only = set(names)
        return self

    def disable(self, *names):
        _check_tasks(names, list(self._plan), "the combination")
        if not [t for t in self.tasks if t not in names]:
            raise ValueError("cannot disable every head")
        self._off |= set(names)
        return self

    def enable_all(self):
        self._off, self._only = set(), None
        return self

    def quantize(self):
        for a in self.annotators.values():
            a.quantize()
        return self

    def annotate(self, sentences, **kw):
        want = {}                                   # model name -> {output name: head}
        for o in self.tasks:
            v, t = self._plan[o]
            want.setdefault(v, {})[o] = t
        outs = {}
        for v, m in want.items():
            a = self.annotators[v]
            saved = a.tasks
            a.tasks = [t for t in saved if t in m.values()]
            try:
                outs[v] = a.annotate(sentences, **kw)
            finally:
                a.tasks = saved
        merged = []
        for si, sent in enumerate(sentences):
            row = []
            for j, tok in enumerate(sent):
                d = {"token": tok}
                for o in self.tasks:
                    v, t = self._plan[o]
                    d[o] = outs[v][si][j][t]
                row.append(d)
            merged.append(row)
        return merged


class PackAnnotator(CombinedAnnotator):
    """All the networks of one legacy pack (``prefix`` on conflicts)."""


def combine(sources, conflict="error", device="cpu", token=None):
    """Build one tagger from several models.

    ``sources`` is a list or a ``{name: source}`` dict; a source is an ``Annotator`` / ``CombinedAnnotator``, a repo id or
    folder (default variant), a ``(repo, variant)`` pair, or a dict ``{"model": repo, "variant": ..., "revision": ...,
    "pack": "<legacy pack>", "tasks": [...], "disable": [...]}`` (``tasks`` keeps only those heads, ``disable`` drops
    heads of that model). Example::

        tagger = combine({"lat": ("biblissima-textes/pie-thunder-latin", "morph"),
                          "pos": {"model": "my-org/other-pos", "tasks": ["pos"]}}, conflict="first")
    """
    items = list(sources.items()) if isinstance(sources, dict) else [(None, s) for s in sources]
    parts = {}
    for name, s in items:
        opts = {}
        if isinstance(s, dict):
            opts, s = dict(s), s["model"]
            pack = opts.get("pack")
        else:
            pack = None
        if isinstance(s, (tuple, list)):
            s, opts["variant"] = s
        if isinstance(s, (Annotator, CombinedAnnotator)):
            a = s
        elif pack:
            a = from_pretrained_pack(s, pack, revision=opts.get("revision"), token=token, device=device)
        else:
            a = from_pretrained(s, variant=opts.get("variant"), revision=opts.get("revision"), token=token, device=device)
        if opts.get("tasks"):
            a.only(*opts["tasks"])
        if opts.get("disable"):
            a.disable(*opts["disable"])
        label = name or getattr(a, "variant", None) or (Path(str(s)).name if isinstance(s, (str, Path)) else "model")
        base, k = label, 2
        while label in parts:
            label, k = f"{base}{k}", k + 1
        parts[label] = a
    return CombinedAnnotator(parts, conflict=conflict)


def from_pretrained_pack(repo_or_path, pack: str, revision: Optional[str] = None, cache_dir=None, token=None,
                         device="cpu", tasks=None, disable=None) -> PackAnnotator:
    """Load every network of ``pack`` (the variants named ``"<pack>/<model>"``) from a local folder or a Hub repository
    and return them as one tagger."""
    if Path(repo_or_path).is_dir():
        root = Path(repo_or_path)
    else:
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(repo_id=str(repo_or_path), revision=revision, cache_dir=cache_dir, token=token,
                                      allow_patterns=[f"{pack}/*/{f}" for f in (CONFIG, LABELS, WEIGHTS)] + [MANIFEST, LEGACY_MANIFEST]))
    m = _read_manifest(root)
    if m is None:
        raise ValueError(f"{repo_or_path} has no manifest; packs are variants named '<pack>/<model>'")
    names = [v for v in m["variants"] if v.split("/")[0] == pack]
    if not names:
        packs = sorted({v.split("/")[0] for v in m["variants"] if "/" in v})
        raise ValueError(f"no pack {pack!r}; available packs: {packs}")
    loaded = {}
    for v in names:
        a = load_model(root / m["variants"][v]["path"], device)
        a.variant = v
        loaded[v] = a
    pack_tagger = PackAnnotator(loaded, conflict="prefix")
    if tasks:
        pack_tagger.only(*tasks)
    if disable:
        pack_tagger.disable(*disable)
    return pack_tagger


# --------------------------------------------------------------------------------------------- push
def push_to_hub(folder, repo_id, *, private=None, token=None, commit_message="Add papie model",
                revision=None, create_pr=False):
    """Upload an exported folder. A new repository is created **private**; an existing one keeps its visibility unless
    ``private`` is given explicitly (``True`` or ``False``), so a routine push can never change it by accident."""
    from huggingface_hub import HfApi
    folder = Path(folder)
    m = _read_manifest(folder)
    targets = [folder / v["path"] for v in m["variants"].values()] if m else [folder]
    missing = [str((t / f).relative_to(folder)) for t in targets for f in (CONFIG, LABELS, WEIGHTS) if not (t / f).exists()]
    if missing:
        raise FileNotFoundError(f"{folder} is not an exported model (missing {missing}); run export-model first")
    api = HfApi(token=token)
    api.create_repo(repo_id, private=True if private is None else private, exist_ok=True, repo_type="model")
    if private is not None:
        api.update_repo_settings(repo_id, private=private, repo_type="model")
    return api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="model", revision=revision,
                             commit_message=commit_message, create_pr=create_pr)


# --------------------------------------------------------------------------------------------- commands
def export_main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="papie export-model", description="Export a checkpoint as a publishable folder.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--license", default=None, help="license id for the card (e.g. cc-by-4.0); none is assumed")
    ap.add_argument("--language", action="append", default=[], help="ISO 639 code; repeatable")
    ap.add_argument("--description", default="")
    ap.add_argument("--dataset-note", default="", help="free text on the training data for the card")
    ap.add_argument("--metrics", default=None, help="JSON file {name: value} to list in the card")
    ap.add_argument("--max-sent-len", type=int, default=None, help="cut longer sentences when annotating")
    ap.add_argument("--keep-stats", action="store_true", help="keep known/ambiguous-token statistics (large)")
    ap.add_argument("--base-model", default=None, help="repo id of the model this one was fine-tuned from")
    ap.add_argument("--variant", default=None, help="write into <out>/<variant> and register it in <out>/papie.json "
                    "(several variants in one repository; pick one with from_pretrained(variant=...))")
    ap.add_argument("--default", action="store_true", help="make this variant the default one")
    a = ap.parse_args(argv)
    metrics = json.loads(Path(a.metrics).read_text()) if a.metrics else None
    target = Path(a.out) / a.variant if a.variant else a.out
    out = export_model(a.ckpt, target, license=a.license, languages=a.language, description=a.description,
                       metrics=metrics, dataset_note=a.dataset_note, max_sent_len=a.max_sent_len,
                       keep_stats=a.keep_stats, base_model=a.base_model, name=a.variant and f"{Path(a.out).name} / {a.variant}")
    if a.variant:
        cfg = json.loads((out / CONFIG).read_text(encoding="utf8"))
        update_manifest(a.out, a.variant, description=a.description, requires=cfg.get("requires", []), metrics=metrics,
                        make_default=a.default, languages=a.language, dataset_note=a.dataset_note, license=a.license)
    print(f"exported to {out}: " + ", ".join(f"{f.name} {f.stat().st_size / 1e6:.1f} MB" for f in sorted(out.iterdir())))


def push_main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="papie push-model", description="Upload an exported folder to the Hugging Face Hub.")
    ap.add_argument("folder")
    ap.add_argument("repo_id", help="e.g. my-org/pie-thunder-grc-lemma-pos")
    vis = ap.add_mutually_exclusive_group()
    vis.add_argument("--public", action="store_true", help="make the repository public")
    vis.add_argument("--private", action="store_true", help="make the repository private")
    ap.add_argument("--message", default="Add papie model")
    ap.add_argument("--create-pr", action="store_true", help="open a pull request instead of pushing to main")
    a = ap.parse_args(argv)
    private = False if a.public else (True if a.private else None)
    info = push_to_hub(a.folder, a.repo_id, private=private, commit_message=a.message, create_pr=a.create_pr)
    print(f"pushed {a.folder} to {a.repo_id} (visibility {'set to ' + ('private' if private else 'public') if private is not None else 'unchanged; new repositories are private'}): {info}")
