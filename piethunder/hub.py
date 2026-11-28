"""Share trained models: export to a self-contained folder, push it to the Hugging Face Hub, pull it back.

A published model is a folder of plain files, with no pickles (so loading one downloaded from the Hub cannot run code):

    config.json         architecture: tasks, model options, inference options, format version
    label_encoder.json  vocabularies (characters/bytes, words, one per task)
    model.safetensors   weights
    README.md           model card

    python -m piethunder.cli export-model --ckpt best.ckpt --out my-model --license cc-by-4.0 --language grc
    python -m piethunder.cli push-model my-model org/pie-thunder-grc-lemma-pos          # private by default
    >>> from piethunder.hub import from_pretrained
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
ALIAS_PREFIX = "model.embedding."   # PIEEmbedding re-registers cemb/wemb under this prefix (duplicate tensors)


def _library_version():
    try:
        from importlib.metadata import version
        return version("pie-thunder")
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------------------------- export
def _slim_label_encoder(mle):
    """JSON of the label encoder without the training-set statistics (known / ambiguous tokens), which only
    serve the known/unknown accuracy splits and make the file large."""
    d = mle.jsonify()
    d["known_tokens"], d["ambiguous_tokens"], d["known_targets"] = [], {t: [] for t in d["ambiguous_tokens"]}, {}
    return d


def export_model(ckpt, out_dir, *, license=None, languages=(), description="", metrics=None, dataset_note="",
                 max_sent_len=None, keep_stats=False, name=None, base_model=None):
    """Write the publishable folder for a trained Lightning checkpoint (or a ``PieThunder`` instance)."""
    from safetensors.torch import save_file
    if isinstance(ckpt, (str, os.PathLike)):
        data = torch.load(ckpt, map_location="cpu", weights_only=False)   # a local, trusted file
        hp, state = data["hyper_parameters"], data["state_dict"]
    else:                                                                    # a PieThunder
        hp = dict(ckpt.hparams)
        hp.update(multilabelencoder=ckpt.multilabelencoder, tasks_dict=ckpt.tasks)
        state = ckpt.state_dict()
    model_config = dict(hp["model_config"])
    if model_config.get("use_byt5") or model_config.get("source_encoder") in ("byt5", "soter"):
        raise ValueError("Models with a frozen external encoder (byt5 / soter) cannot be exported yet.")
    if hp.get("candidates"):
        raise ValueError("Models using candidate features cannot be exported yet (their sources are local files).")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mle = hp["multilabelencoder"]
    tasks = {n: dataclasses.asdict(t) for n, t in hp["tasks_dict"].items()}
    weights = {k: v.detach().cpu().contiguous() for k, v in state.items() if not k.startswith(ALIAS_PREFIX)}
    save_file(weights, str(out / WEIGHTS), metadata={"format": "pt", "library": "pie-thunder"})
    labels = mle.jsonify() if keep_stats else _slim_label_encoder(mle)
    (out / LABELS).write_text(json.dumps(labels, ensure_ascii=False, default=list), encoding="utf8")
    config = {
        "format_version": FORMAT_VERSION,
        "library": "pie-thunder",
        "library_version": _library_version(),
        "tasks": tasks,
        "include_lm": bool(hp.get("include_lm", False)),
        "model_config": model_config,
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
    front = ["---", "library_name: pie-thunder", "pipeline_tag: token-classification"]
    if license:
        front.append(f"license: {license}")
    if langs:
        front += ["language:"] + [f"- {l}" for l in langs]
    if base_model:
        front.append(f"base_model: {base_model}")
    front += ["tags:", "- lemmatization", "- pos-tagging", "- pie-thunder", "---", ""]
    tasks = config["tasks"]
    lines = [f"# {name}", "", description or "Lemmatizer and tagger trained with pie-thunder.", ""]
    lines += ["## Tasks", "", "| Task | Type | Decoder |", "|---|---|---|"]
    for n, t in tasks.items():
        lines.append(f"| `{n}` | {t['level']} | {t['decoder']} |")
    for n, t in tasks.items():
        if t["level"] == "token":
            tags = [s for s in mle.tasks[n].inverse_table if isinstance(s, str) and not s.startswith("<")]
            lines += ["", f"**`{n}` tagset ({len(tags)}):** " + ", ".join(f"`{x}`" for x in tags[:80]) + (" …" if len(tags) > 80 else "")]
    mc = config["model_config"]
    lines += ["", "## Model", "",
              f"{n_params / 1e6:.1f} M parameters; character encoder `{mc.get('cemb_dim')}` × {mc.get('cemb_layers')} layers"
              f" ({mc.get('rnn_cell', 'GRU')}), sentence encoder {mc.get('sent_hidden_size')} × {mc.get('sent_layers')}."]
    if dataset_note:
        lines += ["", "## Training data", "", dataset_note]
    if metrics:
        lines += ["", "## Results", "", "| Set | Metric | Value |", "|---|---|---|"]
        for k, v in metrics.items():
            lines.append(f"| {k.split(':')[0]} | {k.split(':')[-1]} | {v:.4f} |" if isinstance(v, float) else f"| {k} | | {v} |")
    lines += ["", "## Usage", "", "```python", "from piethunder.hub import from_pretrained",
              "", "tagger = from_pretrained(\"<repo id>\")   # pin a revision (commit sha) for reproducibility",
              "tagger.annotate([[\"word\", \"word\", \"…\"]])", "```", "",
              "The model uses [pie-thunder](https://github.com/DEFI-COLaF/pie-thunder). Weights are stored as safetensors; "
              "no pickled objects are loaded.", ""]
    return "\n".join(front + lines)


# --------------------------------------------------------------------------------------------- load
class Annotator:
    """A loaded model that tags tokenised sentences."""

    def __init__(self, model, max_sent_len=None, device="cpu"):
        self.model = model.eval().to(device)
        self.mle = model.multilabelencoder
        self.max_sent_len = max_sent_len
        self.device = device
        self.tasks = [t for t in model.tasks if t != "lm"]

    def quantize(self):
        """INT8 dynamic quantization (CPU only; about 1.5x faster, accuracy unchanged in our tests)."""
        self.model.quantize()
        return self

    def _batch(self, sents):
        from piethunder.utils.torch_utils import pad_batch
        mle = self.mle
        word_ids, wlen = pad_batch([mle.word.transform(s) for s in sents], mle.word.get_pad(), return_lengths=True)
        chars = [c for s in sents for c in mle.char.transform(s)]
        char_ids, clen = pad_batch(chars, mle.char.get_pad(), return_lengths=True)
        return {"word_ids": word_ids.to(self.device), "word_lengths": wlen.to(self.device),
                "char_ids": char_ids.to(self.device), "char_lengths": clen.to(self.device), "raw_words": sents}

    def annotate(self, sentences: Sequence[Sequence[str]], batch_size: int = 64) -> List[List[Dict[str, str]]]:
        """Tag tokenised sentences. Returns, per sentence, one dict per token: ``{"token": ..., "<task>": label}``.
        Sentences longer than ``max_sent_len`` are cut into chunks and re-joined."""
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


def load_model(path, device="cpu") -> Annotator:
    """Load an exported folder."""
    from safetensors.torch import load_file
    from piethunder.data.label_encoder import MultiLabelEncoder
    from piethunder.model import PieThunder
    from piethunder.utils.task import Task
    p = Path(path)
    config = json.loads((p / CONFIG).read_text(encoding="utf8"))
    if config.get("format_version", 0) > FORMAT_VERSION:
        raise ValueError(f"{p} uses format version {config['format_version']}; upgrade pie-thunder to read it.")
    mle = MultiLabelEncoder.from_json(str(p / LABELS))
    tasks = {n: Task(**t) for n, t in config["tasks"].items()}
    model = PieThunder(multilabelencoder=mle, tasks_dict=tasks, include_lm=config["include_lm"],
                       model_config=config["model_config"], task_scheduler_config={}, optimizer_config={},
                       lr_scheduler_config={})
    state = load_file(str(p / WEIGHTS))
    missing, unexpected = model.load_state_dict(state, strict=False)
    real_missing = [k for k in missing if not k.startswith(ALIAS_PREFIX)]
    if real_missing or unexpected:
        raise ValueError(f"weights do not match the architecture: missing {real_missing[:5]}, unexpected {list(unexpected)[:5]}")
    return Annotator(model, max_sent_len=config.get("inference", {}).get("max_sent_len"), device=device)


def from_pretrained(repo_or_path, revision: Optional[str] = None, cache_dir=None, token=None, device="cpu") -> Annotator:
    """Load a model from a local folder or a Hugging Face repo id. Pin ``revision`` (a commit sha) for reproducibility."""
    if Path(repo_or_path).is_dir():
        return load_model(repo_or_path, device)
    from huggingface_hub import snapshot_download
    folder = snapshot_download(repo_id=str(repo_or_path), revision=revision, cache_dir=cache_dir, token=token,
                               allow_patterns=[CONFIG, LABELS, WEIGHTS, CARD])
    return load_model(folder, device)


# --------------------------------------------------------------------------------------------- push
def push_to_hub(folder, repo_id, *, private=True, token=None, commit_message="Add pie-thunder model",
                revision=None, create_pr=False):
    """Upload an exported folder. Repositories are created **private** unless ``private=False``."""
    from huggingface_hub import HfApi
    folder = Path(folder)
    missing = [f for f in (CONFIG, LABELS, WEIGHTS) if not (folder / f).exists()]
    if missing:
        raise FileNotFoundError(f"{folder} is not an exported model (missing {missing}); run export-model first")
    api = HfApi(token=token)
    api.create_repo(repo_id, private=private, exist_ok=True, repo_type="model")
    return api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="model", revision=revision,
                             commit_message=commit_message, create_pr=create_pr)


# --------------------------------------------------------------------------------------------- commands
def export_main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="piethunder export-model", description="Export a checkpoint as a publishable folder.")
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
    a = ap.parse_args(argv)
    metrics = json.loads(Path(a.metrics).read_text()) if a.metrics else None
    out = export_model(a.ckpt, a.out, license=a.license, languages=a.language, description=a.description,
                       metrics=metrics, dataset_note=a.dataset_note, max_sent_len=a.max_sent_len,
                       keep_stats=a.keep_stats, base_model=a.base_model)
    print(f"exported to {out}: " + ", ".join(f"{f.name} {f.stat().st_size / 1e6:.1f} MB" for f in sorted(out.iterdir())))


def push_main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="piethunder push-model", description="Upload an exported folder to the Hugging Face Hub.")
    ap.add_argument("folder")
    ap.add_argument("repo_id", help="e.g. my-org/pie-thunder-grc-lemma-pos")
    ap.add_argument("--public", action="store_true", help="create the repo public (default: private)")
    ap.add_argument("--message", default="Add pie-thunder model")
    ap.add_argument("--create-pr", action="store_true", help="open a pull request instead of pushing to main")
    a = ap.parse_args(argv)
    info = push_to_hub(a.folder, a.repo_id, private=not a.public, commit_message=a.message, create_pr=a.create_pr)
    print(f"pushed {a.folder} to {a.repo_id} ({'public' if a.public else 'private'}): {info}")
