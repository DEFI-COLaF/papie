#!/usr/bin/env python
"""Generate the API reference (content/docs/api/*.md) from the package's source with `ast`
(nothing is imported, so no torch needed). Run from docs/site:  python tools/make_api.py"""
import ast
import inspect
import re
import subprocess
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # repository root
OUT = Path(__file__).resolve().parents[1] / "content" / "docs" / "api"

PAGES = [  # (file, title, weight, intro, [modules])
    ("model", "Model and training", 1, "The Lightning module and the network it wraps.",
     ["piethunder/model.py"]),
    ("embeddings", "Embeddings and encoders", 2, "Source encoders (character RNN, frozen ByT5, soter T5) and the sentence encoder.",
     ["piethunder/layers/embedding.py", "piethunder/layers/soter.py", "piethunder/layers/encoder.py",
      "piethunder/layers/attention.py"]),
    ("decoders", "Decoders", 3, "One class per `decoder:` value; `AdvancedAttentionalDecoder` subclasses `AttentionalDecoder`.",
     ["piethunder/layers/decoders/attentional.py", "piethunder/layers/decoders/advanced_attentional.py",
      "piethunder/layers/decoders/levenshtein.py", "piethunder/layers/decoders/masked.py",
      "piethunder/layers/decoders/linear.py", "piethunder/layers/decoders/t5.py"]),
    ("data", "Data", 4, "TSV reader, label encoders, the Lightning data module, input noise and rare-label sampling.",
     ["piethunder/data/label_encoder.py", "piethunder/data/dataset/datamodule.py",
      "piethunder/data/dataset/dataset_tsv.py", "piethunder/data/dataset/dataset_base.py",
      "piethunder/data/noise.py", "piethunder/data/sampling.py"]),
    ("lexicon", "Candidate features", 5, "Sources of candidate (lemma, POS) readings and their feature encoding.",
     ["piethunder/lexicon/sources.py", "piethunder/lexicon/features.py", "piethunder/lexicon/precompute.py"]),
    ("hub", "Sharing models", 6, "Export a model as a pickle-free folder, push it to the Hugging Face Hub, load it back.",
     ["piethunder/hub.py"]),
    ("pretrain", "Pretraining and benchmarking", 7, "Embedding distillation, silver-data pretraining and the CPU benchmark.",
     ["piethunder/pretrain/distill.py", "piethunder/pretrain/teacher.py", "piethunder/pretrain/data.py",
      "piethunder/silver.py", "piethunder/benchmark.py"]),
]


def sig(fn):
    args = ast.unparse(fn.args)
    ret = f" -> {ast.unparse(fn.returns)}" if fn.returns else ""
    return f"({args}){ret}"


def fmt(text):
    """Escape a docstring for HTML; render RST ``literals`` and `names` as <code>."""
    t = escape(text)
    t = re.sub(r"``([^`]+)``", r"<code>\1</code>", t)
    return re.sub(r"(?<![`\w])`([^`\n]+)`(?!`)", r"<code>\1</code>", t)


def doc(node):
    d = ast.get_docstring(node)
    return f'<pre class="doc">{fmt(d)}</pre>\n\n' if d else ""


def public(name):
    return not name.startswith("_")


def render_module(path):
    src = (ROOT / path).read_text(encoding="utf8")
    tree = ast.parse(src)
    mod = path[:-3].replace("/", ".")
    out = [f"## `{mod}`\n"]
    md = ast.get_docstring(tree)
    if md:
        out.append(f'<pre class="doc">{fmt(md)}</pre>\n')
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and public(node.name):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            out.append(f"### class `{node.name}`" + (f" ({bases})" if bases else "") + "\n")
            init = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
            fields = [n for n in node.body if isinstance(n, ast.AnnAssign)]
            if init is not None:
                out.append(f"```python\n{node.name}{sig(init)}\n```\n")
            elif fields:  # dataclass
                lines = [f"    {ast.unparse(f.target)}: {ast.unparse(f.annotation)}"
                         + (f" = {ast.unparse(f.value)}" if f.value is not None else "") for f in fields]
                out.append("```python\n" + "\n".join(lines) + "\n```\n")
            out.append(doc(node))
            if init is not None and ast.get_docstring(init):
                out.append(doc(init))
            for m in node.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and public(m.name):
                    out.append(f"#### `{node.name}.{m.name}`\n\n```python\n{m.name}{sig(m)}\n```\n")
                    out.append(doc(m))
        elif isinstance(node, ast.FunctionDef) and public(node.name):
            out.append(f"### `{node.name}`\n\n```python\n{node.name}{sig(node)}\n```\n")
            out.append(doc(node))
    return "\n".join(out)


def cli_help(cmd):
    try:
        py = ROOT / "env" / "bin" / "python"
        r = subprocess.run([str(py) if py.exists() else sys.executable, "-m", *cmd, "--help"], cwd=ROOT, capture_output=True, text=True, timeout=120)
        return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "(help unavailable in this build)"
    except Exception as e:  # pragma: no cover
        return f"(could not run: {e})"


def options_tables():
    """Task fields and PIEModel constructor options, straight from the source."""
    tree = ast.parse((ROOT / "piethunder/utils/task.py").read_text(encoding="utf8"))
    task = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Task")
    rows = ["| Field | Type | Default |", "|---|---|---|"]
    for f in task.body:
        if isinstance(f, ast.AnnAssign):
            rows.append(f"| `{ast.unparse(f.target)}` | `{ast.unparse(f.annotation)}` | "
                        f"{'`' + ast.unparse(f.value) + '`' if f.value is not None else '*required*'} |")
    tree = ast.parse((ROOT / "piethunder/model.py").read_text(encoding="utf8"))
    tree_model = tree
    pm = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PIEModel")
    init = next(n for n in pm.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    a = init.args
    pos = a.args[1:]
    defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    mrows = ["| Option | Default |", "|---|---|"]
    for arg, dflt in zip(pos, defaults):
        if arg.arg in ("label_encoder", "tasks", "include_lm"):
            continue  # supplied by the framework
        mrows.append(f"| `{arg.arg}` | {'`' + ast.unparse(dflt) + '`' if dflt is not None else '*required*'} |")
    tree = ast.parse((ROOT / "piethunder/data/dataset/datamodule.py").read_text(encoding="utf8"))
    dm = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PieDataModule")
    init = next(n for n in dm.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    pos = init.args.args[1:]
    defaults = [None] * (len(pos) - len(init.args.defaults)) + list(init.args.defaults)
    drows = ["| Option | Type | Default |", "|---|---|---|"]
    for arg, dflt in zip(pos, defaults):
        if arg.arg == "tasks":
            continue  # linked from the top-level `tasks:` list
        ann = f"`{ast.unparse(arg.annotation)}`" if arg.annotation else ""
        drows.append(f"| `{arg.arg}` | {ann} | {'`' + ast.unparse(dflt) + '`' if dflt is not None else '*required*'} |")
    pt = next(n for n in tree_model.body if isinstance(n, ast.ClassDef) and n.name == "PieThunder")
    init = next(n for n in pt.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    pos = init.args.args[1:]
    defaults = [None] * (len(pos) - len(init.args.defaults)) + list(init.args.defaults)
    trows = ["| Option | Default |", "|---|---|"]
    for arg, dflt in zip(pos, defaults):
        if arg.arg in ("multilabelencoder", "tasks_dict"):
            continue  # linked from data
        trows.append(f"| `{arg.arg}` | {'`' + ast.unparse(dflt) + '`' if dflt is not None else '*required*'} |")
    return "\n".join(rows), "\n".join(mrows), "\n".join(drows), "\n".join(trows)


def write(name, title, weight, body):
    (OUT / f"{name}.md").write_text(f'---\ntitle: "{title}"\nweight: {weight}\n---\n{body}', encoding="utf8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.md"):
        if f.name != "_index.md":
            f.unlink()
    note = "*Generated from the source by `tools/make_api.py`; do not edit by hand.*\n\n"
    for name, title, weight, intro, mods in PAGES:
        write(name, title, weight, f"{intro}\n\n{note}" + "\n".join(render_module(m) for m in mods))
    task_t, model_t, data_t, top_t = options_tables()
    write("config", "Configuration options", 8,
          "Every option of the YAML config that is not a Lightning/trainer setting.\n\n" + note +
          "## `tasks:` entries (`Task`)\n\n" + task_t +
          "\n\n## `data:` (`PieDataModule`)\n\n" + data_t +
          "\n\n`noise` and `sampling` are described in [Noise and rare-lemma sampling]({{< relref \"../augmentation\" >}}).\n"
          "\n\n## `model:` (`PieThunder`)\n\n" + top_t +
          "\n\nFine-tuning options (`init_from*`): [Fine-tuning and transfer]({{< relref \"../finetuning\" >}}); `candidates`: "
          "[Candidate features]({{< relref \"../candidates\" >}}).\n"
          "\n\n## `model.model_config` (`PIEModel` constructor)\n\n" + model_t +
          "\n")
    cli = "\n\n".join(f"### `{' '.join(c[2:]) if c[:2] == ['piethunder.cli'] else ' '.join(c)}`\n\n```text\n{cli_help(c)}\n```"
                      for c in (["piethunder.cli", "export-model"], ["piethunder.cli", "push-model"], ["piethunder.cli", "fit-silver"], ["piethunder.cli", "annotate"], ["piethunder.cli", "cpu-benchmark"], ["piethunder.lexicon.precompute"]))
    write("cli", "Command line", 9,
          "All commands run as `python -m piethunder.cli <command>` (or `piethunder <command>` once installed).\n\n" + note +
          "| Command | What it does |\n|---|---|\n| `fit`, `validate`, `test`, `predict` | the Lightning CLI; configured by YAML, several `-c` files merge |\n"
          "| `distill-embeddings` | distil the small T5 encoder (`-c config --set key=value …`) |\n"
          "| `export-model` | export a checkpoint as a publishable folder (safetensors, no pickles) |\n"
          "| `push-model` | upload an exported folder to the Hugging Face Hub (private by default) |\n"
          "| `fit-silver` | pretrain on silver data for a set number of epochs, then fine-tune on gold |\n"
          "| `annotate` | label raw text with a trained model to create silver data |\n"
          "| `cpu-benchmark` | CPU speed and accuracy, fp32 vs INT8 |\n\n"
          "`python -m piethunder.lexicon.precompute` is a separate module.\n\n" + cli + "\n")
    print("wrote", len(list(OUT.glob("*.md"))), "pages")


if __name__ == "__main__":
    main()
