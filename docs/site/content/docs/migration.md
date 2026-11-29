---
title: "From PaPie 0.x / pie-thunder"
weight: 95
---
PaPie 1.0 is the PyTorch-Lightning successor of PaPie 0.x (`pie`); during development it was called *pie-thunder*.

| Before | Now |
|---|---|
| `pip install papie` (0.x, `import pie`) | `pip install papie` (1.x, `import papie`) |
| `pie-extended`, `pie tag` | `papie annotate`, `papie.hub.from_pretrained` |
| `pie-thunder`, `import piethunder`, `piethunder` command | `papie`, `import papie`, `papie` command |
| class `PieThunder` | `papie.model.PaPie` |
| manifest `pie_thunder.json` in Hub repositories | `papie.json` (the old name is still read) |
| a 0.x `.tar` model | `python -m papie.scripts.convert_papie model.tar --out converted/` |

Old Lightning checkpoints and YAML configs that name `piethunder.*` classes still load: importing `papie` serves the old module names. The published Hub repositories keep their `pie-thunder-*` names so pinned revisions and links keep working. A whole `pie-extended` collection is ported with `scripts/legacy/port_legacy.py` (see [Publishing]({{< relref "publishing" >}})).
