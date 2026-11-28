---
title: "Publishing models"
weight: 9
---
Trained models can be exported as a small folder of plain files, pushed to the [Hugging Face Hub](https://huggingface.co), and pulled back with one call.

{{< diagram "hub" "Checkpoint to Hub to a ready-to-use tagger." >}}

## What a published model is

| File | Content |
|---|---|
| `config.json` | tasks, model options, inference options (`max_sent_len`), format version |
| `label_encoder.json` | vocabularies (bytes or characters, words, one per task); training-set statistics are left out |
| `model.safetensors` | weights |
| `README.md` | model card: tasks, tagsets, size, usage; license, languages, data and results **only if you give them** |

A Lightning `.ckpt` is not published: it is a pickle (loading an untrusted one can run code), it carries optimizer state (the best Latin model: 144 MB against **35 MB** exported), and it stores some tensors twice. The exported folder contains no pickled objects, so pulling a model from the Hub cannot execute code.

## Export, push, pull
```bash
python -m piethunder.cli export-model --ckpt best.ckpt --out my-model \
    --license <license id> --language grc --max-sent-len 120 \
    --dataset-note "Training data and its licence." --metrics results.json

python -m piethunder.cli push-model my-model <org>/<name>          # private by default; --public to publish
```
`results.json` is a plain `{"test:lemma_accuracy": 0.97, …}` mapping, listed in the card as given. Authenticate once with `hf auth login` (or set `HF_TOKEN`); tokens are never written into the folder.

Pulling:
```python
from piethunder.hub import from_pretrained

tagger = from_pretrained("<org>/<name>", revision="<commit sha>")   # or a local folder
tagger.annotate([["Gallia", "est", "omnis", "divisa"]])
# [[{'token': 'Gallia', 'lemma': 'Gallia', 'pos': 'NOMpro'}, …]]
```
`annotate` takes tokenised sentences, batches them by length, cuts sentences longer than `max_sent_len` and joins the pieces again. `tagger.quantize()` switches to INT8 on CPU ([CPU inference]({{< relref "inference" >}})). From the command line, `annotate` accepts the same model:
```bash
python -m piethunder.cli annotate --model <org>/<name> --revision <sha> --input raw.txt --output tagged.tsv
```
Only the four model files are downloaded, and they are cached by the Hub client.

## Practices
- **Pin a revision** (the commit sha) in code and papers; a branch or `main` can change.
- **Push private first**, check the card, then make the repository public.
- **State the data and its licence** in the card (`--dataset-note`, `--license`). No license is assumed: a model can inherit the terms of the data it was trained on.
- **Name for what it is**, for example `pie-thunder-<language>-lemma-pos`, and keep variants (tagset, normalisation, with or without noise) in the card; `--base-model` records a model it was fine-tuned from.
- The `format_version` in `config.json` lets newer versions of the library refuse, with a clear message, a folder they cannot read.

## Checked
Exporting the best Latin checkpoint and loading the folder gave **identical lemma and POS predictions on 6 713 test tokens** (0 differences), in the unit tests an exported tiny model round-trips, the Hub client is mocked (private by default, only model files downloaded), and mismatched weights and newer formats are rejected. Nothing has been uploaded to the Hub from this work.

## Not supported yet
Models that use a frozen external encoder (`byt5`, `soter`: the encoder weights are not in the checkpoint) and models with candidate features (their sources are local files) cannot be exported; the command stops with an explanation.
