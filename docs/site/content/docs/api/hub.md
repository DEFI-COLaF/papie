---
title: "Sharing models"
weight: 6
---
Export a model as a pickle-free folder, push it to the Hugging Face Hub, load it back.

*Generated from the source by `tools/make_api.py`; do not edit by hand.*

## `piethunder.hub`

<pre class="doc">Share trained models: export to a self-contained folder, push it to the Hugging Face Hub, pull it back.

A published model is a folder of plain files, with no pickles (so loading one downloaded from the Hub cannot run code):

    config.json         architecture: tasks, model options, inference options, format version
    label_encoder.json  vocabularies (characters/bytes, words, one per task)
    model.safetensors   weights
    README.md           model card

    python -m piethunder.cli export-model --ckpt best.ckpt --out my-model --license cc-by-4.0 --language grc
    python -m piethunder.cli push-model my-model org/pie-thunder-grc-lemma-pos          # private by default
    &gt;&gt;&gt; from piethunder.hub import from_pretrained
    &gt;&gt;&gt; tagger = from_pretrained(&quot;org/pie-thunder-grc-lemma-pos&quot;, revision=&quot;&lt;commit sha&gt;&quot;)
    &gt;&gt;&gt; tagger.annotate([[&quot;τὰ&quot;, &quot;γὰρ&quot;, &quot;πρὸ&quot;]])

Models with a frozen external encoder (<code>byt5</code> or <code>soter</code>) are not supported yet: their encoder weights are not part
of the checkpoint.</pre>

### `export_model`

```python
export_model(ckpt, out_dir, *, license=None, languages=(), description='', metrics=None, dataset_note='', max_sent_len=None, keep_stats=False, name=None, base_model=None)
```

<pre class="doc">Write the publishable folder for a trained Lightning checkpoint (or a <code>PieThunder</code> instance).</pre>


### `render_card`

```python
render_card(config, mle, n_params, *, license, description, metrics, dataset_note, name, base_model=None)
```

<pre class="doc">Model card. Only states what is known: the license is whatever the publisher passes (none is assumed).</pre>


### class `Annotator`

```python
Annotator(self, model, max_sent_len=None, device='cpu')
```

<pre class="doc">A loaded model that tags tokenised sentences.</pre>


#### `Annotator.quantize`

```python
quantize(self)
```

<pre class="doc">INT8 dynamic quantization (CPU only; about 1.5x faster, accuracy unchanged in our tests).</pre>


#### `Annotator.annotate`

```python
annotate(self, sentences: Sequence[Sequence[str]], batch_size: int=64) -> List[List[Dict[str, str]]]
```

<pre class="doc">Tag tokenised sentences. Returns, per sentence, one dict per token: <code>{&quot;token&quot;: ..., &quot;&lt;task&gt;&quot;: label}</code>.
Sentences longer than <code>max_sent_len</code> are cut into chunks and re-joined.</pre>


### `load_model`

```python
load_model(path, device='cpu') -> Annotator
```

<pre class="doc">Load an exported folder.</pre>


### `from_pretrained`

```python
from_pretrained(repo_or_path, revision: Optional[str]=None, cache_dir=None, token=None, device='cpu') -> Annotator
```

<pre class="doc">Load a model from a local folder or a Hugging Face repo id. Pin <code>revision</code> (a commit sha) for reproducibility.</pre>


### `push_to_hub`

```python
push_to_hub(folder, repo_id, *, private=True, token=None, commit_message='Add pie-thunder model', revision=None, create_pr=False)
```

<pre class="doc">Upload an exported folder. Repositories are created **private** unless <code>private=False</code>.</pre>


### `export_main`

```python
export_main(argv=None)
```


### `push_main`

```python
push_main(argv=None)
```

