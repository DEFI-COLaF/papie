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

### `public_candidates`

```python
public_candidates(cfg)
```

<pre class="doc">Candidate-feature config safe to publish: only self-contained sources (Collatinus, importable callables) are
allowed, and local paths (<code>package_path</code>, <code>cache_path</code>) are removed.</pre>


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


### `update_manifest`

```python
update_manifest(root, variant, *, description='', requires=(), metrics=None, make_default=False, languages=(), dataset_note='', license=None)
```

<pre class="doc">Register <code>variant</code> (a sub-folder of <code>root</code> written by <code>export_model</code>) in <code>root/pie_thunder.json</code> and
refresh the repository card. A repository with a manifest holds several models that <code>from_pretrained</code> can pick
between with <code>variant=</code>; the first registered one is the default unless another is marked.</pre>


### `render_repo_card`

```python
render_repo_card(name, manifest, license=None)
```


### `available_variants`

```python
available_variants(repo_or_path, revision=None, token=None)
```

<pre class="doc">Names of the variants of a local folder or Hub repo (<code>[]</code> for a single-model repository).</pre>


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
from_pretrained(repo_or_path, variant: Optional[str]=None, revision: Optional[str]=None, cache_dir=None, token=None, device='cpu') -> Annotator
```

<pre class="doc">Load a model from a local folder or a Hugging Face repo id.

A repository may hold several <code>variants</code> (see <code>available_variants</code>); <code>variant</code> picks one, the default is used
otherwise. Pin <code>revision</code> (a commit sha) for reproducibility. Only the model files of the chosen variant are
downloaded.</pre>


### `push_to_hub`

```python
push_to_hub(folder, repo_id, *, private=None, token=None, commit_message='Add pie-thunder model', revision=None, create_pr=False)
```

<pre class="doc">Upload an exported folder. A new repository is created **private**; an existing one keeps its visibility unless
<code>private</code> is given explicitly (<code>True</code> or <code>False</code>), so a routine push can never change it by accident.</pre>


### `export_main`

```python
export_main(argv=None)
```


### `push_main`

```python
push_main(argv=None)
```

