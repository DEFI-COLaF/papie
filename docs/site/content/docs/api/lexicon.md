---
title: "Candidate features"
weight: 5
---
Sources of candidate (lemma, POS) readings and their feature encoding.

*Generated from the source by `tools/make_api.py`; do not edit by hand.*

## `piethunder.lexicon.sources`

<pre class="doc">Candidate sources: external analyzers or dictionaries that propose the possible
(lemma, POS) readings of a word form.

A source is anything with <code>candidates(form) -&gt; list[Candidate]</code> (and optionally
<code>pos_tags()</code> to advertise its tagset). Sources are described in YAML as ::

    - name: dictionary            # built-in: dictionary | collatinus | callable
      path: latin/train.tsv       # ... + that source&#x27;s own options
    - class_path: my_pkg.MySource # or any importable class (Lightning style)
      init_args: {...}

<code>build_source(spec)</code> turns one such spec into an instance; <code>CachedSource</code> wraps it
so each distinct form is analysed once (and can be persisted to JSON for offline
precomputation).</pre>

### class `Candidate`

```python
    lemma: str
    pos: Optional[str] = None
    count: int = 1
```


### class `CandidateSource`

<pre class="doc">Interface. Implement <code>candidates</code>; <code>pos_tags</code> is optional.</pre>


#### `CandidateSource.candidates`

```python
candidates(self, form: str) -> List[Candidate]
```


#### `CandidateSource.pos_tags`

```python
pos_tags(self) -> Optional[List[str]]
```


### class `DictionarySource` (CandidateSource)

```python
DictionarySource(self, path=None, form_col=0, lemma_col=1, pos_col=2, header=True, sep='\t', lowercase_fallback=True, min_count=1, normalization=None, table=None)
```

<pre class="doc">form -&gt; {(lemma, pos): count} read from a TSV (e.g. the training data).

Leakage warning: built from the *training* set, a word&#x27;s own gold reading is always
in its candidates, so the model can learn to over-trust them. Mitigate with
<code>min_count</code> (drop rare readings), candidate dropout in <code>CandidateFeatures</code>, or by
pointing <code>path</code> at a *different* split/corpus than the one being trained on.</pre>


#### `DictionarySource.pos_tags`

```python
pos_tags(self)
```


#### `DictionarySource.candidates`

```python
candidates(self, form)
```


### class `CollatinusSource` (CandidateSource)

```python
CollatinusSource(self, tag_map=None, lemma_map=None, compiled=True, normalization=None, lowercase=False, package_path=None)
```

<pre class="doc">Latin candidates from <code>pycollatinus</code> (a port of Collatinus; <code>pip install pycollatinus</code>).

<code>tag_map</code> maps Collatinus&#x27; POS / morphology strings onto the model&#x27;s tagset: a list of
<code>[regex, tag-or-list-of-tags]</code> applied in order to <code>&quot;&lt;pos&gt; &lt;morph&gt;[ UPPER]&quot;</code> (first match wins); unmatched
readings keep <code>pos=None</code> (they still count for lemma features). <code>lemma_map</code> is an
optional <code>{collatinus_lemma: dataset_lemma}</code> alias table (conventions differ).</pre>


#### `CollatinusSource.pos_tags`

```python
pos_tags(self)
```


#### `CollatinusSource.candidates`

```python
candidates(self, form)
```


### class `CallableSource` (CandidateSource)

```python
CallableSource(self, function, pos_tags=None)
```

<pre class="doc">Wrap any <code>module:function</code> mapping a form to a list of <code>lemma</code>, <code>(lemma, pos)</code>,
or <code>{&quot;lemma&quot;:..,&quot;pos&quot;:..}</code> readings.</pre>


#### `CallableSource.pos_tags`

```python
pos_tags(self)
```


#### `CallableSource.candidates`

```python
candidates(self, form)
```


### class `CachedSource` (CandidateSource)

```python
CachedSource(self, source: CandidateSource, cache_path=None)
```

<pre class="doc">Analyse every distinct form once; optionally load/persist the results as JSON.</pre>


#### `CachedSource.pos_tags`

```python
pos_tags(self)
```


#### `CachedSource.candidates`

```python
candidates(self, form)
```


#### `CachedSource.save`

```python
save(self, path=None)
```


### `build_source`

```python
build_source(spec) -> CandidateSource
```

<pre class="doc">Instantiate a source from a config dict (see module docstring); instances pass through.</pre>


## `piethunder.lexicon.features`

<pre class="doc">Categorical encoding of candidate (lemma, POS) readings as model features.

For each word and each source the features are ::

    [ POS multi-hot (|pos_vocab|) | stats (4) | hashed lemma bag (lemma_hash_dim) ]

stats = [log1p(#lemmas), log1p(#pos), unknown (no candidate), ambiguous (&gt;1 lemma or POS)].
Rows are concatenated across sources and projected (zero-initialised, so training starts
exactly at the no-candidates model) to the embedding dimension, then *added* to the word
vector (<code>inject: emb</code>) and/or to every byte/char state of the word (<code>inject: outs</code>).
<code>dropout</code> zeroes a word&#x27;s candidates in training (so the model copes with missing /
wrong analyses; the row then looks like an unknown word).</pre>

### class `CandidateFeatures` (nn.Module)

```python
CandidateFeatures(self, sources: Sequence, emb_dim: int, outs_dim: Optional[int]=None, pos_vocab: Optional[List[str]]=None, inject: Sequence[str]=('emb',), lemma_hash_dim: int=0, dropout: float=0.0, lowercase: bool=False)
```


#### `CandidateFeatures.featurize`

```python
featurize(self, raw_words, device=None)
```

<pre class="doc">(N words, feature_dim), sentence-major flat order (same as the char/byte encoders).</pre>


#### `CandidateFeatures.forward`

```python
forward(self, emb, cemb_outs, src_lengths, raw_words, wlen)
```

<pre class="doc">Return <code>(emb, cemb_outs)</code> with the candidate features added.

<code>emb</code> is (words, batch, d) time-major; <code>cemb_outs</code> is (T, N flat words, d_outs).</pre>


## `piethunder.lexicon.precompute`

<pre class="doc">Precompute candidates for every form of a config&#x27;s data, save the caches, and print an
*oracle* report (how often the gold lemma / POS is among the candidates).

    python -m piethunder.lexicon.precompute -c configs/x.yaml [--split dev] [--no-save]

Reads <code>model.candidates.sources</code> and the data paths / task columns from the
same config the model trains with; sources with a <code>cache_path</code> are persisted there.</pre>

### `read_tsv`

```python
read_tsv(path, cols, header=True)
```


### `deep_merge`

```python
deep_merge(a, b)
```


### `main`

```python
main(argv=None)
```

