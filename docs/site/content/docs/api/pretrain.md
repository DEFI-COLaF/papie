---
title: "Pretraining and benchmarking"
weight: 7
---
Embedding distillation, silver-data pretraining and the CPU benchmark.

*Generated from the source by `tools/make_api.py`; do not edit by hand.*

## `piethunder.pretrain.distill`

<pre class="doc">Feature distillation of a tiny soter-style student encoder from a frozen T5 teacher.

Both models see the same NFD byte sequence of each word; the loss is applied on the
aligned per-byte states of every word&#x27;s target form. Run with::

    python -m piethunder.cli distill-embeddings -c configs/distill_soter.yaml [--key value ...]

The student checkpoint (<code>student.pt</code> = encoder <code>state_dict</code>; <code>student.json</code> =
its settings) loads into <code>SoterEmbedding(soter_init=&#x27;checkpoint&#x27;, checkpoint=...)</code>.</pre>

### `feature_loss`

```python
feature_loss(pred, target, kind)
```


### `relational_loss`

```python
relational_loss(s, t, word_ids)
```

<pre class="doc">MSE between within-word cosine Gram matrices (dimension-agnostic).</pre>


### class `Distiller` (nn.Module)

```python
Distiller(self, cfg)
```


#### `Distiller.infill_loss`

```python
infill_loss(self, sentences, rng)
```


#### `Distiller.fill_exact`

```python
fill_exact(self, sentences, rng)
```

<pre class="doc">Greedy exact-match of the refilled word (the real infilling metric).</pre>


#### `Distiller.forward`

```python
forward(self, sentences, rng=None)
```


### `sentence_stream`

```python
sentence_stream(cfg, split, epoch=0)
```

<pre class="doc">Sentences for <code>split</code> (&#x27;train&#x27; | &#x27;val&#x27;).</pre>


### `evaluate`

```python
evaluate(model, cfg)
```

<pre class="doc">Returns <code>(val_loss, val_cos, extras)</code>; extras has <code>fill_exact</code> with infilling.</pre>


### `save_student`

```python
save_student(model, cfg, path_dir, tag='student')
```

<pre class="doc"><code>&lt;tag&gt;.pt</code> = encoder state_dict (loads into <code>SoterEmbedding(soter_init=&#x27;checkpoint&#x27;)</code>);
<code>&lt;tag&gt;_head.pt</code> = its Linear+LayerNorm head (<code>head_checkpoint</code>); <code>&lt;tag&gt;_decoder.pt</code> =
the infilling-pretrained T5 decoder (<code>t5_checkpoint</code> of a <code>decoder: t5</code> task).</pre>


### `train`

```python
train(cfg)
```


### `load_config`

```python
load_config(argv)
```


### `main`

```python
main(argv=None)
```


## `piethunder.pretrain.teacher`

<pre class="doc">Frozen T5 teacher: per-word byte-span states from plain (un-prompted) sentences.</pre>

### `span_index`

```python
span_index(sent_or_row, starts, ends)
```

<pre class="doc">Flat gather indices for many <code>[start, end)</code> spans at once.

<code>sent_or_row</code>/<code>starts</code>/<code>ends</code> are 1-D tensors (one entry per span). Returns
<code>(span_id, row, pos)</code> with one entry per covered position, in span order, so
<code>hidden[row, pos]</code> concatenates every span&#x27;s states with a single gather instead
of a Python loop of tiny slices.</pre>


### class `TeacherEncoder`

```python
TeacherEncoder(self, model_name, device='cuda', dtype=torch.bfloat16)
```

<pre class="doc">Wraps a frozen <code>T5EncoderModel</code> (decoder discarded).

<code>word_states(sentences, layers)</code> encodes each sentence as
<code>&quot; &quot;.join(words)</code> bytes (+ <code>&lt;/s&gt;</code>) and returns, per requested hidden-state
layer, the flat concatenation of every word&#x27;s byte-span states in
sentence-major word order -- the same order/length as the student&#x27;s target
spans, which makes the two byte-aligned 1:1.

<code>layers</code> index <code>hidden_states</code> (0 = embeddings, <code>num_layers</code> = final).</pre>


#### `TeacherEncoder.word_states`

```python
word_states(self, sentences, layers)
```


## `piethunder.pretrain.data`

<pre class="doc">Raw-text reader for embedding distillation.

Streams parquet files (e.g. <code>comma-project/pen-alignment-pairs</code>), takes one text
field, optionally filters on a <code>lang</code> column, normalises it and chops each row
into pseudo-sentences of at most <code>max_words</code> whitespace-separated words.</pre>

### `split_sentences`

```python
split_sentences(text: str, normalization: str, max_words: int, min_words: int=1) -> List[List[str]]
```


### `iter_parquet_sentences`

```python
iter_parquet_sentences(pattern: str, field: str='target', normalization: str='NFD', max_words: int=24, lang: Optional[List[str]]=None, lang_field: str='lang', shuffle_files: bool=False, seed: int=0, skip_rows: int=0) -> Iterator[List[str]]
```


### `batched`

```python
batched(it: Iterator, size: int, shuffle_buffer: int=0, seed: int=0) -> Iterator[list]
```

<pre class="doc">Group an iterator into lists of <code>size</code>, with an optional shuffle buffer.</pre>


### class `PlainTextMixture`

```python
PlainTextMixture(self, sources, normalization='NFD', max_words=24, min_words=3, val_fraction=0.02, seed=0)
```

<pre class="doc">i.i.d. sampler of pseudo-sentences from weighted plain-text corpora.

<code>sources</code>: list of <code>{glob: str | [str], weight: float, exclude: [substr]}</code>.
Each draw picks a source (by weight), a file **uniformly** within it (so a huge
file does not swamp small ones), a random byte offset in that file, reads the
next full line, picks one sentence (random <code>max_words</code> window if longer).

The last <code>val_fraction</code> of every file is held out: <code>split=&#x27;train&#x27;</code> only
starts lines in <code>[0, 1-val_fraction)</code> of a file, <code>split=&#x27;val&#x27;</code> in the tail.</pre>


#### `PlainTextMixture.stream`

```python
stream(self, split='train', n=None)
```

<pre class="doc">Infinite (<code>n=None</code>) or <code>n</code>-long stream of sentences (lists of words).</pre>


## `piethunder.silver`

<pre class="doc">Silver-data pretraining followed by gold fine-tuning, and silver-data creation.

<code>fit-silver</code> — train for a *manual number of epochs on silver data* (automatically annotated,
noisier, usually much larger), then fine-tune on the gold data with the usual early stopping::

    python -m piethunder.cli fit-silver -c config.yaml --silver silver.tsv --silver-epochs 5

<code>annotate</code> — produce a silver TSV by running a trained model over raw text::

    python -m piethunder.cli annotate -c config.yaml --ckpt teacher.ckpt --input raw.txt --output silver.tsv

Both stages run through the ordinary <code>fit</code> command, so every config option applies unchanged.</pre>

### `deep_merge`

```python
deep_merge(a, b)
```


### `load_config`

```python
load_config(paths)
```


### `plan_silver`

```python
plan_silver(cfg, silver_path, silver_epochs, workdir, vocab_path=None)
```

<pre class="doc">Build the two stage configs. Pure function (no I/O) so it can be inspected and tested.

Stage A trains on <code>silver_path</code> for exactly <code>silver_epochs</code> epochs: early stopping is dropped
and the only checkpoint kept is <code>last.ckpt</code> in <code>&lt;workdir&gt;/silver_ckpt</code>. Stage B is the original
config on the gold data, warm-started from that checkpoint (<code>model.init_from</code>). Both stages use one
label encoder, built from gold + silver so that neither vocabulary is truncated.</pre>


### `fit_silver`

```python
fit_silver(argv=None)
```


### `read_raw`

```python
read_raw(path, header=False)
```

<pre class="doc">Raw input -&gt; list of token lists. A TSV (tabs in the first line, tokens in column 0, blank line
between sentences) or plain text (one sentence per line, whitespace-separated tokens).</pre>


### `format_silver`

```python
format_silver(sents, preds, tasks_columns, header=True)
```

<pre class="doc">TSV text with every task at its configured column (other columns <code>_</code>). <code>preds[task]</code> is a
flat list of labels, sentence-major.</pre>


### `annotate`

```python
annotate(argv=None)
```


## `piethunder.benchmark`

<pre class="doc"><code>piethunder cpu-benchmark</code>: CPU inference speed and accuracy of a trained checkpoint,
with and without dynamic INT8 quantization, at one or several thread counts.

    python -m piethunder.cli cpu-benchmark -c config.yaml --ckpt best.ckpt         [--test test.tsv] [--tokens 20000] [--threads 1,8] [--variants fp32,int8]

The same random sample of the test file (sentences chunked to <code>--max-sent-len</code> words) is run
through every (variant, threads) pair after a warm-up batch; tokens per second covers
<code>model.predict</code> (free-running decoding) only. Accuracy is exact match per task against the
gold columns named in the config. Compare ratios, not absolute values, on a busy machine.</pre>

### `sample_test_file`

```python
sample_test_file(test_path, out_path, tokens=20000, max_sent_len=35, seed=0, header=True)
```

<pre class="doc">Write a random sample (about <code>tokens</code> tokens) of <code>test_path</code> to <code>out_path</code>; returns
the sentences as lists of TSV fields.</pre>


### `run_variant`

```python
run_variant(load, batches, tasks, variant, threads)
```


### `format_table`

```python
format_table(rows, tasks)
```


### `main`

```python
main(argv=None)
```

