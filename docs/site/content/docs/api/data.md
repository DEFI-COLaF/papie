---
title: "Data"
weight: 4
---
TSV reader, label encoders, the Lightning data module, input noise and rare-label sampling.

*Generated from the source by `tools/make_api.py`; do not edit by hand.*

## `piethunder.data.label_encoder`

<pre class="doc">Original code from pie.data.dataset (LabelEncoder, MultiLabelEncoder): https://github.com/emanjavacas/pie/blob/master/pie/data/dataset.py</pre>

### `identity`

```python
identity(*args)
```


### `compose`

```python
compose(*fns)
```


### class `LabelEncoder` (object)

```python
LabelEncoder(self, level='token', name=None, lower=False, utfnorm=False, utfnorm_type='NFKD', drop_diacritics=False, max_size=None, min_freq=1, pad=True, eos=False, bos=False, mask=False, encoding='char', reserved=(), **meta)
```

<pre class="doc">Label encoder</pre>


#### `LabelEncoder.get_type_stats`

```python
get_type_stats(self)
```

<pre class="doc">Compute number of known types, total number of types and ratio</pre>


#### `LabelEncoder.get_token_stats`

```python
get_token_stats(self)
```

<pre class="doc">Compute number of known tokens, total number of types and ratio</pre>


#### `LabelEncoder.add`

```python
add(self, seq)
```


#### `LabelEncoder.compute_vocab`

```python
compute_vocab(self)
```


#### `LabelEncoder.expand_vocab`

```python
expand_vocab(self)
```


#### `LabelEncoder.register_upper`

```python
register_upper(self)
```

<pre class="doc">Params registers the same vocabulary but in full uppercase

Important when using the upper strategy</pre>


#### `LabelEncoder.preprocess_text`

```python
preprocess_text(self, seq)
```

<pre class="doc">Apply surface level preprocessing such as lowering, unicode normalization</pre>


#### `LabelEncoder.preprocess`

```python
preprocess(self, tseq)
```

<pre class="doc">Full preprocessing pipeline including possible token-level transformations</pre>


#### `LabelEncoder.transform`

```python
transform(self, seq)
```


#### `LabelEncoder.inverse_transform`

```python
inverse_transform(self, seq)
```


#### `LabelEncoder.stringify`

```python
stringify(self, seq, length=None)
```


#### `LabelEncoder.get_pad`

```python
get_pad(self)
```


#### `LabelEncoder.get_eos`

```python
get_eos(self)
```


#### `LabelEncoder.get_bos`

```python
get_bos(self)
```


#### `LabelEncoder.get_unk`

```python
get_unk(self)
```


#### `LabelEncoder.get_mask`

```python
get_mask(self)
```


#### `LabelEncoder.jsonify`

```python
jsonify(self)
```


#### `LabelEncoder.from_json`

```python
from_json(cls, obj)
```


### class `MultiLabelEncoder` (object)

```python
MultiLabelEncoder(self, tasks: List[Task], word_max_size=None, word_min_freq=1, word_lower=False, char_max_size=None, char_min_freq=None, char_lower=False, char_eos=True, char_bos=True, char_encoding='char', **sublekwargs)
```

<pre class="doc">Complex Label encoder for all tasks.</pre>


#### `MultiLabelEncoder.all_label_encoders`

```python
all_label_encoders(self)
```


#### `MultiLabelEncoder.set_tasks`

```python
set_tasks(self, tasks)
```


#### `MultiLabelEncoder.add_task`

```python
add_task(self, name, **meta)
```


#### `MultiLabelEncoder.fit`

```python
fit(self, lines, expand_mode=False, skip_fitted=False)
```

<pre class="doc">Fit all LabelEncoder objects contained in this instance on the given data to create their label-to-id tables

Parameters
===========
lines (iterator): tuples of (Input, Tasks)
expand_mode (bool): True to continue fitting all LabelEncoders with new data,
    keeping all labels already assigned and adding new ones as seen in the new data.
skip_fitted (bool): True to skip already fitted label encoders instead of raising an error.
    skip_fitted and expand_mode are exclusive.</pre>


#### `MultiLabelEncoder.fit_reader`

```python
fit_reader(self, reader, expand_mode=False, skip_fitted=False)
```

<pre class="doc">fit reader in a non verbose way (to warn about parsing issues)</pre>


#### `MultiLabelEncoder.set_known_and_ambiguous_tokens`

```python
set_known_and_ambiguous_tokens(self, train_reader)
```

<pre class="doc">Retrieves known and ambiguous token for all label encoders, for one dataset

:param train_reader: instance of a subclass of piethunder.data.dataset.dataset_base.Reader
:return: Known set of tokens, ambiguous token par task (Dict[task, Set[str])</pre>


#### `MultiLabelEncoder.transform`

```python
transform(self, sents: Union[List[Sentence], List[Tuple[Sentence, DictGT]]])
```

<pre class="doc">Parameters
===========
sents : list of Example&#x27;s

Returns
===========
tuple of (word, char), task_dict

    - word: list of integers
    - char: list of integers where each list represents a word at the
        character level
    - task_dict: Dict to corresponding integer output for each task</pre>


#### `MultiLabelEncoder.jsonify`

```python
jsonify(self)
```


#### `MultiLabelEncoder.save`

```python
save(self, path)
```


#### `MultiLabelEncoder.from_dict`

```python
from_dict(cls, contents)
```


#### `MultiLabelEncoder.from_json`

```python
from_json(cls, path)
```


## `piethunder.data.dataset.datamodule`

### class `PieDataModule` (L.LightningDataModule)

```python
PieDataModule(self, path_train, path_val, path_test, tasks: List[Task], multilabelencoder: dict, dataset_params: dict, reader_params: dict, dataloader_hparams: dict, sampling: Optional[dict]=None, noise: Optional[dict]=None)
```


<pre class="doc"><code>sampling</code>: up-sample sentences with rare labels in the training set (see
<code>piethunder.data.sampling</code>). <code>noise</code>: input-noise strategies for the training set only
(see <code>piethunder.data.noise</code>). Both are top-level <code>data</code> keys so a small yaml can be layered
on any config with <code>-c</code>.</pre>


#### `PieDataModule.get_subset_opts`

```python
get_subset_opts(opts, subset)
```


#### `PieDataModule.prepare_data`

```python
prepare_data(self)
```


#### `PieDataModule.setup`

```python
setup(self, stage: str)
```


#### `PieDataModule.train_dataloader`

```python
train_dataloader(self)
```


#### `PieDataModule.val_dataloader`

```python
val_dataloader(self)
```


#### `PieDataModule.test_dataloader`

```python
test_dataloader(self)
```


### class `DataCollatorForPIE`

```python
DataCollatorForPIE(self, label_encoder: MultiLabelEncoder)
```

<pre class="doc">Data collator for PieDataset inputs


for input = {
    &quot;raw_words&quot;: list sent_words,
    &quot;word_ids&quot;: list word_ids,
    &quot;word_lengths&quot;: int len(sent_words),
    &quot;char_ids&quot;: list char_ids,
    &quot;char_lengths&quot;: list char_lengths,
    &quot;raw_tasks&quot;: dict {task: list sent_task_labels},
    &quot;tasks_encoded&quot;: dict {task: list task_encoded}
}
returns:
batch = {
    &quot;raw_words&quot;: list [sent_1_words, sent_2_words, ...],
    &quot;word_ids&quot;: padded tensor [word_ids_1, word_ids_2, ...],
    &quot;word_lengths&quot;: tensor [len(sent_1_words),len(sent_2_words)],
    &quot;char_ids&quot;: padded tensor [char_ids_1, char_ids_2, ...],
    &quot;char_lengths&quot;: padded tensor [char_lengths_1, char_lengths_2, ...],
    &quot;raw_tasks&quot;: dict {task: list [sent_1_task_labels, sent_2_task_labels, ...]},
    &quot;tasks_encoded&quot;: dict {task: padded tensor [task_encoded_1, tasks_encoded_2, ...]
}</pre>


## `piethunder.data.dataset.dataset_tsv`

### class `TSVReader` (Reader)

```python
TSVReader(self, path, tasks, sep='\t', tasks_columns: dict=None, header=None, encoding='utf-8', max_sents=None)
```


#### `TSVReader.check_tasks`

```python
check_tasks(self)
```


#### `TSVReader.readsents`

```python
readsents(self)
```


### `split_lengths`

```python
split_lengths(forms, max_len, split_chars=None, min_ratio=0.25)
```

<pre class="doc">Chunk lengths for a sentence of <code>forms</code> (one string per token) longer than <code>max_len</code>.

Without <code>split_chars</code> the sentence is cut every <code>max_len</code> tokens. With it, each cut is moved back
to just after the last token whose *last character* is in <code>split_chars</code> (punctuation, also when glued
to the word), provided that leaves a chunk of at least <code>min_ratio * max_len</code> tokens; otherwise the cut
stays at <code>max_len</code>.</pre>


### class `PieDatasetFromTSV` (PieDataset, TSVReader)

```python
PieDatasetFromTSV(self, path, tasks_names, label_encoder, sep='\t', tasks_columns: dict=None, header=None, max_sents=None, max_sent_len=None, encoding='utf-8', noise=None, split_chars=None)
```


<pre class="doc"><code>noise</code>: input-noise strategies applied to the words of each sample (see
<code>piethunder.data.noise</code>); labels are never changed. Set it for the training set only.</pre>


#### `PieDatasetFromTSV.sentence_labels`

```python
sentence_labels(self, task)
```

<pre class="doc">Gold labels of <code>task</code> for every sample, in dataset order (one pass over the file).</pre>


#### `PieDatasetFromTSV.create_sent_start_index`

```python
create_sent_start_index(self)
```

<pre class="doc">Offsets of all samples (sentences are split across multiple lines, 1 per token).

A sentence longer than <code>max_sent_len</code> tokens is cut into chunks (<code>split_lengths</code>), each indexed
as its own sample; <code>self.sent_lengths[i]</code> is the number of tokens of sample <code>i</code>.</pre>


## `piethunder.data.dataset.dataset_base`

### class `Reader` (ABC)

```python
Reader(self, path, tasks, encoding='utf-8', max_sents=None)
```


#### `Reader.check_tasks`

```python
check_tasks(self)
```


### class `PieDataset` (Reader, Dataset)

```python
PieDataset(self, path, tasks, label_encoder, max_sents=None, max_sent_len=None, encoding='utf-8')
```


## `piethunder.data.noise`

<pre class="doc">Input noise for training (data augmentation): the input words are perturbed, the gold labels are not.

Configure under <code>data.noise</code> (training set only)::

  data:
    noise:
        uppercase:      {ratio: 0.1}                      # whole sentence in capitals (PaPie&#x27;s strategy)
        titlecase:      {ratio: 0.1, word_ratio: 0.3}     # capitalise some words
        drop_diacritics: {ratio: 0.1, word_ratio: 0.5}    # strip combining marks
        char_noise:     {ratio: 0.1, char_ratio: 0.03, ops: [delete, duplicate, swap, substitute]}
        char_map:       {ratio: 0.2, word_ratio: 0.5, map: {u: v, v: u, i: j, j: i}}   # orthographic variants

<code>ratio</code> is the probability that a strategy is applied to a given sentence; the other ratios act inside the
sentence. Strategies run in the order listed. With a character (non-byte) vocabulary, <code>uppercase</code> and
<code>titlecase</code> need the upper-case characters in the vocabulary (<code>multilabelencoder.noise_strategies.uppercase</code>
registers them, as in PaPie); byte encoding needs nothing.</pre>

### `uppercase`

```python
uppercase(words, rng, **_)
```


### `lowercase`

```python
lowercase(words, rng, **_)
```


### `titlecase`

```python
titlecase(words, rng, word_ratio=0.3, **_)
```


### `drop_diacritics`

```python
drop_diacritics(words, rng, word_ratio=0.5, **_)
```


### `char_noise`

```python
char_noise(words, rng, char_ratio=0.03, ops=('delete', 'duplicate', 'swap', 'substitute'), **_)
```


### `char_map`

```python
char_map(words, rng, map=None, word_ratio=0.5, char_ratio=1.0, **_)
```


### `validate`

```python
validate(noise: Optional[dict])
```


### `apply_noise`

```python
apply_noise(words: List[str], noise: Optional[dict], rng: Optional[random.Random]=None) -> List[str]
```

<pre class="doc">Return the (possibly) perturbed copy of a sentence&#x27;s words; <code>noise</code> as described above.</pre>


## `piethunder.data.sampling`

<pre class="doc">Training-set sampling that up-samples sentences containing rare labels (typically rare lemmas).

Configure under <code>data.sampling</code> (training set only)::

  data:
    sampling:
        task: lemma            # task whose label frequencies drive the weights
        method: power          # power | threshold
        alpha: 0.5             # power: token weight = (freq / median freq) ** -alpha
        rare_threshold: 5      # threshold: labels seen &lt;= this many times are rare
        boost: 4.0             # threshold: weight of a rare token
        aggregate: max         # sentence weight from its tokens: max | mean
        max_weight: 10         # clip token weights to [1, max_weight]
        epoch_size: null       # sentences drawn per epoch (default: the training-set size)

Sentences are drawn with replacement in proportion to their weight, so rare labels are seen more often per
epoch and frequent ones slightly less. <code>describe</code> reports the effect before training starts.</pre>

### `label_frequencies`

```python
label_frequencies(sent_labels: Sequence[Sequence[str]]) -> Counter
```


### `sentence_weights`

```python
sentence_weights(sent_labels: Sequence[Sequence[str]], method='power', alpha=0.5, reference_count=50, rare_threshold=5, boost=4.0, aggregate='max', max_weight=10.0) -> List[float]
```


### `describe`

```python
describe(sent_labels: Sequence[Sequence[str]], weights: Sequence[float], rare_threshold=5) -> Dict[str, float]
```

<pre class="doc">Expected share of rare-label tokens per epoch, uniform vs weighted sampling.</pre>

