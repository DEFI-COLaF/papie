---
title: "Embeddings and encoders"
weight: 2
---
Source encoders (character RNN, frozen ByT5, soter T5) and the sentence encoder.

*Generated from the source by `tools/make_api.py`; do not edit by hand.*

## `piethunder.layers.embedding`

<pre class="doc">Largely taken from pie.models.embedding: https://github.com/emanjavacas/pie/blob/0ca4311a57b2439994e5fcdc02f4d008ee268a9c/pie/models/embedding.py</pre>

### class `WordEmbedding` (nn.Module)

```python
WordEmbedding(self, num_embeddings, embedding_dim, label_encoder, dropout=0.0)
```

<pre class="doc">Module for word embeddings</pre>


#### `WordEmbedding.forward`

```python
forward(self, word)
```


#### `WordEmbedding.word_dropout`

```python
word_dropout(self, inp)
```

<pre class="doc">Drop input words based on frequency

Originally, this method was in pie.torch_utils</pre>


### class `RNNEmbedding` (nn.Module)

```python
RNNEmbedding(self, num_embeddings, embedding_dim, padding_idx=None, num_layers=1, dropout=0.0, cell='GRU')
```

<pre class="doc">Create module with 1 Embeddings layer followed with a bidirectional RNN-like module (1+ layer(s))</pre>


#### `RNNEmbedding.enable_cache`

```python
enable_cache(self, maxsize=100000)
```

<pre class="doc">Enable the inference char-embedding cache (e.g. for serving).</pre>


#### `RNNEmbedding.disable_cache`

```python
disable_cache(self)
```


#### `RNNEmbedding.clear_cache`

```python
clear_cache(self)
```


#### `RNNEmbedding.forward`

```python
forward(self, char, nchars, nwords)
```

<pre class="doc">Forward pass of the RNNEmbedding module.

Parameters
===========
char : torch.Tensor
    Tensor of shape ((longest_word x) batch_words) containing the character indices
    for each word in the batch.
nchars : torch.Tensor
    Tensor of shape (batch_words,) representing the number of characters per word.
nwords : torch.Tensor
    Tensor of shape (batch_sentences,) representing the number of words per sentence.

Returns
=======
emb : torch.Tensor
    Tensor of shape (longest_sentence, batch_sentences, 2 * hidden_dim) containing
    the final word embeddings, where longest_sentence = max(nwords).
outs : torch.Tensor
    Tensor of shape (longest_word, batch_words, 2 * hidden_dim) containing
    the character-level RNN outputs, where longest_word = max(nchars).</pre>


### class `ByT5Embedding` (nn.Module)

```python
ByT5Embedding(self, model_name='google/byt5-small', num_layers=1, output_dim=400, dropout=0.0, normalization=None)
```

<pre class="doc">Frozen ByT5 (HuggingFace) source encoder, a drop-in replacement for
<code>RNNEmbedding</code>.

Encodes each sentence&#x27;s raw bytes *contextually* (the whole sentence at
once, so every byte attends over the full sentence) with the **first
<code>num_layers</code> encoder blocks** of a frozen ByT5, then derives the per-word
representations the rest of the model expects:

- <code>emb</code>  : <code>(longest_sentence_words, batch_sentences, output_dim)</code> -- a
  masked mean-pool of each word&#x27;s byte states (feeds the sentence encoder or,
  with the encoder bypassed, the decoders directly).
- <code>outs</code> : <code>(longest_word_bytes, batch_words, output_dim)</code> -- the per-byte
  states sliced per word, for the lemma decoder&#x27;s cross-attention.
- <code>src_lengths</code> : <code>(batch_words,)</code> -- per-word byte length (replaces the
  char lengths for the decoder&#x27;s attention masking / length head).

ByT5 maps a UTF-8 byte <code>b</code> to id <code>b + 3</code> (<code>pad=0, eos=1, unk=2</code>). The
byte ids and per-word spans are built manually (not via the tokenizer) so the
byte-&gt;word alignment is exact. The frozen ByT5 weights are **not** saved in
our checkpoint (re-loaded from HF at construction); only the trainable
projection head is. Context-dependent, so the inference cache does not apply.</pre>


#### `ByT5Embedding.train`

```python
train(self, mode=True)
```


#### `ByT5Embedding.enable_cache`

```python
enable_cache(self, maxsize=100000)
```


#### `ByT5Embedding.disable_cache`

```python
disable_cache(self)
```


#### `ByT5Embedding.state_dict`

```python
state_dict(self, *args, **kwargs)
```


#### `ByT5Embedding.forward`

```python
forward(self, raw_words, nwords)
```

<pre class="doc">raw_words: List[List[str]] (sentence-major). nwords: (batch_sentences,).

Returns <code>(emb, outs, src_lengths)</code> -- see the class docstring.</pre>


### class `PIEEmbedding` (nn.Module)

```python
PIEEmbedding(self, wemb_embedding, cemb_rnn_embedding, candidates=None)
```

<pre class="doc">Embedding module consisting of an optional word embedding layer and a
mandatory char-level module (<code>RNNEmbedding</code> or <code>ByT5Embedding</code>).</pre>


#### `PIEEmbedding.forward`

```python
forward(self, word, wlen, char, clen, raw_words=None)
```


## `piethunder.layers.soter`

<pre class="doc">Soter-style byte-level T5 source encoder (student for embedding distillation).

soter-mini (HF <code>Zual/soter-mini</code>) is a byte-level T5 that lemmatises one word at
a time from a prompt::

    &quot;&lt;form, letters space-separated&gt; &lt;sep&gt; &lt;left words&gt; &lt;tgt&gt; form &lt;/tgt&gt; &lt;right words&gt;&quot;

<code>build_soter_prompt_ids</code> builds those ids directly (no tokenizer at runtime) and
<code>SoterEmbedding</code> encodes the per-word prompts with a (tiny) T5 encoder, exposing
the same contract as <code>ByT5Embedding</code>: <code>forward(raw_words, nwords) -&gt;
(emb, outs, src_lengths)</code>.</pre>

### `build_soter_prompt_ids`

```python
build_soter_prompt_ids(words, i, context_window=8, space_letters=True, normalization='NFD', max_bytes=384, mask_target=False)
```

<pre class="doc">Build the prompt ids for word <code>i</code> of <code>words</code>.

Returns <code>(ids, (start, end))</code> where <code>(start, end)</code> is the byte span of the
target form between <code>&lt;tgt&gt;</code> and <code>&lt;/tgt&gt;</code> and <code>ids</code> ends with <code>&lt;/s&gt;</code>.

With <code>space_letters</code> the layout is <code>spaced_form &lt;sep&gt; left &lt;tgt&gt; form &lt;/tgt&gt;
right</code> with single spaces between segments (so an empty left context yields a
double space, as in the soter-mini <code>build_input</code>). Without it the spelled
prefix and its <code>&lt;sep&gt;</code> are dropped. If the prompt exceeds <code>max_bytes</code> the
outermost context words are dropped (never cut mid-word).

<code>mask_target=True</code> builds an *infilling* prompt: the target form is removed
(<code>&lt;tgt&gt; &lt;/tgt&gt;</code> stays, with an empty span) and the spelled prefix is dropped
(it would leak the answer).</pre>


### class `SoterEmbedding` (nn.Module)

```python
SoterEmbedding(self, soter_model_name=None, t5_config=None, soter_init='scratch', checkpoint=None, freeze=False, output_dim=400, dropout=0.0, context_window=8, space_letters=True, normalization='NFD', outs_scope='target', encode_chunk_size=256, max_bytes=384, head_checkpoint=None)
```

<pre class="doc">Byte-level T5 encoder over per-word soter prompts (drop-in for <code>ByT5Embedding</code>).

<code>outs_scope=&#x27;target&#x27;</code> returns the states of the target-form bytes (compatible
with the masked char decoder); <code>&#x27;prompt&#x27;</code> returns all prompt states (for a
future T5 decoder). <code>emb</code> is a masked mean over the target-span states passed
through Linear+LayerNorm.</pre>


#### `SoterEmbedding.head_state_dict`

```python
head_state_dict(self)
```


#### `SoterEmbedding.load_head`

```python
load_head(self, path)
```


#### `SoterEmbedding.train`

```python
train(self, mode=True)
```


#### `SoterEmbedding.enable_cache`

```python
enable_cache(self, maxsize=100000)
```


#### `SoterEmbedding.disable_cache`

```python
disable_cache(self)
```


#### `SoterEmbedding.state_dict`

```python
state_dict(self, *args, **kwargs)
```


#### `SoterEmbedding.encode_prompts`

```python
encode_prompts(self, prompts, device)
```

<pre class="doc">Encode a list of id lists -&gt; (hidden (N, L, d), attention mask (N, L)).</pre>


#### `SoterEmbedding.encode_words`

```python
encode_words(self, raw_words, device)
```

<pre class="doc">Encode every word&#x27;s prompt (sentence-major flat order).

Returns <code>(hidden (N, L, hidden_size), prompts, spans)</code>; <code>spans[k]</code> is the
target-form byte span of word <code>k</code> inside its prompt. Raw encoder states
(before the Linear+LayerNorm head), used by distillation.</pre>


#### `SoterEmbedding.encode_masked`

```python
encode_masked(self, raw_words, pairs, device)
```

<pre class="doc">Infilling inputs: for each <code>(sentence_idx, word_idx)</code> in <code>pairs</code> encode a
prompt with that word *removed*. Returns <code>(memory (T, N, output_dim),
lengths (N,), golds)</code> where <code>golds</code> are the (normalised) removed forms.</pre>


#### `SoterEmbedding.forward`

```python
forward(self, raw_words, nwords)
```


## `piethunder.layers.encoder`

<pre class="doc">Inspired from pie.models.encoder: https://github.com/emanjavacas/pie/blob/0ca4311a57b2439994e5fcdc02f4d008ee268a9c/pie/models/encoder.py</pre>

### class `RNNEncoder` (nn.Module)

```python
RNNEncoder(self, in_size, hidden_size, num_layers=1, dropout=0.0, cell='GRU')
```

<pre class="doc">Sentence-level RNN Encoder with one or multiple layers</pre>


<pre class="doc">Build and initialize layers of RNN encoder</pre>


#### `RNNEncoder.forward`

```python
forward(self, inp, lengths, hidden=None)
```


## `piethunder.layers.attention`

<pre class="doc">Ported verbatim (modulo imports) from pie.models.attention:
https://github.com/emanjavacas/pie/blob/master/pie/models/attention.py

Global attention implementing the three scorer modules from Luong 15.
Attribute names are kept identical to PaPie so that converted <code>state_dict</code>
keys (<code>attn.scorer.W_a.weight</code>, <code>attn.linear_out.{weight,bias}</code>) line up.</pre>

### `DotScorer`

```python
DotScorer(dec_out, enc_outs, **kwargs)
```

<pre class="doc">Score for query decoder state and the ith encoder state is given
by their dot product.

dec_outs: (trg_seq_len x batch x hid_dim)
enc_outs: (src_seq_len x batch x hid_dim)

output: ((trg_seq_len x) batch x src_seq_len)</pre>


### class `GeneralScorer` (nn.Module)

```python
GeneralScorer(self, dim)
```

<pre class="doc">Inserts a linear projection to the query state before the dot product</pre>


#### `GeneralScorer.init`

```python
init(self)
```


#### `GeneralScorer.forward`

```python
forward(self, dec_out, enc_outs, **kwargs)
```


### class `BahdanauScorer` (nn.Module)

```python
BahdanauScorer(self, hid_dim, att_dim)
```

<pre class="doc">Projects both query decoder state and encoder states to an attention space.
The scores are computed by a dot product with a learnable param v_a after
transforming the sum of query decoder state and encoder state with a tanh.

<code>score(a_i_j) = a_v \dot tanh(W_s @ h_s_j + W_t @ h_t_i)</code></pre>


#### `BahdanauScorer.init`

```python
init(self)
```


#### `BahdanauScorer.project_enc_outs`

```python
project_enc_outs(self, enc_outs)
```

<pre class="doc">mapping: (seq_len x batch x hid_dim) -&gt; (seq_len x batch x att_dim)

Returns:
--------
torch.Tensor (seq_len x batch x att_dim),
    Projection of encoder output onto attention space</pre>


#### `BahdanauScorer.forward`

```python
forward(self, dec_out, enc_outs, enc_att=None)
```


### class `Attention` (nn.Module)

```python
Attention(self, hid_dim, att_dim=None, scorer='general')
```

<pre class="doc">Global attention implementing the three scorer modules from Luong 15.

Parameters:
-----------
- hid_dim: int, dimensionality of the query vector
- att_dim: (optional) int, dimensionality of the attention space (only
    used by the bahdanau scorer). If not given it will default to hid_dim.
- scorer: str, one of (&#x27;dot&#x27;, &#x27;general&#x27;, &#x27;bahdanau&#x27;)</pre>


#### `Attention.init`

```python
init(self)
```


#### `Attention.forward`

```python
forward(self, dec_out, enc_outs, lengths)
```

<pre class="doc">Parameters:
-----------

- dec_outs: torch.Tensor(trg_seq_len x batch_size x hid_dim)
- enc_outs: torch.Tensor(seq_len x batch_size x hid_dim)
- lengths: torch.LongTensor(batch), source lengths

Returns:
--------
- context: (trg_seq_len x batch x hid_dim)
- weights: (trg_seq_len x batch x seq_len)</pre>

