---
title: "Decoders"
weight: 3
---
One class per `decoder:` value; `AdvancedAttentionalDecoder` subclasses `AttentionalDecoder`.

*Generated from the source by `tools/make_api.py`; do not edit by hand.*

## `papie.layers.decoders.attentional`

<pre class="doc">Ported from pie.models.decoder.AttentionalDecoder:
https://github.com/emanjavacas/pie/blob/master/pie/models/decoder.py

Char-level seq2seq decoder with attention, used for lemmatization. Submodule
names (<code>nll_weight</code> buffer, <code>embs</code>, <code>rnn</code>, <code>attn</code>, <code>proj</code>) are kept
identical to PaPie so converted <code>state_dict</code> keys line up. The greedy
<code>predict_max</code> inference path is ported verbatim (it already keeps per-step
results on-device and stringifies once); <code>predict_beam</code> is not ported (no
Beam search in papie yet).</pre>

### class `AttentionalDecoder` (nn.Module)

```python
AttentionalDecoder(self, label_encoder, in_dim, hidden_size, dropout=0.0, num_layers=1, cell='LSTM', init_rnn='default', scorer='general', context_dim=0)
```

<pre class="doc">Decoder using attention over the entire input sequence

Parameters
===========
label_encoder : LabelEncoder of the task
in_dim : int, embedding dimension of the task.
    It should be the same as the corresponding encoder to ensure that weights
    can be shared.
hidden_size : int, hidden size of the encoder, decoder and attention modules.
context_dim : int (optional), dimensionality of additional context vectors</pre>


#### `AttentionalDecoder.init`

```python
init(self)
```


#### `AttentionalDecoder.forward`

```python
forward(self, targets, lengths, enc_outs, src_lengths, context=None)
```

<pre class="doc">Decoding routine for training. Returns the logits corresponding to
the targets for the <code>loss</code> method. Takes care of padding.</pre>


#### `AttentionalDecoder.loss`

```python
loss(self, logits, targets)
```

<pre class="doc">Compute loss from logits (output of forward)

Parameters
===========
logits : tensor(seq_len x batch x vocab)
targets : tensor(seq_len x batch)</pre>


#### `AttentionalDecoder.predict_max`

```python
predict_max(self, enc_outs, lengths, max_seq_len=20, bos=None, eos=None, context=None)
```

<pre class="doc">Decoding routine for inference with step-wise argmax procedure

Parameters
===========
enc_outs : tensor(src_seq_len x batch x hidden_size)
context : tensor(batch x hidden_size), optional</pre>


#### `AttentionalDecoder.predict_beam`

```python
predict_beam(self, enc_outs, lengths, beam_size=5, max_seq_len=20, bos=None, eos=None, context=None, source_ids=None, length_penalty=0.0)
```

<pre class="doc">Beam search. Keeps the <code>beam_size</code> best partial lemmas of every word
(ranked by summed log-prob), expanding all words and beams as one batch.

A finished beam (it emitted &lt;eos&gt;) stays in the beam with a frozen score
(it can only &quot;continue&quot; with &lt;eos&gt; at cost 0), so finished and unfinished
hypotheses compete directly. <code>length_penalty</code> = alpha divides the final
score by <code>len ** alpha</code> (0 = raw log-prob, the exact joint probability).
With alpha = 0 the search stops as soon as every word&#x27;s best beam is
finished: scores only decrease, so no unfinished beam can overtake it.

<code>beam_size=1</code> returns the same lemmas as <code>predict_max</code>. Returns
<code>(hyps, scores)</code> like it (score = log-prob per generated char, &lt;eos&gt; step
included, as in <code>AdvancedAttentionalDecoder.predict_max</code>; the plain
<code>predict_max</code> leaves that step out of its score).</pre>


## `papie.layers.decoders.advanced_attentional`

<pre class="doc"><code>AdvancedAttentionalDecoder</code> -- a drop-in upgrade of <code>AttentionalDecoder</code>.

Subclasses <code>AttentionalDecoder</code> (so it reuses <code>embs</code>/<code>rnn</code>/<code>attn</code>/<code>proj</code>/<code>nll_weight</code>
and satisfies every <code>isinstance(decoder, AttentionalDecoder)</code> check) and adds three
opt-in improvements for lemmatization:

1. **Copy / pointer-generator** (<code>use_copy</code>): mixes a copy distribution over the source
   characters (built from the attention weights scattered via the lemma-vocab source ids)
   with the generation softmax, gated by a learned <code>p_gen</code>. Lemmatization is mostly
   copying, so this helps rare/OOV forms (same idea the masked/Levenshtein decoders use).
2. **Source-conditioned init** (<code>source_init</code>): seeds the decoder&#x27;s initial hidden state
   from a masked-mean summary of the source character states instead of zeros.
3. **Scheduled sampling** (<code>scheduled_sampling</code> &gt; 0): during training, sometimes feed the
   model&#x27;s own previous prediction instead of the gold char, reducing the teacher-forcing
   vs free-running exposure-bias mismatch. Needs a step-wise training forward; <code>ε</code> ramps
   <code>scheduled_sampling_start -&gt; scheduled_sampling_end</code> over training.

The original <code>AttentionalDecoder</code> is untouched (its <code>state_dict</code> keys must keep matching
converted PaPie checkpoints).</pre>

### class `AdvancedAttentionalDecoder` (AttentionalDecoder)

```python
AdvancedAttentionalDecoder(self, label_encoder, in_dim, hidden_size, dropout=0.0, num_layers=1, cell='LSTM', init_rnn='default', scorer='general', context_dim=0, use_copy=True, source_init=True, scheduled_sampling=0.0, scheduled_sampling_start=0.0, scheduled_sampling_end=None, scheduled_sampling_max_epochs=None)
```


#### `AdvancedAttentionalDecoder.update_curriculum`

```python
update_curriculum(self, progress)
```

<pre class="doc">Ramp scheduled-sampling ε from <code>ss_start</code> to <code>ss_end</code> by training
<code>progress</code> in [0, 1]. Called from <code>PaPie.on_train_epoch_start</code>.</pre>


#### `AdvancedAttentionalDecoder.forward`

```python
forward(self, targets, lengths, enc_outs, src_lengths, context=None, source_ids=None)
```


#### `AdvancedAttentionalDecoder.loss`

```python
loss(self, logits, targets)
```


#### `AdvancedAttentionalDecoder.predict_max`

```python
predict_max(self, enc_outs, lengths, max_seq_len=20, bos=None, eos=None, context=None, source_ids=None, prune=True)
```

<pre class="doc">Greedy decode, seeded with the source-conditioned hidden state and using
the copy mixture; returns <code>(hyps, scores)</code> like the parent.

With <code>prune</code> (default) words that emitted &lt;eos&gt; leave the batch, and the
source states are trimmed to the longest remaining word, so later steps get
cheaper: the output is identical to <code>prune=False</code> (which keeps every word
until all are done, the previous behaviour).</pre>


## `papie.layers.decoders.levenshtein`

<pre class="doc">Fully-parallel Levenshtein (edit-based) non-autoregressive lemma decoder.

Instead of generating the lemma from scratch, it predicts -- in a single forward
pass, with no decoding loop -- a per-source-position edit (COPY / DELETE /
REPLACE) plus a small bounded insertion in the gap after each position, applied
to the source surface form. A leading sentinel position carries prefix
insertions. Supervised by an edit-distance alignment of source vs gold lemma
(see <code>edit_targets.build_edit_targets</code>).

Source representation: the embedding&#x27;s per-source-char states (<code>enc_outs</code>,
same tensor the attentional/masked decoders attend over) are the contextual
backbone; a learned embedding of the source ids (the copy signal), positional
embeddings and an optional per-word sentence <code>context</code> are added, then a
<code>TransformerEncoder</code> mixes positions. Three linear heads read out the edits.

Assumes char-aligned source states (use with the char BiRNN embedding, not the
byte-level ByT5 embedding).</pre>

### class `LevenshteinDecoder` (nn.Module)

```python
LevenshteinDecoder(self, label_encoder, in_dim, hidden_size, context_dim=0, num_heads=4, num_layers=2, dropout=0.1, max_insert_len=3, action_weight=1.0, replace_weight=0.7, insert_weight=0.5)
```


#### `LevenshteinDecoder.init`

```python
init(self)
```


#### `LevenshteinDecoder.forward`

```python
forward(self, source_ids, src_lengths, enc_outs, context=None, gold_ids=None)
```

<pre class="doc">Compute edit logits and stash the alignment targets for <code>loss</code>.

source_ids : (S, B) lemma-vocab ids of the source chars (index-aligned
    to <code>enc_outs</code>).
gold_ids : (T, B) gold lemma ids (with specials), for the alignment.</pre>


#### `LevenshteinDecoder.loss`

```python
loss(self, outputs, targets)
```


#### `LevenshteinDecoder.reconstruct`

```python
reconstruct(self, outputs, source_ids, src_lengths, decode=True, return_scores=False)
```

<pre class="doc">Apply the argmax edits in <code>outputs</code> to the source forms.

Returns a per-word list (char tokens if <code>decode</code> else lemma-vocab ids);
with <code>return_scores</code> also returns a per-word mean action log-prob.</pre>


#### `LevenshteinDecoder.predict_max`

```python
predict_max(self, enc_outs, src_lengths, context=None, source_ids=None, **kwargs)
```

<pre class="doc">Single forward pass -&gt; argmax edits -&gt; reconstructed lemma per word.
Returns <code>(hyps, scores)</code> matching the other char decoders (each hyp is
a list of char tokens that <code>&#x27;&#x27;.join</code> rebuilds).</pre>


## `papie.layers.decoders.masked`

<pre class="doc">Non-autoregressive, Mask-Predict-style char-level decoder for lemmatization.

Unlike <code>AttentionalDecoder</code> (RNN, autoregressive, one char per step), this
decoder predicts every position of a lemma slate in parallel and refines
uncertain positions over a few rounds (Ghazvininejad et al. 2019, &quot;Mask-Predict:
Parallel Decoding of Conditional Masked Language Models&quot;). Not ported from PaPie
-- there is no upstream equivalent.

Termination is handled the CMLM/Mask-Predict way: a source-conditioned **length
head** predicts the target length (as an offset from the source length), and at
inference the slate is sized to exactly that many slots -- the positions past it
are frozen to <code>&lt;pad&gt;</code> and never decoded. This replaces the previous design,
which started from a fixed-width all-<code>&lt;mask&gt;</code> slate and *hoped* the model would
emit <code>&lt;eos&gt;</code> at the right slot; with no reliable length signal that produced
non-terminating, repeated-character garbage tails (&quot;utinam&quot;-&gt;&quot;utinummm&quot;) and
near-zero exact-match accuracy.

Each output slot&#x27;s representation is a learnable positional embedding summed with
the embedding of that slot&#x27;s current token (gold char during masked-LM training,
<code>&lt;mask&gt;</code>/a previous round&#x27;s prediction at inference) and a gated projection of
the source word&#x27;s same-index char encoder state (<code>_source_term</code>); the
source-copy term gives a monotonic &quot;copy by default&quot; prior so the model doesn&#x27;t
have to discover the source&lt;-&gt;lemma alignment from cross-attention alone. A stock
<code>nn.TransformerDecoder</code> (self-attention among slots + cross-attention over the
per-word char encoder outputs) produces the per-slot logits; there is no causal
mask -- every slot may attend to every other slot.</pre>

### class `MaskedCharacterDecoder` (nn.Module)

```python
MaskedCharacterDecoder(self, label_encoder, in_dim, hidden_size, dropout=0.0, context_dim=0, max_lemma_len=20, num_layers=2, num_heads=4, mask_ratio=0.3, full_mask_probability=0.5, full_mask_start=0.0, n_refinement_steps=3, label_smoothing=0.1, pad_loss_weight=0.1, use_length_head=True, max_off=10, length_weight=1.0, length_weight_end=0.3, curriculum=True, curriculum_max_epochs=None, copy_init=False, copy_init_prob=0.5, length_beam=1)
```

<pre class="doc">Non-autoregressive char-level decoder predicting a fixed-length lemma
slate in parallel, with iterative (Mask-Predict) refinement at inference
and a source-conditioned length head driving termination.

Parameters
===========
label_encoder : LabelEncoder of the task. Must have &lt;pad&gt;, &lt;eos&gt; and
    &lt;mask&gt; (the decoder raises if &lt;mask&gt; is missing; &lt;eos&gt; is required by
    <code>label_encoder.stringify</code> at inference).
in_dim : int, embedding dimension of the task (char + position embedding
    width).
hidden_size : int, width of enc_outs and of the transformer stack. Must
    match <code>enc_outs</code>&#x27;s feature dim (as for <code>AttentionalDecoder</code>).
context_dim : int (optional), dimensionality of additional context vectors.
max_lemma_len : int, maximum number of output slots (incl. &lt;bos&gt;/&lt;eos&gt;).
num_layers : int, number of stacked TransformerDecoderLayers.
num_heads : int, attention heads per layer.
mask_ratio : float, fraction of valid positions masked at random during
    training (when not fully masking).
full_mask_probability : float, *steady-state* probability (per word) of
    masking the word&#x27;s entire valid span during training, mimicking the
    all-masked state inference starts from. With <code>curriculum=True</code> this
    is the *end* value, ramped from <code>full_mask_start</code>.
full_mask_start : float, curriculum start value for <code>full_mask_probability</code>.
n_refinement_steps : int, number of Mask-Predict rounds at inference.
label_smoothing : float, label smoothing on the masked-position CE.
pad_loss_weight : float, weight given to &lt;pad&gt; targets in the token CE. Kept
    small (not zero): the length head is the primary termination mechanism,
    so pad reconstruction is only a light safety net -- weighting it like a
    normal class would let the long pad tail of short words dominate the
    full-mask loss and collapse the model to predicting &lt;pad&gt; everywhere.
max_off : int, half-width of the length head&#x27;s offset classification range
    (predicts <code>target_len - src_len</code> clamped to <code>[-max_off, +max_off]</code>).
length_weight : float, weight of the length-head loss. With
    <code>curriculum=True</code> this is the *start* (early, high) value, ramped to
    <code>length_weight_end</code> so termination is learned first.
length_weight_end : float, curriculum end value for <code>length_weight</code>.
curriculum : bool, whether <code>update_curriculum</code> ramps
    <code>full_mask_probability</code>/<code>length_weight</code> across training.
copy_init : bool, source-copy initialization (Levenshtein-Transformer-style).
    When on, training fills a fraction of masked slots with the *source*
    character (index-aligned, in the lemma vocab) instead of <code>&lt;mask&gt;</code> so
    the model learns to *correct a copied surface form*, and inference seeds
    round 0 with the source slate rather than all-<code>&lt;mask&gt;</code>. Requires
    <code>source_ids</code> to be passed to <code>forward</code>/<code>predict_max</code> (built by
    <code>PIEModel</code> from the source char ids via a vocab translation table).
copy_init_prob : float, per-word probability of a copy-init draw in training.
length_beam : int, number of candidate lengths decoded in parallel at
    inference (top-k of the length head) and reranked by mean token log-prob
    + length log-prob. 1 = the single argmax length (no reranking). Only used
    when <code>use_length_head=True</code>.</pre>


#### `MaskedCharacterDecoder.init`

```python
init(self)
```


#### `MaskedCharacterDecoder.update_curriculum`

```python
update_curriculum(self, progress)
```

<pre class="doc">Ramp training hyperparameters by <code>progress</code> in [0, 1] (epoch /
(max_epochs-1)). Called from <code>PaPie.on_train_epoch_start</code>.

- <code>full_mask_probability</code>: <code>full_mask_start</code> -&gt; <code>full_mask_probability</code>
  (low -&gt; high), so early epochs lean on easy partial denoising and
  gradually approach the all-masked inference regime.
- <code>length_weight</code>: <code>length_weight</code> -&gt; <code>length_weight_end</code>
  (high -&gt; low), so termination/length is learned first then settles.</pre>


#### `MaskedCharacterDecoder.length_loss`

```python
length_loss(self, length_logits, gold_lengths, src_lengths)
```

<pre class="doc">Cross-entropy over the offset class <code>target_len - src_len</code>.</pre>


#### `MaskedCharacterDecoder.forward`

```python
forward(self, targets, lengths, enc_outs, src_lengths, context=None, source_ids=None)
```

<pre class="doc">Masked-LM training forward: builds a (partially or fully) masked version
of the gold target slate, returns char logits for every position
(<code>loss</code> selects the relevant subset), and stashes the length-head
prediction + gold/src lengths for <code>loss</code>.

<code>source_ids</code> (src_len, batch): lemma-vocab ids of the source chars,
only used (and required) when <code>copy_init</code> is on.</pre>


#### `MaskedCharacterDecoder.loss`

```python
loss(self, logits, targets)
```


#### `MaskedCharacterDecoder.predict_max`

```python
predict_max(self, enc_outs, lengths, max_seq_len=None, bos=None, eos=None, context=None, source_ids=None)
```

<pre class="doc">Iterative (Mask-Predict) decoding sized by the length head: predict each
word&#x27;s target length, allocate exactly that many &lt;mask&gt; slots (freezing
the rest to &lt;pad&gt;), run <code>n_refinement_steps</code> parallel decode rounds
remasking the lowest-confidence slots between rounds.

With <code>length_beam&gt;1</code> the top-k lengths from the head are each decoded
and reranked by mean token log-prob + length log-prob, so a single wrong
argmax length no longer dooms the whole word. With <code>copy_init</code> the
round-0 slate is seeded from <code>source_ids</code> (the source surface form) so
the model edits a copy rather than generating from scratch.

Parameters
===========
enc_outs : tensor(src_seq_len x batch x hidden_size)
lengths : tensor(batch), source (char) lengths, for cross-attention
    masking and the length head (same role as <code>src_lengths</code> in forward).
max_seq_len : int (optional), overrides <code>self.max_lemma_len</code>.
bos/eos : accepted for interface symmetry; termination is length-driven.
context : tensor(batch x context_dim), optional.
source_ids : tensor(src_seq_len x batch), lemma-vocab ids of the source
    chars; required when <code>copy_init</code> is on.</pre>


#### `MaskedCharacterDecoder.predict_beam`

```python
predict_beam(self, *args, **kwargs)
```


## `papie.layers.decoders.linear`

<pre class="doc">Largely taken from pie.models.decoder.LinearDecoder: https://github.com/emanjavacas/pie/blob/master/pie/models/decoder.py</pre>

### class `LinearDecoder` (nn.Module)

```python
LinearDecoder(self, label_encoder, in_features, loss_ignore_index=None, hidden_size=0, dropout=0.0)
```

<pre class="doc">Simple Linear Decoder that outputs a probability distribution
over the vocabulary

Parameters
===========
label_encoder : LabelEncoder
in_features : int, input dimension
hidden_size : int, if &gt;0 a hidden layer (Linear -&gt; GELU -&gt; Dropout) precedes the
    output projection (a 2-layer head). The output layer stays <code>self.decoder</code> so
    label-wise weight transfer keeps working.
dropout : float, dropout inside the hidden layer</pre>


#### `LinearDecoder.forward`

```python
forward(self, enc_outs)
```


#### `LinearDecoder.loss`

```python
loss(self, logits, targets)
```


#### `LinearDecoder.logits_to_preds`

```python
logits_to_preds(self, logits, lengths, decode=True)
```

<pre class="doc">:param logits: torch.tensor output of self.forward() (batch x seq_len x vocab)?  # TODO Check shape
:param lengths: torch.tensor(batch,): length of each sequence of the batch (to ignore padding)
:return:</pre>


#### `LinearDecoder.decode_preds`

```python
decode_preds(self, preds)
```

<pre class="doc">:param preds: list of tensors (batch of predictions)
:return: list of decoded (string) predictions</pre>


#### `LinearDecoder.predict`

```python
predict(self, enc_outs, lengths)
```

<pre class="doc">Parameters
==========
enc_outs : torch.tensor(seq_len x batch x hidden_size): output logits of the previous layer
lengths: torch.tensor(batch,): length of each sequence of the batch (to ignore padding)</pre>


## `papie.layers.decoders.t5`

<pre class="doc">T5 (transformer) lemma decoder: a small HuggingFace <code>T5Stack</code> decoder that
cross-attends over the source encoder states (soter prompt states or byte states).

Interface-compatible with <code>AttentionalDecoder</code> (<code>forward</code> / <code>loss</code> / <code>predict_max</code>,
teacher-forced logits drop &lt;bos&gt;), so it subclasses it: every
<code>isinstance(.., AttentionalDecoder)</code> branch of <code>PIEModel</code> / <code>PaPie</code> covers it
with no extra wiring. The RNN/attention parts of the parent are NOT built.

The target vocabulary is the task&#x27;s own <code>LabelEncoder</code> vocabulary. With a byte-encoded
lemma target that table is fixed (reserved symbols + 256 bytes), so a decoder pretrained by
infilling (see <code>papie.pretrain.distill</code>) transfers to any lemma task whose reserved
symbols match; <code>load_pretrained</code> checks that.</pre>

### class `T5LemmaDecoder` (AttentionalDecoder)

```python
T5LemmaDecoder(self, label_encoder, memory_dim, d_model=128, d_kv=32, d_ff=512, num_layers=3, num_heads=4, dropout=0.1, label_smoothing=0.1, max_len=40)
```


#### `T5LemmaDecoder.forward`

```python
forward(self, targets, lengths, enc_outs, src_lengths, context=None)
```

<pre class="doc">Teacher-forced logits <code>(seq_len-1, batch, vocab)</code> for <code>loss</code> (drops &lt;bos&gt;).</pre>


#### `T5LemmaDecoder.loss`

```python
loss(self, logits, targets)
```


#### `T5LemmaDecoder.predict_max`

```python
predict_max(self, enc_outs, lengths, max_seq_len=None, bos=None, eos=None, context=None)
```

<pre class="doc">Greedy decoding (re-runs the short prefix each step; no KV cache needed at
this size). Returns <code>(per-word symbol lists, per-word mean log-prob)</code>.</pre>


#### `T5LemmaDecoder.save`

```python
save(self, path)
```


#### `T5LemmaDecoder.load_pretrained`

```python
load_pretrained(self, path)
```

