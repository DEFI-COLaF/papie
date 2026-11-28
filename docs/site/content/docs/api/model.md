---
title: "Model and training"
weight: 1
---
The Lightning module and the network it wraps.

*Generated from the source by `tools/make_api.py`; do not edit by hand.*

## `piethunder.model`

### `apply_warmup`

```python
apply_warmup(optimizer, step, warmup_steps)
```

<pre class="doc">Linear LR warmup, applied in place on <code>optimizer</code> for optimizer step <code>step</code>
(0-based). Remembers each group&#x27;s base lr, reaches it exactly at <code>step ==
warmup_steps - 1</code> and leaves the lr alone afterwards (so ReduceLROnPlateau still works).</pre>


### `quantize_dynamic`

```python
quantize_dynamic(model, inplace=True)
```

<pre class="doc">Apply INT8 dynamic quantization to the RNN and Linear layers for faster
CPU inference (no retraining, small accuracy delta). Opt-in.

<code>inplace=True</code> avoids a deepcopy of the (freshly-loaded) model: some
attached objects (e.g. the label encoder) aren&#x27;t deepcopy-able. Quantized
RNNs are not <code>nn.RNNBase</code> subclasses, but <code>RNNEmbedding</code> only relies on
a PackedSequence-compatible forward, which they provide.</pre>


### `get_context`

```python
get_context(outs, wemb, wlen, context_type)
```

<pre class="doc">Build the per-word context vector fed to a contextual (attentional)
decoder, flattening the padded sentence batch to a flat word batch.
Mirrors pie.models.model.get_context.</pre>


### class `PIEModel` (nn.Module)

```python
PIEModel(self, label_encoder, tasks: dict, wemb_dim, cemb_dim, cemb_layers, sent_layers, sent_hidden_size, include_lm, rnn_cell='GRU', dropout=0.0, use_byt5=False, byt5_model_name='google/byt5-small', byt5_num_layers=1, byt5_output_dim=None, byt5_normalization=None, use_sentence_encoder=True, source_encoder=None, soter_config=None, candidates=None)
```


#### `PIEModel.enable_cache`

```python
enable_cache(self, maxsize=100000)
```

<pre class="doc">Enable the char-embedding cache for inference (see RNNEmbedding).

Exact: the char encoding is context-free, so cached output is identical
to uncached. Gives within-batch dedup and cross-request reuse.</pre>


#### `PIEModel.disable_cache`

```python
disable_cache(self)
```


#### `PIEModel.forward`

```python
forward(self, inputs, target_tasks, use_lm=False)
```


#### `PIEModel.predict`

```python
predict(self, inputs, target_tasks, return_probs=False, use_lm=False)
```

<pre class="doc">inputs : DataLoader batch
tasks : list of str, tasks to predict

Char-level (attentional) tasks are decoded autoregressively with
<code>predict_max</code> (no gold targets needed); token-level tasks reuse the
teacher-forcing-free linear path via <code>logits_to_preds</code>.</pre>


#### `PIEModel.logits_to_preds`

```python
logits_to_preds(self, inputs, task_to_logits, return_probs=False, decode=True)
```


#### `PIEModel.decode_preds`

```python
decode_preds(self, preds)
```


#### `PIEModel.load_state_dict_from_pretrained`

```python
load_state_dict_from_pretrained(self, label_encoder_pretrained, state_dict_pretrained, exclude=[])
```

<pre class="doc">Warm-start (fine-tuning) from a pretrained model&#x27;s weights, copied
block-by-block and, where vocabularies differ, label-by-label.

Ported from pie.models.model.SimpleModel.load_state_dict_from_pretrained.
<code>state_dict_pretrained</code> is an *inner* PIEModel state_dict (keys like
<code>cemb.*</code>, <code>encoder.rnn.*</code>, <code>&lt;task&gt;_decoder.*</code>, <code>lm_*</code>) — i.e.
the converter&#x27;s <code>.state_dict.pt</code> or a checkpoint&#x27;s <code>state_dict</code> with
the <code>model.</code> prefix stripped. Copies into module references, so the
<code>PIEEmbedding</code> wrapper (which shares the same cemb/wemb objects) sees
the updates without extra handling.

Parameters
==========
label_encoder_pretrained : MultiLabelEncoder of the pretrained model
state_dict_pretrained : OrderedDict of the pretrained inner PIEModel
exclude : list, parts to skip. Values: &quot;wemb&quot;, &quot;cemb&quot;, &quot;cemb_rnn&quot;,
    &quot;sent_rnn&quot;, &quot;lm&quot;, and any task name.</pre>


### class `PieThunder` (L.LightningModule)

```python
PieThunder(self, multilabelencoder: MultiLabelEncoder, tasks_dict: dict[str, Task], include_lm: bool, model_config: dict, task_scheduler_config: dict, optimizer_config: dict, lr_scheduler_config: dict, sample_log_n: int=20, candidates: Optional[dict]=None, init_from: Optional[str]=None, init_from_mode: str='exact', init_from_exclude: Optional[list]=None)
```


<pre class="doc"><code>init_from</code>: path of a pie-thunder checkpoint whose weights warm-start this model when
training begins (<code>fit</code> without <code>--ckpt_path</code>; exact load, so architecture and label
vocabulary must match; fresh optimizer and scheduler). Used by <code>fit-silver</code> to fine-tune on gold data after a silver phase.

<code>candidates</code> (top level on purpose, so a small yaml can be layered on any config
with <code>-c</code>): external lemma/POS candidate features, see <code>piethunder.lexicon</code> and
the &quot;Candidate features&quot; page of the documentation. <code>None</code> = off.</pre>


#### `PieThunder.configure_callbacks`

```python
configure_callbacks(self)
```


#### `PieThunder.on_before_optimizer_step`

```python
on_before_optimizer_step(self, optimizer)
```


#### `PieThunder.configure_optimizers`

```python
configure_optimizers(self)
```


#### `PieThunder.compute_loss`

```python
compute_loss(self, batch, logits_dict, target_tasks, skip_lm=False)
```


#### `PieThunder.compute_metrics`

```python
compute_metrics(self, inputs, preds)
```

<pre class="doc">Compute accuracy for each task
:param inputs: batch (dict)
:param preds: dict of predicted labels (encoded = integers)</pre>


#### `PieThunder.log_loss`

```python
log_loss(self, total_loss, tasks_losses, prefix, batch_size, on_step=False, on_epoch=True, **log_kwargs)
```


#### `PieThunder.log_metrics`

```python
log_metrics(self, prefix, on_step=False, on_epoch=True, **log_kwargs)
```


#### `PieThunder.on_train_epoch_start`

```python
on_train_epoch_start(self)
```

<pre class="doc">Advance any MaskedCharacterDecoder&#x27;s masking/length curriculum
(full_mask_probability low-&gt;high, length_weight high-&gt;low) by training
progress = current_epoch / (max_epochs - 1).</pre>


#### `PieThunder.training_step`

```python
training_step(self, batch, batch_idx)
```


#### `PieThunder.validation_step`

```python
validation_step(self, batch, batch_idx)
```


#### `PieThunder.on_validation_epoch_end`

```python
on_validation_epoch_end(self)
```


#### `PieThunder.test_step`

```python
test_step(self, batch, batch_idx, dataloader_idx=0)
```


#### `PieThunder.on_test_epoch_start`

```python
on_test_epoch_start(self)
```


#### `PieThunder.on_test_epoch_end`

```python
on_test_epoch_end(self)
```


#### `PieThunder.predict_step`

```python
predict_step(self, batch, batch_idx, dataloader_idx=0)
```


#### `PieThunder.enable_cache`

```python
enable_cache(self, maxsize=100000)
```

<pre class="doc">Enable the char-embedding cache on the inner model (see RNNEmbedding).</pre>


#### `PieThunder.disable_cache`

```python
disable_cache(self)
```


#### `PieThunder.quantize`

```python
quantize(self)
```

<pre class="doc">In-place INT8 dynamic quantization of the inner model&#x27;s RNN/Linear
layers for faster CPU inference. Call after loading, before predicting.</pre>


#### `PieThunder.setup`

```python
setup(self, stage=None)
```


#### `PieThunder.init_from_pretrained`

```python
init_from_pretrained(self, ckpt_path, exclude=[])
```

<pre class="doc">Warm-start this (freshly built) model from a pretrained pie-thunder
checkpoint, transferring weights block-/label-by-label so the two may
have different vocabularies or task sets. See
<code>PIEModel.load_state_dict_from_pretrained</code>.</pre>

