---
title: "Architecture"
weight: 2
---
Tokens are embedded (word and character), a sentence encoder adds context, and **every task has its own decoder** {{< cite "manjavacas2019" "lightning" >}}.

{{< diagram "pipeline" "Data flow. Tasks share the embedding and sentence encoder." >}}

## Embedding
A character BiRNN encodes each word: its last hidden state is the word vector and its per-character states are what the lemma decoder attends over. A word embedding can be concatenated. Alternatives for the source encoder: `byt5` (frozen ByT5 {{< cite "xue2022" >}}) and `soter` (the [T5 approach]({{< relref "t5" >}})).

{{< diagram "embedding" "Character embedding module (source_encoder: char_rnn)." >}}

## Sentence encoder
A bidirectional LSTM/GRU over the sentence turns word vectors into contextual vectors. It is optional.

{{< diagram "sentence_encoder" "Bypassed (use_sentence_encoder: false) when the source encoder is already contextual." >}}

## Lemma decoders
Select with `decoder:` in the task.

| `decoder:` | Idea |
|---|---|
| `attentional` | character seq2seq with attention {{< cite "bahdanau2015" >}} |
| `advanced_attentional` | adds a copy / pointer-generator distribution, source-conditioned init and scheduled sampling {{< cite "see2017" "bengio2015" >}} |
| `levenshtein` | parallel edit-based decoder {{< cite "gu2019" >}} |
| `masked` | non-autoregressive mask-and-refine decoder with a length head {{< cite "ghazvininejad2019" >}} |
| `t5` | small Transformer decoder over per-byte encoder states {{< cite "raffel2020" >}} |

### Attentional and copy decoder
{{< diagram "attentional" "Greedy decoding of one lemma. The dashed branch is the optional copy mechanism." >}}

### Masked decoder
{{< diagram "masked" "Non-autoregressive decoding: predict the length, fill a masked skeleton, refine." >}}

### Levenshtein decoder
{{< diagram "levenshtein" >}}

### T5 decoder
See [T5 decoders]({{< relref "t5/decoders" >}}).

## Token-level heads
POS and morphology use a linear softmax on the word vector (or contextual vector).

{{< diagram "linear" >}}

## Training defaults
bf16 {{< cite "micikevicius2018" >}}, AdamW {{< cite "loshchilov2019" >}} or Ranger {{< cite "zhang2019" "liu2020" >}}, label smoothing 0.1 {{< cite "szegedy2016" >}}, early stopping on dev lemma accuracy.
