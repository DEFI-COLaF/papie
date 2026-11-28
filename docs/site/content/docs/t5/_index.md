---
title: "T5 approach"
weight: 3
---
An optional source encoder and lemma decoder built from a **tiny byte-level T5** in the style of soter-mini {{< cite "soter" >}}, trained by distillation from a larger frozen model.

- [Encoder]({{< relref "encoder" >}}) — one prompt per word, 0.64 M parameters.
- [Distillation]({{< relref "distillation" >}}) — feature matching, then hole filling.
- [Decoders]({{< relref "decoders" >}}) — masked decoder and T5 decoder.
- [Evaluation]({{< relref "evaluation" >}}) — what it achieves, and where it falls short.
