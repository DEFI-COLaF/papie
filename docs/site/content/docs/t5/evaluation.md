---
title: "Evaluation"
weight: 4
---
With a frozen distilled encoder, dev lemma accuracy:

{{< results file="experiments" >}}

On Latin (LASLA data), with a POS head, the T5 setup reaches **0.946 lemma / 0.803 POS** on the test set, against 0.972 / 0.961 for lasla-plus ([comparison]({{< relref "../benchmark/lasla" >}})). It is also much slower on CPU ([speed]({{< relref "../benchmark/cpu" >}})).

**Limits.** The student copies the teacher only partly (cosine 0.79–0.86); the POS head reads a pooled vector of *frozen* features and a normalisation teacher encodes little syntax; and the ±8-word window is shorter than the whole-sentence context of the classic models. Treat the T5 route as a research option; for accuracy and speed the classic architecture is the safer choice today.
