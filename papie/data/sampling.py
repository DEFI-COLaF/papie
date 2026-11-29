"""Training-set sampling that up-samples sentences containing rare labels (typically rare lemmas).

Configure under ``data.sampling`` (training set only)::

  data:
    sampling:
        task: lemma            # task whose label frequencies drive the weights
        method: power          # power | threshold
        alpha: 0.5             # power: token weight = (freq / median freq) ** -alpha
        rare_threshold: 5      # threshold: labels seen <= this many times are rare
        boost: 4.0             # threshold: weight of a rare token
        aggregate: max         # sentence weight from its tokens: max | mean
        max_weight: 10         # clip token weights to [1, max_weight]
        epoch_size: null       # sentences drawn per epoch (default: the training-set size)

Sentences are drawn with replacement in proportion to their weight, so rare labels are seen more often per
epoch and frequent ones slightly less. ``describe`` reports the effect before training starts.
"""
from collections import Counter
from typing import Dict, List, Sequence


def label_frequencies(sent_labels: Sequence[Sequence[str]]) -> Counter:
    return Counter(l for s in sent_labels for l in s)


def sentence_weights(sent_labels: Sequence[Sequence[str]], method="power", alpha=0.5, reference_count=50,
                     rare_threshold=5, boost=4.0, aggregate="max", max_weight=10.0) -> List[float]:
    if method not in ("power", "threshold"):
        raise ValueError("sampling.method must be 'power' or 'threshold'")
    if aggregate not in ("max", "mean"):
        raise ValueError("sampling.aggregate must be 'max' or 'mean'")
    freq = label_frequencies(sent_labels)
    if not freq:
        return [1.0] * len(sent_labels)

    def token_weight(label):
        f = freq[label]
        if method == "power":  # frequent labels (>= reference_count) keep weight 1; rarer ones grow
            return min(max((reference_count / f) ** alpha, 1.0), max_weight)
        return float(boost) if f <= rare_threshold else 1.0

    out = []
    for s in sent_labels:
        ws = [token_weight(l) for l in s] or [1.0]
        out.append(max(ws) if aggregate == "max" else sum(ws) / len(ws))
    return out


def describe(sent_labels: Sequence[Sequence[str]], weights: Sequence[float], rare_threshold=5) -> Dict[str, float]:
    """Expected share of rare-label tokens per epoch, uniform vs weighted sampling."""
    freq = label_frequencies(sent_labels)
    total_w = sum(weights)
    tokens = rare = 0.0
    u_tokens = u_rare = 0
    for s, w in zip(sent_labels, weights):
        n_rare = sum(freq[l] <= rare_threshold for l in s)
        p = w / total_w
        tokens += p * len(s)
        rare += p * n_rare
        u_tokens += len(s)
        u_rare += n_rare
    return {"rare_labels": sum(1 for l, f in freq.items() if f <= rare_threshold), "labels": len(freq),
            "rare_token_share_uniform": u_rare / max(u_tokens, 1), "rare_token_share_weighted": rare / max(tokens, 1e-9),
            "max_weight": max(weights), "min_weight": min(weights)}
