"""Restrict a trained model's lemmas to the readings of an external lexicon / analyzer, at inference time.

``Annotator.set_lexicon(function)`` (``papie.hub``) takes any function ``form -> readings`` (a Morpheus/Ikelos port,
Collatinus, a headword list, a dictionary...), a ``{form: readings}`` dict or ``"module:function"``. A reading is a
lemma, or a ``(lemma, pos)`` pair. For every token the lexicon knows (at least one reading):

* the **lemma** is one of the lexicon's lemmas: the model's own greedy lemma if the lexicon has it, otherwise the
  candidate the model finds most likely (teacher-forced log-likelihood of each candidate under the lemma decoder, so the
  choice uses the sentence context and the model's spelling habits, not just a frequency);
* the **POS** is always predicted by the model's POS head; when the lexicon gives POS for the chosen lemma, the head's
  choice is restricted to those (labels the model does not have are ignored; if none is left nothing is restricted).

A token the lexicon does not know keeps the model's free lemma (``unknown="model"``), or gets its own form
(``unknown="form"``); its POS is the model's, unrestricted. The lexicon is called once per distinct form (cached).
"""
import importlib
from functools import lru_cache

import torch
import torch.nn.functional as F

from papie.layers.decoders import AttentionalDecoder
from papie.utils.torch_utils import pad_batch


def as_lexicon(lexicon):
    """A callable ``form -> {lemma: set(pos)}`` (cached) from a function, a dict or a ``"module:function"`` string."""
    if isinstance(lexicon, str):
        mod, _, fn = lexicon.partition(":")
        lexicon = getattr(importlib.import_module(mod), fn)
    if isinstance(lexicon, dict):
        table = lexicon
        lexicon = lambda form: table.get(form, ())          # noqa: E731
    if not callable(lexicon):
        raise TypeError("lexicon must be a function, a dict or 'module:function'")

    @lru_cache(maxsize=200_000)
    def readings(form):
        out = {}
        for r in lexicon(form) or ():
            lemma, pos = (r, None) if isinstance(r, str) else (r[0], (r[1] if len(r) > 1 else None))
            if lemma:
                out.setdefault(lemma, set())
                if pos:
                    out[lemma].add(pos)
        return out
    return readings


@torch.no_grad()
def score_candidates(model, inputs, task, candidates, max_symbols=60):
    """Teacher-forced log-likelihood of candidate lemmas under the lemma decoder of ``model`` (a ``PIEModel``).

    ``candidates``: per word of the batch (sentences flattened), a list of lemma strings. Returns the same nesting with
    the summed log-probability of each candidate (``<eos>`` included)."""
    word, wlen = inputs["word_ids"], inputs["word_lengths"]
    char, clen = inputs["char_ids"], inputs["char_lengths"]
    emb, (wemb, cemb, cemb_outs, src_lengths) = model.embedding(word, wlen, char, clen, raw_words=inputs.get("raw_words"))
    enc_outs = model.encoder(emb, wlen) if model.encoder is not None else [emb]
    decoder, le = model.decoders[task], model.label_encoder.tasks[task]
    from papie.model import get_context
    context = get_context(enc_outs[model.tasks[task]["layer"]], wemb, wlen, model.tasks[task]["context"])
    extra = {}
    if getattr(decoder, "copy_init", False) or getattr(decoder, "use_copy", False):
        extra["source_ids"] = model._source_ids(task, char)
    pad = le.get_pad()
    scores = [[0.0] * len(c) for c in candidates]
    for j in range(max((len(c) for c in candidates), default=0)):
        labels = [(c[j] if j < len(c) else (c[0] if c else "")) for c in candidates]   # filler where a word has fewer
        ids = [le.transform([lab])[0][:max_symbols] for lab in labels]
        target, length = pad_batch(ids, pad, return_lengths=True)
        target, length = target.to(word.device), length.to(word.device)
        logits = decoder(target, length, cemb_outs, src_lengths, context=context, **extra)
        logp = logits if getattr(decoder, "use_copy", False) else F.log_softmax(logits, dim=-1)
        gold = target[1:]                                              # <bos> is not predicted
        lp = logp.gather(-1, gold.unsqueeze(-1)).squeeze(-1)           # (T-1, words)
        total = (lp * (gold != pad)).sum(0).tolist()
        for w, c in enumerate(candidates):
            if j < len(c):
                scores[w][j] = total[w]
    return scores


class LexiconRestriction:
    """Applied by ``Annotator`` to the predictions of each batch (see the module docstring)."""

    def __init__(self, lexicon, unknown="model", max_candidates=8, lemma_task=None, pos_task="pos"):
        if unknown not in ("model", "form"):
            raise ValueError("unknown must be 'model' or 'form'")
        self.readings = as_lexicon(lexicon)
        self.unknown, self.max_candidates = unknown, int(max_candidates)
        self.lemma_task, self.pos_task = lemma_task, pos_task

    def apply(self, annotator, batch, preds, chunks):
        """Edit ``preds`` in place. ``chunks``: the token lists of the batch's sentences."""
        model = annotator.model.model
        lt = self.lemma_task or next((t for t in annotator.all_tasks if model.tasks[t].level == "char"
                                      and isinstance(model.decoders[t], AttentionalDecoder)), None)
        if lt is None or lt not in preds:
            raise ValueError("the lexicon restriction needs an attentional lemma head that is switched on")
        le = model.label_encoder.tasks[lt]
        forms = [w for s in chunks for w in s]
        cands = []                                                    # per word: [(preprocessed lemma, original, pos set)]
        for f, greedy in zip(forms, preds[lt]):
            r = self.readings(f)
            items = [(le.preprocess([l])[0], l, p) for l, p in list(r.items())[:max(self.max_candidates, 1)]]
            if r and not any(pl == greedy for pl, _, _ in items):     # the model's lemma may be beyond the cap
                items += [(le.preprocess([l])[0], l, p) for l, p in list(r.items())[self.max_candidates:]
                          if le.preprocess([l])[0] == greedy][:1]
            cands.append(items)
        todo = [i for i, c in enumerate(cands) if len(c) > 1 and not any(pl == preds[lt][i] for pl, _, _ in c)]
        chosen = {}
        if todo:
            ts = set(todo)
            sc = score_candidates(model, batch, lt, [[pl for pl, _, _ in (cands[i] if i in ts else [])] for i in range(len(cands))])
            for i in todo:
                chosen[i] = max(range(len(cands[i])), key=lambda k: sc[i][k])
        for i, items in enumerate(cands):
            if not items:
                if self.unknown == "form":
                    preds[lt][i] = forms[i]
                continue
            k = next((k for k, (pl, _, _) in enumerate(items) if pl == preds[lt][i]), chosen.get(i, 0))
            preds[lt][i] = items[k][1]
        self._restrict_pos(annotator, batch, preds, chunks, cands, lt)

    def _restrict_pos(self, annotator, batch, preds, chunks, cands, lt):
        pt = self.pos_task
        if pt not in preds:
            return
        model = annotator.model.model
        table = model.label_encoder.tasks[pt].table
        chosen = {}                                                   # flat word index -> allowed pos labels
        flat = 0
        for s in chunks:
            for _ in s:
                items = cands[flat]
                if items:
                    lemma = preds[lt][flat]
                    pos = next((p for _, o, p in items if o == lemma), set())
                    allowed = [p for p in pos if p in table]
                    if allowed:
                        chosen[flat] = allowed
                flat += 1
        if not chosen:
            return
        logits = model({k: v for k, v in batch.items()}, [pt])[pt]    # (words in sentence, sentences, labels)
        flat = 0
        for k, s in enumerate(chunks):
            for j in range(len(s)):
                allowed = chosen.get(flat + j)
                if allowed and preds[pt][k][j] not in allowed:
                    ids = [table[p] for p in allowed]
                    best = max(ids, key=lambda i: float(logits[j, k, i]))
                    preds[pt][k][j] = model.label_encoder.tasks[pt].inverse_table[best]
            flat += len(s)
