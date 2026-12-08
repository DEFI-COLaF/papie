import json
import os
import re
import warnings
from collections import OrderedDict
from copy import deepcopy
from typing import Optional

import lightning as L
from lightning.pytorch.loggers import TensorBoardLogger
from torchmetrics.classification import Accuracy, MulticlassF1Score

import torch
import torch.nn.functional as F
from torch import nn
import pytorch_optimizer

from papie.data.label_encoder import MultiLabelEncoder
from papie.utils.constants import UNK
from papie.utils import torch_utils
from papie.utils.task import Task
from papie.layers import embedding
from papie.layers.encoder import RNNEncoder
from papie.layers.decoders import (
    LinearDecoder, CRFDecoder, AttentionalDecoder, AdvancedAttentionalDecoder,
    MaskedCharacterDecoder, LevenshteinDecoder, T5LemmaDecoder)
from papie.callbacks import PieProgressBar
from papie import metrics
from papie.taskscheduler import TaskScheduler


def apply_warmup(optimizer, step, warmup_steps):
    """Linear LR warmup, applied in place on ``optimizer`` for optimizer step ``step``
    (0-based). Remembers each group's base lr, reaches it exactly at ``step ==
    warmup_steps - 1`` and leaves the lr alone afterwards (so ReduceLROnPlateau still works)."""
    if warmup_steps <= 0 or step >= warmup_steps:
        return
    for g in optimizer.param_groups:
        base = g.setdefault("_warmup_base_lr", g["lr"])
        g["lr"] = base * (step + 1) / warmup_steps


def quantize_dynamic(model, inplace=True):
    """Apply INT8 dynamic quantization to the RNN and Linear layers for faster
    CPU inference (no retraining, small accuracy delta). Opt-in.

    ``inplace=True`` avoids a deepcopy of the (freshly-loaded) model: some
    attached objects (e.g. the label encoder) aren't deepcopy-able. Quantized
    RNNs are not ``nn.RNNBase`` subclasses, but ``RNNEmbedding`` only relies on
    a PackedSequence-compatible forward, which they provide.
    """
    return torch.quantization.quantize_dynamic(
        model, {nn.LSTM, nn.GRU, nn.Linear}, dtype=torch.qint8, inplace=inplace)


def get_context(outs, wemb, wlen, context_type):
    """Build the per-word context vector fed to a contextual (attentional)
    decoder, flattening the padded sentence batch to a flat word batch.
    Mirrors pie.models.model.get_context."""
    if context_type.lower() == 'sentence':
        return torch_utils.flatten_padded_batch(outs, wlen)
    elif context_type.lower() == 'word':
        return torch_utils.flatten_padded_batch(wemb, wlen)
    elif context_type.lower() == 'both':
        outs = torch_utils.flatten_padded_batch(outs, wlen)
        wemb = torch_utils.flatten_padded_batch(wemb, wlen)
        return torch.cat([outs, wemb], -1)
    else:
        return None


class PIEModel(nn.Module):
    encoder_frozen = False  # set by PaPie(freeze_encoder=True): no input dropout in front of the encoder

    def __init__(
            self,
            label_encoder,
            tasks: dict,  # {task['name']: task for task in tasks}
            wemb_dim,
            cemb_dim,
            cemb_layers,
            sent_layers,
            sent_hidden_size,
            include_lm,
            rnn_cell="GRU",
            dropout=0.0,
            use_byt5=False,
            byt5_model_name="google/byt5-small",
            byt5_num_layers=1,
            byt5_output_dim=None,
            byt5_normalization=None,
            use_sentence_encoder=True,
            source_encoder=None,  # 'char_rnn' | 'byt5' | 'soter' (use_byt5 is an alias for 'byt5')
            soter_config=None,  # kwargs for layers.soter.SoterEmbedding
            candidates=None  # external lemma/POS candidates, see papie.lexicon (None = off)
    ):
        super().__init__()

        self.label_encoder = label_encoder
        self.tasks = tasks
        self.include_lm = include_lm
        if source_encoder is None:
            source_encoder = "byt5" if use_byt5 else "char_rnn"
        if source_encoder not in ("char_rnn", "byt5", "soter"):
            raise ValueError("source_encoder must be char_rnn, byt5 or soter")
        self.source_encoder = source_encoder
        use_soter = source_encoder == "soter"
        use_byt5 = source_encoder == "byt5"
        # byte-aligned sources (ByT5 or soter): same decoder/LM guards apply
        byte_source = use_byt5 or use_soter
        self.use_byt5 = use_byt5
        self.use_sentence_encoder = use_sentence_encoder

        self.dropout = dropout

        if not use_sentence_encoder and not byte_source:
            raise ValueError(
                "use_sentence_encoder=False is only supported with source_encoder "
                "'byt5' or 'soter' (they contextualize; the char BiRNN does not).")
        if not use_sentence_encoder and include_lm:
            raise ValueError(
                "The bidirectional LM heads assume the sentence encoder's "
                "fwd/bwd split; set include_lm=False when use_sentence_encoder=False.")

        # Define all layers

        # Embedding layers
        self.wemb = None
        if wemb_dim > 0:
            self.wemb = embedding.WordEmbedding(
                num_embeddings=len(label_encoder.word),
                embedding_dim=wemb_dim,
                label_encoder=label_encoder.word,
                dropout=self.dropout
            )

        if use_soter:
            self.cemb = embedding.SoterEmbedding(**{
                "output_dim": byt5_output_dim or (cemb_dim * 2),
                "dropout": self.dropout, **(soter_config or {})})
        elif use_byt5:
            self.cemb = embedding.ByT5Embedding(
                model_name=byt5_model_name,
                num_layers=byt5_num_layers,
                output_dim=byt5_output_dim or (cemb_dim * 2),
                dropout=self.dropout,
                normalization=byt5_normalization
            )
        else:
            self.cemb = embedding.RNNEmbedding(
                num_embeddings=len(label_encoder.char),
                embedding_dim=cemb_dim,
                padding_idx=label_encoder.char.get_pad(),
                dropout=self.dropout,
                num_layers=cemb_layers,
                cell=rnn_cell
            )
        cand = None
        if candidates:
            cand = self._build_candidates(candidates, label_encoder)
        self.embedding = embedding.PIEEmbedding(self.wemb, self.cemb, candidates=cand)

        # Sentence-level RNN (optional: ByT5 already contextualizes per-sentence,
        # so it can be bypassed -- the per-word ByT5 vectors feed decoders directly)
        if use_sentence_encoder:
            self.encoder = RNNEncoder(
                in_size=self.embedding.embedding_dim,
                hidden_size=sent_hidden_size,
                num_layers=sent_layers,
                dropout=self.dropout,
                cell=rnn_cell
            )
            enc_out_dim = sent_hidden_size * 2  # bidirectional encoder
        else:
            self.encoder = None
            enc_out_dim = self.embedding.embedding_dim

        # Decoders
        decoders = {}
        for tname, task in self.tasks.items():

            if task['level'].lower() == 'char':
                if task['decoder'].lower() == 'attentional':
                    context_dim = 0
                    if task['context'].lower() == 'sentence':
                        context_dim = enc_out_dim  # bidirectional encoder
                    elif task['context'].lower() == 'word':
                        context_dim = wemb_dim
                    elif task['context'].lower() == 'both':
                        context_dim = enc_out_dim + wemb_dim
                    decoder = AttentionalDecoder(
                        label_encoder.tasks[tname], cemb_dim,
                        self.cemb.embedding_dim, context_dim=context_dim,
                        num_layers=cemb_layers, cell=rnn_cell, dropout=self.dropout)
                elif task['decoder'].lower() == 'advanced_attentional':
                    if byte_source and task.get('use_copy', True):
                        raise ValueError(
                            "use_copy needs char-aligned source states; it is "
                            "unsupported with use_byt5 (byte-aligned source ids).")
                    context_dim = 0
                    if task['context'].lower() == 'sentence':
                        context_dim = enc_out_dim
                    elif task['context'].lower() == 'word':
                        context_dim = wemb_dim
                    elif task['context'].lower() == 'both':
                        context_dim = enc_out_dim + wemb_dim
                    decoder = AdvancedAttentionalDecoder(
                        label_encoder.tasks[tname], cemb_dim,
                        self.cemb.embedding_dim, context_dim=context_dim,
                        num_layers=cemb_layers, cell=rnn_cell, dropout=self.dropout,
                        use_copy=task.get('use_copy', True),
                        source_init=task.get('source_init', True),
                        scheduled_sampling=task.get('scheduled_sampling', 0.0),
                        scheduled_sampling_start=task.get('scheduled_sampling_start', 0.0),
                        scheduled_sampling_end=task.get('scheduled_sampling_end', None),
                        scheduled_sampling_max_epochs=task.get(
                            'scheduled_sampling_max_epochs', None))
                elif task['decoder'].lower() == 't5':
                    if not byte_source:
                        raise ValueError("decoder 't5' needs a byte-level source encoder "
                                         "(source_encoder: soter, outs_scope: prompt, or byt5).")
                    decoder = T5LemmaDecoder(
                        label_encoder.tasks[tname], memory_dim=self.cemb.embedding_dim,
                        d_model=task.get('t5_d_model', 128), d_kv=task.get('t5_d_kv', 32),
                        d_ff=task.get('t5_d_ff', 512), num_layers=task.get('t5_num_layers', 3),
                        num_heads=task.get('t5_num_heads', 4), dropout=task.get('t5_dropout', 0.1),
                        label_smoothing=task.get('label_smoothing', 0.1),
                        max_len=task.get('t5_max_len', 40))
                    if task.get('t5_checkpoint'):
                        decoder.load_pretrained(task['t5_checkpoint'])
                elif task['decoder'].lower() == 'masked':
                    if byte_source and task.get('copy_init', False):
                        raise ValueError(
                            "copy_init is unsupported with use_byt5: source ids "
                            "are char-aligned, ByT5 source states are byte-aligned.")
                    context_dim = 0
                    if task['context'].lower() == 'sentence':
                        context_dim = enc_out_dim  # bidirectional encoder
                    elif task['context'].lower() == 'word':
                        context_dim = wemb_dim
                    elif task['context'].lower() == 'both':
                        context_dim = enc_out_dim + wemb_dim
                    decoder = MaskedCharacterDecoder(
                        label_encoder.tasks[tname], cemb_dim,
                        self.cemb.embedding_dim, context_dim=context_dim,
                        max_lemma_len=task.get('max_lemma_len', 20),
                        num_layers=task.get('mask_decoder_num_layers', 2),
                        num_heads=task.get('mask_decoder_num_heads', 4),
                        mask_ratio=task.get('mask_ratio', 0.3),
                        full_mask_probability=task.get('full_mask_probability', 0.5),
                        full_mask_start=task.get('full_mask_start', 0.0),
                        n_refinement_steps=task.get('n_refinement_steps', 3),
                        label_smoothing=task.get('label_smoothing', 0.1),
                        pad_loss_weight=task.get('pad_loss_weight', 0.1),
                        use_length_head=task.get('use_length_head', True),
                        max_off=task.get('length_max_off', 10),
                        length_weight=task.get('length_weight', 1.0),
                        length_weight_end=task.get('length_weight_end', 0.3),
                        curriculum=task.get('curriculum', True),
                        curriculum_max_epochs=task.get('curriculum_max_epochs', None),
                        copy_init=task.get('copy_init', False),
                        copy_init_prob=task.get('copy_init_prob', 0.5),
                        length_beam=task.get('length_beam', 1),
                        dropout=self.dropout)
                elif task['decoder'].lower() == 'levenshtein':
                    if byte_source:
                        raise ValueError(
                            "The Levenshtein decoder needs char-aligned source "
                            "states; it is unsupported with use_byt5 (byte-aligned).")
                    context_dim = 0
                    if task['context'].lower() == 'sentence':
                        context_dim = enc_out_dim
                    elif task['context'].lower() == 'word':
                        context_dim = wemb_dim
                    elif task['context'].lower() == 'both':
                        context_dim = enc_out_dim + wemb_dim
                    decoder = LevenshteinDecoder(
                        label_encoder.tasks[tname], cemb_dim,
                        self.cemb.embedding_dim, context_dim=context_dim,
                        num_heads=task.get('mask_decoder_num_heads', 4),
                        num_layers=task.get('mask_decoder_num_layers', 2),
                        max_insert_len=task.get('max_insert_len', 3),
                        action_weight=task.get('action_weight', 1.0),
                        replace_weight=task.get('replace_weight', 0.7),
                        insert_weight=task.get('insert_weight', 0.5),
                        dropout=self.dropout)
                elif task['decoder'].lower() == 'crf':
                    raise NotImplementedError(f"No CRFDecoder for char-level tasks yet")
                elif task['decoder'].lower() == 'linear':
                    raise NotImplementedError(f"No LinearDecoder for char-level tasks yet")
                else:
                    raise ValueError(
                        "Unknown decoder type {} for char-level task: {}".format(
                            task['decoder'], tname))

            elif task['level'].lower() == 'token':
                # linear
                if task['decoder'].lower() == 'linear':
                    srcs = list(task.get('inputs_from', ()) or ())
                    for s in srcs:
                        if s not in tasks or tasks[s]['level'].lower() != 'token' or s == tname:
                            raise ValueError(f"task {tname}: inputs_from {s!r} must be another token-level task")
                    decoder = LinearDecoder(
                        label_encoder.tasks[tname],
                        enc_out_dim + (self.embedding.embedding_dim if task.get('with_embedding', False) else 0) + sum(len(label_encoder.tasks[s]) for s in srcs),
                        hidden_size=task.get('hidden_size', 0),
                        dropout=task.get('head_dropout', 0.0)
                    )
                # crf
                elif task['decoder'].lower() == 'crf':
                    decoder = CRFDecoder(label_encoder.tasks[tname], enc_out_dim)
                else:
                    raise ValueError(
                        "Unknown decoder type {} for token-level task: {}".format(
                            task['decoder'], tname))
            else:
                raise ValueError(f"Unknown task level type: {task['level']}")

            self.add_module('{}_decoder'.format(tname), decoder)
            decoders[tname] = decoder

        self.decoders = decoders

        # LM decoders
        if self.include_lm:
            self.lm_fwd_decoder = LinearDecoder(
                label_encoder.word,
                sent_hidden_size,
                loss_ignore_index=-100
            )
            self.lm_bwd_decoder = LinearDecoder(
                label_encoder.word,
                sent_hidden_size,
                loss_ignore_index=-100
            )

    def _build_candidates(self, cfg, label_encoder):
        """``model.candidates``: sources (see papie.lexicon.sources), ``inject``
        (emb|outs), ``pos_task`` (task whose labels are the POS vocabulary, default ``pos``),
        ``pos_vocab`` (explicit list, wins), ``lemma_hash_dim``, ``dropout``, ``lowercase``."""
        from papie.lexicon import CandidateFeatures
        cfg = dict(cfg)
        pos_vocab = cfg.pop("pos_vocab", None)
        pos_task = cfg.pop("pos_task", "pos")
        if pos_vocab is None and pos_task in label_encoder.tasks:
            pos_vocab = [s for s in label_encoder.tasks[pos_task].inverse_table
                         if isinstance(s, str) and not (s.startswith("<") and s.endswith(">"))]
        emb_dim = self.cemb.embedding_dim + (self.wemb.embedding_dim if self.wemb is not None else 0)
        return CandidateFeatures(emb_dim=emb_dim, outs_dim=self.cemb.embedding_dim,
                                 pos_vocab=pos_vocab, **cfg)

    def enable_cache(self, maxsize=100000):
        """Enable the char-embedding cache for inference (see RNNEmbedding).

        Exact: the char encoding is context-free, so cached output is identical
        to uncached. Gives within-batch dedup and cross-request reuse."""
        if self.cemb is not None and hasattr(self.cemb, 'enable_cache'):
            self.cemb.enable_cache(maxsize)

    def disable_cache(self):
        if self.cemb is not None and hasattr(self.cemb, 'disable_cache'):
            self.cemb.disable_cache()

    def _source_ids(self, task, char):
        """Translate source char ids (input ``char`` vocab) into the per-task
        (lemma) vocab, index-aligned to ``cemb_outs``, for the masked decoder's
        copy-init. Cached per task; built by matching symbols across the two
        LabelEncoders (unknown source chars -> the lemma <unk>)."""
        cache = getattr(self, "_char2lemma_cache", None)
        if cache is None:
            cache = self._char2lemma_cache = {}
        table = cache.get(task)
        if table is None:
            src_le = self.label_encoder.char
            tgt_le = self.label_encoder.tasks[task]
            unk = tgt_le.get_unk()
            table = torch.tensor(
                [tgt_le.table.get(sym, unk) for sym in src_le.inverse_table],
                dtype=torch.int64)
            cache[task] = table
        return table.to(char.device)[char]

    def forward(self, inputs, target_tasks, use_lm=False):
        word = inputs["word_ids"]
        wlen = inputs["word_lengths"]
        char = inputs["char_ids"]
        clen = inputs["char_lengths"]
        raw_words = inputs.get("raw_words")

        logits = {}

        # Embedding (src_lengths: per-word char or byte source lengths)
        emb, (wemb, cemb, cemb_outs, src_lengths) = self.embedding(
            word, wlen, char, clen, raw_words=raw_words)

        # Encoder (optional: bypassed when use_sentence_encoder=False -> the
        # per-word embedding is used directly as the single "encoder layer")
        emb_raw = emb
        # a frozen encoder must see the same inputs in training and evaluation: no functional dropout then
        if not self.encoder_frozen:
            emb = F.dropout(emb, p=self.dropout, training=self.training)
        enc_outs = self.encoder(emb, wlen) if self.encoder is not None else [emb]

        # Decoder
        for task in target_tasks:
            outs = enc_outs[self.tasks[task]['layer']]
            if self.tasks[task].get('with_embedding', False):
                # lower-level, context-free per-word char-BiRNN vector next to the sentence-encoder output
                outs = torch.cat([outs, emb_raw], dim=-1)
            # outs = F.dropout(outs, p=0, training=self.training)
            decoder = self.decoders[task]
            if self.tasks[task]['level'].lower() == 'char':
                # Teacher-forced logits for the attentional/masked (lemma) decoder.
                # Needs the gold target char sequence, hence the full batch.
                if isinstance(decoder, (AttentionalDecoder, MaskedCharacterDecoder)):
                    target = inputs["tasks_encoded"][task]
                    length = inputs["tasks_lengths"][task]
                    cemb_outs_d = F.dropout(
                        cemb_outs, p=self.dropout, training=self.training)
                    context = get_context(
                        outs, wemb, wlen, self.tasks[task]['context'])
                    extra = {}
                    if getattr(decoder, "copy_init", False) or \
                            getattr(decoder, "use_copy", False):
                        extra["source_ids"] = self._source_ids(task, char)
                    logits[task] = decoder(
                        target, length, cemb_outs_d, src_lengths,
                        context=context, **extra)
                elif isinstance(decoder, LevenshteinDecoder):
                    target = inputs["tasks_encoded"][task]
                    cemb_outs_d = F.dropout(
                        cemb_outs, p=self.dropout, training=self.training)
                    context = get_context(
                        outs, wemb, wlen, self.tasks[task]['context'])
                    logits[task] = decoder(
                        self._source_ids(task, char), src_lengths, cemb_outs_d,
                        context=context, gold_ids=target)
                else:
                    raise NotImplementedError
            else:  # "token"
                if isinstance(decoder, LinearDecoder):
                    srcs = list(self.tasks[task].get('inputs_from', ()) or ())
                    if srcs:
                        # other heads' distributions (detached) as extra input features
                        aux = []
                        for s in srcs:
                            s_out = enc_outs[self.tasks[s]['layer']]
                            aux.append(F.softmax(self.decoders[s](s_out), dim=-1).detach())
                        outs = torch.cat([outs] + aux, dim=-1)
                    logits[task] = decoder(outs)
                # elif isinstance(decoder, CRFDecoder):
                #     raise NotImplementedError

        # LM
        if self.include_lm and (self.training or use_lm):
            if len(emb) > 1:  # can't compute loss for 1-length batches
                # always at first layer
                lm_inputs = enc_outs[0]
                lm_inputs = F.dropout(lm_inputs, p=0, training=self.training)
                fwd, bwd = lm_inputs.chunk(2, dim=2)
                # forward logits
                logits['lm_fwd'] = self.lm_fwd_decoder(torch_utils.pad(fwd[:-1], pos='pre'))
                # backward logits
                logits['lm_bwd'] = self.lm_bwd_decoder(torch_utils.pad(bwd[1:], pos='post'))

        return logits

    def predict(self, inputs, target_tasks, return_probs=False, use_lm=False):
        """
        inputs : DataLoader batch
        tasks : list of str, tasks to predict

        Char-level (attentional) tasks are decoded autoregressively with
        ``predict_max`` (no gold targets needed); token-level tasks reuse the
        teacher-forcing-free linear path via ``logits_to_preds``.
        """
        word = inputs["word_ids"]
        wlen = inputs["word_lengths"]
        char = inputs["char_ids"]
        clen = inputs["char_lengths"]
        raw_words = inputs.get("raw_words")

        # Are there any char-level tasks to decode autoregressively?
        char_tasks = [t for t in target_tasks
                      if self.label_encoder.tasks[t].level.lower() == 'char']
        token_tasks = [t for t in target_tasks if t not in char_tasks]

        preds, probs = {}, {}

        if char_tasks:
            emb, (wemb, cemb, cemb_outs, src_lengths) = self.embedding(
                word, wlen, char, clen, raw_words=raw_words)
            enc_outs = self.encoder(emb, wlen) if self.encoder is not None else [emb]
            for task in char_tasks:
                decoder = self.decoders[task]
                outs = enc_outs[self.tasks[task]['layer']]
                context = get_context(outs, wemb, wlen, self.tasks[task]['context'])
                extra = {}
                if getattr(decoder, "copy_init", False) or \
                        getattr(decoder, "use_copy", False) or \
                        isinstance(decoder, LevenshteinDecoder):
                    extra["source_ids"] = self._source_ids(task, char)
                if isinstance(decoder, AttentionalDecoder):
                    # longest lemma the greedy decoder may write (symbols: bytes for byte-encoded lemmas, so a
                    # Greek letter costs 2); the task's max_lemma_len, 20 by default as before
                    extra["max_seq_len"] = int(self.tasks[task].get('max_lemma_len', 20) or 20)
                beam = int(self.tasks[task].get('beam_size', 1) or 1)
                if isinstance(decoder, AttentionalDecoder) and beam > 1:
                    hyps, prob = decoder.predict_beam(
                        cemb_outs, src_lengths, beam_size=beam, context=context,
                        length_penalty=float(self.tasks[task].get('beam_length_penalty', 0.0) or 0.0),
                        **extra)
                else:
                    hyps, prob = decoder.predict_max(
                        cemb_outs, src_lengths, context=context, **extra)
                # stringify() returns the list of char tokens; join into a string
                hyps = [''.join(hyp) for hyp in hyps]
                preds[task] = hyps
                probs[task] = prob

        if token_tasks:
            logits = self(inputs, token_tasks, use_lm)
            tok_preds, tok_probs = self.logits_to_preds(
                inputs, logits, return_probs=True)
            preds.update(tok_preds)
            probs.update(tok_probs)

        if return_probs:
            return preds, probs
        return preds

    def logits_to_preds(self, inputs, task_to_logits, return_probs=False, decode=True):
        preds = {}
        probs = {}

        wlen = inputs["word_lengths"]

        for task, logits in task_to_logits.items():
            if task == "lm_fwd":
                decoder = self.lm_fwd_decoder
            elif task == "lm_bwd":
                decoder = self.lm_bwd_decoder
            else:
                decoder = self.decoders[task]
            if task in ["lm_fwd", "lm_bwd"] or self.label_encoder.tasks[task].level.lower() == 'token':
                if isinstance(decoder, LinearDecoder):
                    hyps, prob = decoder.logits_to_preds(logits, wlen, decode=decode)
                else:
                    raise NotImplementedError
            else:  # char-level (teacher-forced argmax; for eval/metrics only)
                if isinstance(decoder, (AttentionalDecoder, MaskedCharacterDecoder)):
                    # logits: (seq_len x batch_words x vocab); AttentionalDecoder's
                    # forward dropped <bos> (hence the -1 offset below),
                    # MaskedCharacterDecoder predicts every position (no offset).
                    scores, ids = torch.max(F.softmax(logits, dim=-1), dim=-1)
                    scores, ids = scores.transpose(0, 1), ids.transpose(0, 1)
                    lengths = inputs.get("tasks_lengths", {}).get(task)
                    le = self.label_encoder.tasks[task]
                    offset = 1 if isinstance(decoder, AttentionalDecoder) else 0
                    hyps, prob = [], []
                    for i in range(ids.size(0)):
                        seq = ids[i]
                        if lengths is not None:
                            seq = seq[:max(int(lengths[i]) - offset, 0)]
                        seq = seq.tolist()
                        hyps.append(le.inverse_transform(seq) if decode else seq)
                        prob.append(scores[i].tolist())
                elif isinstance(decoder, LevenshteinDecoder):
                    # edit logits -> reconstructed lemma by applying argmax edits
                    # to the source form (same reconstruction as inference).
                    source_ids = self._source_ids(task, inputs["char_ids"])
                    src_lengths = inputs["char_lengths"]
                    hyps = decoder.reconstruct(
                        logits, source_ids, src_lengths, decode=decode)
                    prob = [[] for _ in hyps]
                else:
                    raise NotImplementedError
            preds[task] = hyps
            probs[task] = prob

        if return_probs:
            return preds, probs
        else:
            return preds

    def decode_preds(self, preds):
        decoded_preds = {}

        for task, preds in preds.items():
            if task == "lm_fwd":
                decoder = self.lm_fwd_decoder
            elif task == "lm_bwd":
                decoder = self.lm_bwd_decoder
            else:
                decoder = self.decoders[task]

            if task in ["lm_fwd", "lm_bwd"] or self.label_encoder.tasks[task].level.lower() == 'token':
                if isinstance(decoder, LinearDecoder):
                    decoded_preds[task] = decoder.decode_preds(preds)
                else:
                    raise NotImplementedError
            else:  # char-level: join per-word char ids into strings
                if isinstance(decoder, (AttentionalDecoder, MaskedCharacterDecoder,
                                        LevenshteinDecoder)):
                    le = self.label_encoder.tasks[task]
                    decoded_preds[task] = [''.join(le.inverse_transform(seq))
                                           for seq in preds]
                else:
                    raise NotImplementedError

        return decoded_preds

    def load_state_dict_from_pretrained(
            self, label_encoder_pretrained, state_dict_pretrained, exclude=[]):
        """Warm-start (fine-tuning) from a pretrained model's weights, copied
        block-by-block and, where vocabularies differ, label-by-label.

        Ported from pie.models.model.SimpleModel.load_state_dict_from_pretrained.
        ``state_dict_pretrained`` is an *inner* PIEModel state_dict (keys like
        ``cemb.*``, ``encoder.rnn.*``, ``<task>_decoder.*``, ``lm_*``) — i.e.
        the converter's ``.state_dict.pt`` or a checkpoint's ``state_dict`` with
        the ``model.`` prefix stripped. Copies into module references, so the
        ``PIEEmbedding`` wrapper (which shares the same cemb/wemb objects) sees
        the updates without extra handling.

        Parameters
        ==========
        label_encoder_pretrained : MultiLabelEncoder of the pretrained model
        state_dict_pretrained : OrderedDict of the pretrained inner PIEModel
        exclude : list, parts to skip. Values: "wemb", "cemb", "cemb_rnn",
            "sent_rnn", "lm", and any task name.
        """
        def get_module_state_dict(module_str, full_state_dict):
            return OrderedDict({
                k.replace(module_str, ""): v for k, v in full_state_dict.items()
                if k.startswith(module_str)
            })

        def load_pretrained_module_in_block(module, module_name):
            module_pretrained_state_dict = get_module_state_dict(
                module_name + ".", state_dict_pretrained)
            assert module_pretrained_state_dict, \
                f"Module {module_name} not found in the pretrained state_dict"
            module.load_state_dict(module_pretrained_state_dict)
            print(f"Loaded module '{module_name}'")
            return list(module_pretrained_state_dict.keys())

        def load_state_dict_label_by_label(
                module, module_str, labels_table_key, label_encoder_pretrained,
                state_dict_pretrained, is_task=False, exclude_params_regex=None):
            params_to_update = []
            for param_tuples in [module.named_buffers(), module.named_parameters()]:
                names = [
                    p[0] for p in param_tuples
                    if not (exclude_params_regex and re.search(exclude_params_regex, p[0]))
                ]
                if names:
                    params_to_update.extend(names)

            if is_task:
                labels_dict_pretrained = label_encoder_pretrained.tasks[labels_table_key].table
                labels_dict_current = self.label_encoder.tasks[labels_table_key].table
            else:
                labels_dict_pretrained = getattr(label_encoder_pretrained, labels_table_key).table
                labels_dict_current = getattr(self.label_encoder, labels_table_key).table

            nb_labels_new_model = len(labels_dict_current)
            nb_pretrained_labels = len(labels_dict_pretrained)

            total_updated = 0
            for w, idx in labels_dict_pretrained.items():
                if w in labels_dict_current:
                    model_w_idx = labels_dict_current[w]
                    for param_name in params_to_update:
                        param_attr = module
                        for param_part in param_name.split("."):
                            param_attr = getattr(param_attr, param_part)
                        param_attr.data[model_w_idx].copy_(
                            state_dict_pretrained[f"{module_str}.{param_name}"][idx])
                    total_updated += 1

            print(f"Initialized {total_updated}/{nb_labels_new_model} params from "
                  f"module {module_str} ({nb_pretrained_labels} in pretrained model)"
                  f" - params {params_to_update} of module '{module_str}' loaded")
            return {"total_updated": total_updated,
                    "nb_labels_new_model": nb_labels_new_model,
                    "nb_labels_pretrained": nb_pretrained_labels,
                    "params_updated": params_to_update}

        model_parts_to_load = ["wemb", "cemb", "cemb_rnn", "sent_rnn"]
        if self.include_lm:
            model_parts_to_load.append("lm")
        model_parts_to_load.extend(list(self.tasks.keys()))
        if exclude:
            model_parts_to_load = [p for p in model_parts_to_load if p not in exclude]

        model_params_loaded = []

        # Word embeddings (label-by-label; papie wraps in WordEmbedding)
        if "wemb" in model_parts_to_load and self.wemb is not None \
                and "wemb.wemb.weight" in state_dict_pretrained:
            load_stats = load_state_dict_label_by_label(
                self.wemb, "wemb", "word",
                label_encoder_pretrained, state_dict_pretrained)
            model_params_loaded.extend([f"wemb.{p}" for p in load_stats['params_updated']])

        # Character embeddings (label-by-label)
        if "cemb" in model_parts_to_load:
            load_stats = load_state_dict_label_by_label(
                self.cemb.emb, "cemb.emb", "char",
                label_encoder_pretrained, state_dict_pretrained)
            model_params_loaded.extend([f"cemb.emb.{p}" for p in load_stats['params_updated']])

        # Character-level RNN encoder (block)
        if "cemb_rnn" in model_parts_to_load:
            params_updated = load_pretrained_module_in_block(self.cemb.rnn, "cemb.rnn")
            model_params_loaded.extend([f"cemb.rnn.{p}" for p in params_updated])

        # Sentence-level RNN encoder (block)
        if "sent_rnn" in model_parts_to_load:
            params_updated = load_pretrained_module_in_block(self.encoder.rnn, "encoder.rnn")
            model_params_loaded.extend([f"encoder.rnn.{p}" for p in params_updated])

        # External candidate features (projections of the Collatinus/dictionary features; block copy). Only when
        # both models have them with identical shapes (same POS vocabulary / hash size), otherwise they stay fresh.
        cand = getattr(self.embedding, "candidates", None)
        if cand is not None and "candidates" not in exclude:
            cand_sd = get_module_state_dict("embedding.candidates.", state_dict_pretrained)
            if cand_sd:
                try:
                    cand.load_state_dict(cand_sd)
                    print("Loaded module 'embedding.candidates'")
                    model_params_loaded.extend([f"embedding.candidates.{p}" for p in cand_sd])
                except RuntimeError as e:
                    warnings.warn(f"Candidate features not transferred (shape mismatch): {str(e)[:200]}")
            else:
                warnings.warn("The pretrained model has no candidate features; they start fresh (zero projection).")

        # Language model heads (label-by-label over the word vocab)
        if "lm" in model_parts_to_load:
            for module_name, module in [("lm_fwd_decoder", self.lm_fwd_decoder),
                                        ("lm_bwd_decoder", self.lm_bwd_decoder)]:
                load_stats = load_state_dict_label_by_label(
                    module, module_name, "word",
                    label_encoder_pretrained, state_dict_pretrained)
                model_params_loaded.extend(
                    [f"{module_name}.{p}" for p in load_stats['params_updated']])

        # Task-specific decoders
        for tname in self.tasks.keys():
            if tname not in model_parts_to_load:
                continue
            if tname not in label_encoder_pretrained.tasks:
                found = False
                for pre in list(label_encoder_pretrained.tasks.keys()):
                    if tname.lower() == pre.lower():
                        label_encoder_pretrained.tasks[tname] = label_encoder_pretrained.tasks[pre]
                        found = True
                        warnings.warn(
                            f"Task {tname} not found in pretrained label encoder, but "
                            f"{pre} was; loading {pre}'s params into {tname}.")
                        break
                if not found:
                    warnings.warn(f"Task {tname} not found in the pretrained label encoder.")
                    continue

            decoder = self.decoders[tname]
            module_name = tname + "_decoder"
            if isinstance(decoder, CRFDecoder):
                warnings.warn(f"Task {tname}: a CRF head is not transferred (label transitions); it starts fresh.")
                continue
            if isinstance(decoder, LinearDecoder):
                load_stats = load_state_dict_label_by_label(
                    decoder, module_name, tname,
                    label_encoder_pretrained, state_dict_pretrained, is_task=True)
                model_params_loaded.extend(
                    [f"{module_name}.{p}" for p in load_stats['params_updated']])
            elif isinstance(decoder, T5LemmaDecoder):
                warnings.warn(
                    f"Vocabulary-aware transfer of the T5 decoder ('{tname}') is not implemented; use "
                    f"`model.init_from` (exact load, same label vocabulary) or the task's `t5_checkpoint`. "
                    f"'{module_name}' is left at its fresh initialization.")
                continue
            elif isinstance(decoder, AttentionalDecoder):
                # label-related params (embs, proj, nll_weight) label-by-label ...
                label_params = "^(embs|proj|nll_weight)"
                load_stats = load_state_dict_label_by_label(
                    decoder, module_name, tname,
                    label_encoder_pretrained, state_dict_pretrained, is_task=True,
                    exclude_params_regex=f"^(?!{label_params[1:]})")
                model_params_loaded.extend(
                    [f"{module_name}.{p}" for p in load_stats['params_updated']])
                # ... every other sub-module (rnn, attn, and for the advanced decoder the copy gate,
                # source-init layers, ...) is vocabulary-independent: loaded in block
                for sub, child in decoder.named_children():
                    if sub in ("embs", "proj") or not any(True for _ in child.parameters()):
                        continue
                    params_updated = load_pretrained_module_in_block(child, f"{module_name}.{sub}")
                    model_params_loaded.extend(
                        [f"{module_name}.{sub}.{p}" for p in params_updated])
            elif isinstance(decoder, MaskedCharacterDecoder):
                warnings.warn(
                    f"Warm-starting MaskedCharacterDecoder ('{tname}') from a "
                    f"pretrained checkpoint is not implemented; leaving "
                    f"'{module_name}' at its fresh initialization.")
                continue
            else:
                raise NotImplementedError(
                    f"Can only warm-start Linear and attentional-family decoders "
                    f"(found {type(decoder)})")

        # Report anything left uninitialized (kept at its fresh init)
        not_loaded = set(self.state_dict().keys()).difference(set(model_params_loaded))
        if not_loaded:
            print("Not warm-started (left at init):\n\t- "
                  + "\n\t- ".join(sorted(not_loaded)))


class PaPie(L.LightningModule):
    def __init__(
            self,
            multilabelencoder: MultiLabelEncoder,
            tasks_dict: dict[str, Task],
            include_lm: bool,
            model_config: dict,
            task_scheduler_config: dict,
            optimizer_config: dict,
            lr_scheduler_config: dict,
            sample_log_n: int = 20,
            candidates: Optional[dict] = None,
            init_from: Optional[str] = None,
            init_from_mode: str = "exact",
            init_from_exclude: Optional[list] = None,
            freeze_encoder: bool = False
    ):
        """``init_from``: path of a papie checkpoint whose weights warm-start this model when
        training begins (``fit`` without ``--ckpt_path``; exact load, so architecture and label
        vocabulary must match; fresh optimizer and scheduler). Used by ``fit-silver`` to fine-tune on gold data after a silver phase.

        ``candidates`` (top level on purpose, so a small yaml can be layered on any config
        with ``-c``): external lemma/POS candidate features, see ``papie.lexicon`` and
        the "Candidate features" page of the documentation. ``None`` = off."""
        super().__init__()
        self.multilabelencoder = multilabelencoder
        self.tasks = tasks_dict
        self.include_lm = include_lm
        self.sample_log_n = sample_log_n
        if init_from_mode not in ("exact", "transfer"):
            raise ValueError("init_from_mode must be 'exact' or 'transfer'")
        self.init_from = init_from
        self.init_from_mode = init_from_mode
        self.init_from_exclude = list(init_from_exclude or [])
        self._init_from_done = False

        self.model = PIEModel(
            label_encoder=multilabelencoder,
            tasks=self.tasks,
            include_lm=include_lm,
            **({**model_config, "candidates": candidates} if candidates else model_config)
        )

        # Setup training schedulers
        if task_scheduler_config:
            self.task_scheduler_config = deepcopy(task_scheduler_config)
            self.task_scheduler_monitor = self.task_scheduler_config.pop("monitor")
            self.task_scheduler = TaskScheduler(list(self.tasks.values()), self.include_lm, **self.task_scheduler_config)
        else:
            self.task_scheduler_monitor = None
            self.task_scheduler = None
        self.optimizer_config = optimizer_config
        self.lr_scheduler_config = lr_scheduler_config

        # Setup evaluation metrics
        self.losses = {}
        self.metrics = {}

        self.accuracy_all = {}
        self.f1_all = {}
        self.accuracy_known = {}
        self.accuracy_unk = {}
        self.accuracy_amb = {}
        self.accuracy_unk_targets = {}

        self._configure_metrics()

        # Save hyperparameters
        self.save_hyperparameters()

        # Frozen encoder: only the task decoders (heads) are trained
        self.freeze_encoder = freeze_encoder
        self.model.encoder_frozen = bool(freeze_encoder)
        if freeze_encoder:
            if include_lm:
                raise ValueError("freeze_encoder is incompatible with include_lm (LM heads need the encoder trained)")
            if candidates:
                raise ValueError("freeze_encoder is incompatible with candidate features (their projections live in the embedding)")
        for m in self._frozen_modules():
            m.requires_grad_(False)

    def _frozen_modules(self):
        """Modules kept fixed: with ``freeze_encoder`` the word/char embedding and sentence encoder,
        plus the decoder of every task flagged ``frozen`` (e.g. a pretrained POS head)."""
        mods = []
        if getattr(self, "freeze_encoder", False):
            mods.append(self.model.embedding)
            if self.model.encoder is not None:
                mods.append(self.model.encoder)
        for name, task in self.tasks.items():
            if task.get('frozen', False):
                mods.append(self.model.decoders[name])
        return mods

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            # frozen encoder stays in eval mode (no dropout), like the frozen ByT5
            for m in self._frozen_modules():
                m.eval()
        return self

    def _configure_metrics(self):
        if self.include_lm:
            num_classes = len(self.multilabelencoder.word)
            self.accuracy_all["lm_fwd"] = Accuracy(task="multiclass", num_classes=num_classes)
            self.accuracy_all["lm_bwd"] = Accuracy(task="multiclass", num_classes=num_classes)
            self.accuracy_known["lm_fwd"] = Accuracy(task="multiclass", num_classes=num_classes)
            self.accuracy_known["lm_bwd"] = Accuracy(task="multiclass", num_classes=num_classes)
        for task_name, task in self.tasks.items():
            num_classes = len(self.multilabelencoder.tasks[task_name])
            self.accuracy_all[task_name] = Accuracy(task="multiclass", num_classes=num_classes)
            self.accuracy_known[task_name] = Accuracy(task="multiclass", num_classes=num_classes)
            self.accuracy_unk[task_name] = Accuracy(task="multiclass", num_classes=num_classes)
            self.accuracy_amb[task_name] = Accuracy(task="multiclass", num_classes=num_classes)
            if task['level'].lower() == 'char':
                self.accuracy_unk_targets[task_name] = Accuracy(task="multiclass", num_classes=num_classes)
            else:
                # macro F1 over the task's classes (absent classes are ignored by torchmetrics), logged as
                # <prefix>_<task>_f1_all next to <prefix>_<task>_accuracy_all
                self.f1_all[task_name] = MulticlassF1Score(num_classes=num_classes, average="macro")

        self.metrics = {
            "accuracy": {
                "all": self.accuracy_all,
                "known": self.accuracy_known,
                "unknown": self.accuracy_unk,
                "ambiguous": self.accuracy_amb,
                "unknown_targets": self.accuracy_unk_targets
            },
            "f1": {"all": self.f1_all}
        }

        # Char-level (lemma) accuracy is a word-level exact-match metric computed
        # from free-running predictions (not the per-char MulticlassAccuracy
        # above); accumulate hit/total counts over the eval epoch.
        self._char_tasks = [t for t, task in self.tasks.items()
                            if task['level'].lower() == 'char']
        self._char_correct = {t: 0 for t in self._char_tasks}
        self._char_total = {t: 0 for t in self._char_tasks}
        # (form, gold, pred) triples, capped at `sample_log_n` per epoch, for
        # the TensorBoard sample table (see _log_char_samples).
        self._char_samples = {t: [] for t in self._char_tasks}

        # Length-head (EOS) accuracy: for masked-decoder char tasks that use the
        # length head, score its target-length-offset prediction directly off
        # the tensors the decoder stashes each forward (no extra inference).
        self._length_tasks = [
            t for t in self._char_tasks
            if isinstance(self.model.decoders[t], MaskedCharacterDecoder)
            and self.model.decoders[t].use_length_head]
        self._length_correct = {t: 0 for t in self._length_tasks}
        self._length_total = {t: 0 for t in self._length_tasks}

    def _eval_char_tasks(self, batch):
        """Free-running (autoregressive) decode of char tasks and accumulate
        exact word-level lemma matches vs gold (the real lemmatization metric,
        same decoding as inference)."""
        if not self._char_tasks:
            return
        inputs = {k: batch[k] for k in
                  ("word_ids", "word_lengths", "char_ids", "char_lengths")}
        inputs["raw_words"] = batch["raw_words"]  # needed by the ByT5 embedding
        with torch.inference_mode():
            preds = self.model.predict(inputs, self._char_tasks, return_probs=False)
        forms = [w for seq in batch["raw_words"] for w in seq]
        for t in self._char_tasks:
            le = self.multilabelencoder.tasks[t]
            gold = [lab for seq in batch["raw_tasks"][t] for lab in seq]
            gold = le.preprocess(gold)  # match the form the model is trained to emit
            limit = int(self.tasks[t].get('max_lemma_len', 20) or 20)
            byte = getattr(le, "encoding", "char") == "byte"
            for form, h, g in zip(forms, preds[t], gold):
                if not getattr(self, "_warned_len", False) and isinstance(self.model.decoders[t], AttentionalDecoder) \
                        and (len(g.encode("utf8")) if byte else len(g)) + 1 > limit:
                    self._warned_len = True
                    warnings.warn(f"task {t!r}: a gold lemma ({g!r}) needs more than max_lemma_len={limit} decoding steps, "
                                  f"so the free-running decoder cuts it and the metric under-counts; raise "
                                  f"`max_lemma_len` in the task (bytes for byte-encoded lemmas: Greek letters cost 2)")
                self._char_total[t] += 1
                self._char_correct[t] += int(h == g)
                if len(self._char_samples[t]) < self.sample_log_n:
                    self._char_samples[t].append((form, g, h))

    def _log_char_accuracy(self, prefix):
        for t in self._char_tasks:
            total = self._char_total[t]
            acc = (self._char_correct[t] / total) if total else 0.0
            self.log(f"{prefix}_{t}_accuracy_all", acc, prog_bar=True)
            self._char_correct[t] = 0
            self._char_total[t] = 0

    def _eval_length_accuracy(self):
        """Accumulate length-head (EOS) accuracy from the tensors the masked
        decoder stashed during the most recent teacher-forced forward: whether
        the argmax target-length-offset class matched the gold offset class.
        No extra inference -- must be called after ``self.model(batch, ...)``."""
        for t in self._length_tasks:
            dec = self.model.decoders[t]
            logits = dec._last_length_logits
            if logits is None:
                continue
            gold_off = (dec._last_gold_lengths - dec._last_src_lengths).clamp(
                -dec.max_off, dec.max_off) + dec.max_off
            pred = logits.argmax(-1)
            self._length_correct[t] += int((pred == gold_off).sum().item())
            self._length_total[t] += gold_off.numel()

    def _log_length_accuracy(self, prefix):
        for t in self._length_tasks:
            total = self._length_total[t]
            acc = (self._length_correct[t] / total) if total else 0.0
            self.log(f"{prefix}_{t}_length_accuracy", acc, prog_bar=True)
            self._length_correct[t] = 0
            self._length_total[t] = 0

    def _log_char_samples(self, prefix):
        """Log a small table of (form, gold lemma, predicted lemma) to
        TensorBoard, so prediction quality can be inspected directly rather
        than only through the aggregate word-level accuracy."""
        if not self._char_tasks:
            return

        tb_logger = next(
            (lg for lg in self.trainer.loggers if isinstance(lg, TensorBoardLogger)),
            None)

        for t in self._char_tasks:
            samples = self._char_samples[t]
            if tb_logger is not None and samples:
                lines = ["| form | gold | pred | match |", "|---|---|---|---|"]
                for form, gold, pred in samples:
                    match = "yes" if gold == pred else "no"
                    lines.append(f"| {form} | {gold} | {pred} | {match} |")
                tb_logger.experiment.add_text(
                    f"{prefix}_{t}_samples", "\n".join(lines),
                    global_step=self.current_epoch)
            self._char_samples[t] = []

    def _reset_metrics(self):
        for metric_name, metric_dict in self.metrics.items():
            for subset_name, subset_dict in metric_dict.items():
                for task_name, task_metric in subset_dict.items():
                    task_metric.reset()

    def configure_callbacks(self):
        # Split-sorted, bracketed progress-bar labels (display only; logged
        # metric names are unchanged). Drop any progress bar Lightning already
        # added by default (Rich or TQDM) so ours is the only one -- Lightning's
        # configure_callbacks merge only overrides by subclass, which wouldn't
        # catch the Rich default.
        from lightning.pytorch.callbacks import ProgressBar
        self.trainer.callbacks = [
            c for c in self.trainer.callbacks if not isinstance(c, ProgressBar)]
        return [PieProgressBar()]

    def on_before_optimizer_step(self, optimizer):
        apply_warmup(optimizer, self.trainer.global_step, getattr(self, "warmup_steps", 0))

    def configure_optimizers(self):
        return_dict = {}

        # Get optimizer class
        optimizer_name = self.optimizer_config["name"]
        if hasattr(torch.optim, optimizer_name):
            optimizer_class = getattr(torch.optim, optimizer_name)
        elif hasattr(pytorch_optimizer, optimizer_name):
            optimizer_class = getattr(pytorch_optimizer, optimizer_name)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")

        # Get scheduler class
        lr_scheduler_name = self.lr_scheduler_config["name"]
        lr_scheduler_class = getattr(torch.optim.lr_scheduler, lr_scheduler_name)

        # Instantiate optimizer
        optimizer_config_copy = deepcopy(self.optimizer_config)
        del optimizer_config_copy["name"]
        # optional linear warmup (not an optimizer kwarg): applied in on_before_optimizer_step
        self.warmup_steps = int(optimizer_config_copy.pop("warmup_steps", 0))
        optimizer = optimizer_class(
            [p for p in self.parameters() if p.requires_grad], **optimizer_config_copy)
        return_dict["optimizer"] = optimizer

        # Instantiate LR scheduler
        lr_scheduler_config_copy = deepcopy(self.lr_scheduler_config)
        del lr_scheduler_config_copy["name"]
        if "monitor" in lr_scheduler_config_copy:
            return_dict["monitor"] = lr_scheduler_config_copy.pop("monitor")
        lr_scheduler = lr_scheduler_class(optimizer, **lr_scheduler_config_copy)
        return_dict["lr_scheduler"] = lr_scheduler

        return return_dict

    def compute_loss(self, batch, logits_dict, target_tasks, skip_lm=False):
        # Compute loss for each task
        tasks_losses = {}
        for task in target_tasks:
            decoder = self.model.decoders[task]
            target = batch["tasks_encoded"][task]
            if self.tasks[task]['level'].lower() == 'char':
                if isinstance(decoder, (AttentionalDecoder, MaskedCharacterDecoder,
                                        LevenshteinDecoder)):
                    tasks_losses[task] = decoder.loss(logits_dict[task], target)
                else:
                    raise NotImplementedError
            else:  # "token"
                if isinstance(decoder, LinearDecoder):
                    tasks_losses[task] = decoder.loss(logits_dict[task], target)

        if self.include_lm and not skip_lm:
            target_words = batch["word_ids"]
            # Mark word targets with indexes to ignore (PAD and UNK)
            index_pad = self.multilabelencoder.word.get_pad()
            index_unk = self.multilabelencoder.word.table[UNK]
            ignore_indexes = torch.tensor([index_pad, index_unk]).to(target_words.device)
            target_words = torch.where(
                torch.isin(target_words, ignore_indexes),
                self.model.lm_fwd_decoder.loss_ignore_index,  # -100
                target_words
            )
            for lm_dir, lm_decoder in zip(
                    ["lm_fwd", "lm_bwd"],
                    [self.model.lm_fwd_decoder, self.model.lm_bwd_decoder]
            ):
                tasks_losses[lm_dir] = lm_decoder.loss(logits_dict[lm_dir], target_words)

        # Compute total loss as sum of weighted task losses
        task_weights = self.task_scheduler.get_weights()
        total_loss = sum([task_weights.get(task, 1) * loss for task, loss in tasks_losses.items()])

        return total_loss, tasks_losses

    def compute_metrics(self, inputs, preds):
        """
        Compute accuracy for each task
        :param inputs: batch (dict)
        :param preds: dict of predicted labels (encoded = integers)
        """
        # Flatten all tokens of all input lines
        tokens = [w for seq in inputs["raw_words"] for w in seq]

        # Get true values and flatten token-level predictions
        for task in preds.keys():
            # Char-level (lemma) accuracy is a sequence-generation metric, not a
            # per-token classification; skip it here (loss still drives training
            # and is logged/monitored). TODO: proper free-running lemma accuracy.
            if task not in ["lm_fwd", "lm_bwd"] \
                    and self.multilabelencoder.tasks[task].level.lower() == 'char':
                continue
            if task in ["lm_fwd", "lm_bwd"]:
                le = self.multilabelencoder.word
                # Flatten targets + Filter out sentences with only 1 word
                trues_raw = [w for seq in inputs["raw_words"] for w in seq
                               if len(seq) > 1]
            else:
                le = self.multilabelencoder.tasks[task]
                # Flatten targets
                trues_raw = [label for seq in inputs["raw_tasks"][task] for label in seq]
            # Run preprocessing functions
            trues_raw = le.preprocess(trues_raw)
            # Get trues encoded
            trues_encoded = torch.tensor(le.transform(trues_raw))
            # Flatten predictions
            if le.level == "token":
                preds[task] = torch.tensor([int(pred) for seq in preds[task] for pred in seq])

            # Compute accuracy on each split all/known/unk/amb/unk_trg
            # all
            assert len(preds[task]) == len(trues_encoded)
            self.accuracy_all[task](preds[task], trues_encoded)
            if task in self.f1_all:
                self.f1_all[task](preds[task], trues_encoded)
            # subsets
            if task in self.accuracy_unk:
                # Split preds and trues into known/unk/amb/unk_trg
                known_targets = self.multilabelencoder.known_targets.get(task, None)
                # known_targets = self.known_targets if task['level'].lower() == 'char' else None
                subsets = metrics.split_known_unk_amb(
                    preds[task], trues_encoded, trues_raw, tokens,
                    self.multilabelencoder.known_tokens,
                    self.multilabelencoder.ambiguous_tokens[task],
                    known_targets
                )
                if known_targets:
                    subset_known, subset_unk, subset_amb, subset_unk_trg = subsets
                else:
                    subset_known, subset_unk, subset_amb = subsets
                # Compute known accuracy
                if len(subset_known[0]):
                    self.accuracy_known[task](*subset_known)
                # Compute unk accuracy
                if len(subset_unk[0]):
                    self.accuracy_unk[task](*subset_unk)
                # Compute amb accuracy
                if len(subset_amb[0]):
                    self.accuracy_amb[task](*subset_amb)
                if known_targets and len(subset_unk_trg[0]):
                    self.accuracy_unk_targets[task](*subset_unk_trg)

    def log_loss(self, total_loss, tasks_losses, prefix, batch_size, on_step=False, on_epoch=True, **log_kwargs):
        log_kwargs = {"on_step": on_step, "on_epoch": on_epoch, **log_kwargs}
        # total loss shown on the progress bar
        self.log(f"{prefix}_loss_total", total_loss, batch_size=batch_size,
                 prog_bar=True, **log_kwargs)
        for task, loss in tasks_losses.items():
            self.log(f"{prefix}_loss_{task}", loss, batch_size=batch_size, **log_kwargs)

    def log_metrics(self, prefix, on_step=False, on_epoch=True, **log_kwargs):
        log_kwargs = {"on_step": on_step, "on_epoch": on_epoch, **log_kwargs}
        for metric_name, metric_dict in self.metrics.items():
            for subset_name, subset_dict in metric_dict.items():
                for task_name, task_metric in subset_dict.items():
                    # Only log metrics that were actually updated this epoch.
                    # Skips: char-level (lemma) accuracy (handled separately via
                    # exact match), the lm "known" metrics that are never
                    # updated, and token subsets (known/unk/amb) that had no
                    # samples this epoch. Avoids torchmetrics' spurious
                    # "compute before update" warning.
                    if getattr(task_metric, "_update_count", 0) == 0:
                        continue
                    score = task_metric.compute()
                    metric_full_name = f"{prefix}_{task_name}_{metric_name}_{subset_name}"
                    # surface the headline "all" accuracy of real tasks on the
                    # progress bar (keep LM aux accuracies file-only)
                    on_bar = subset_name == "all" and task_name not in ("lm_fwd", "lm_bwd")
                    self.log(metric_full_name, score, prog_bar=on_bar, **log_kwargs)

    def on_train_epoch_start(self):
        """Advance any MaskedCharacterDecoder's masking/length curriculum
        (full_mask_probability low->high, length_weight high->low) by training
        progress = current_epoch / (max_epochs - 1)."""
        for dec in self.model.decoders.values():
            # MaskedCharacterDecoder (mask/length curriculum) and
            # AdvancedAttentionalDecoder (scheduled-sampling ε ramp) both expose
            # update_curriculum; the plain AttentionalDecoder does not.
            if hasattr(dec, "update_curriculum"):
                max_epochs = dec.curriculum_max_epochs or self.trainer.max_epochs or 1
                progress = self.current_epoch / max(max_epochs - 1, 1)
                dec.update_curriculum(progress)

    def training_step(self, batch, batch_idx):
        target_tasks = list(batch["tasks_encoded"])  # Names of the tasks to predict

        # Pass through the model (full batch: char-level decoders need the gold
        # target sequences for teacher forcing)
        logits = self.model(batch, target_tasks)

        # Compute loss
        total_loss, tasks_losses = self.compute_loss(batch, logits, target_tasks)

        # Log loss (per-step so the progress bar updates live during training)
        self.log_loss(total_loss, tasks_losses, "train", len(batch["word_lengths"]),
                      on_step=True, on_epoch=True)

        return total_loss

    def validation_step(self, batch, batch_idx):
        target_tasks = list(batch["tasks_encoded"].keys())  # Names of the tasks to predict

        # Pass through the model
        logits = self.model(batch, target_tasks, use_lm=True)

        # Length-head (EOS) accuracy off the freshly-stashed length logits
        self._eval_length_accuracy()

        # Compute loss
        total_loss, tasks_losses = self.compute_loss(batch, logits, target_tasks)
        self.losses = tasks_losses

        # Log loss
        self.log_loss(total_loss, tasks_losses, "val", len(batch["word_lengths"]))

        # Compute metrics
        preds = self.model.logits_to_preds(batch, logits, return_probs=False, decode=False)
        self.compute_metrics(batch, preds)
        # word-level lemma (char) accuracy via free-running decode
        self._eval_char_tasks(batch)

        return total_loss

    def on_validation_epoch_end(self):
        # Update task_scheduler
        if self.task_scheduler_monitor == "loss":
            metric_dict = self.losses
        else:
            metric_name, subset_name = self.task_scheduler_monitor.split("_")
            metric_dict = deepcopy(self.metrics[metric_name][subset_name])
            if self.include_lm:
                metric_dict.update({"lm_fwd": self.losses["lm_fwd"], "lm_bwd": self.losses["lm_bwd"]})
        self.task_scheduler.step(scores=metric_dict)

        # Log metrics
        self.log_metrics("val")
        self._log_char_accuracy("val")
        self._log_length_accuracy("val")
        self._log_char_samples("val")

        # Reset metrics
        self._reset_metrics()

        super().on_validation_epoch_end()

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        target_tasks = list(batch["tasks_encoded"].keys())  # Names of the tasks to predict

        # Pass through the model
        logits = self.model(batch, target_tasks, use_lm=False)

        # Length-head (EOS) accuracy off the freshly-stashed length logits
        self._eval_length_accuracy()

        # Compute loss
        total_loss, tasks_losses = self.compute_loss(batch, logits, target_tasks, skip_lm=True)

        # Log loss
        self.log_loss(total_loss, tasks_losses, "test", len(batch["word_lengths"]))

        # Compute metrics
        preds = self.model.logits_to_preds(batch, logits, return_probs=False, decode=False)
        self.compute_metrics(batch, deepcopy(preds))
        # word-level lemma (char) accuracy via free-running decode
        self._eval_char_tasks(batch)

        # Decode predictions
        self.preds[batch_idx] = (self.model.decode_preds(preds), batch)

        return total_loss

    def on_test_epoch_start(self):
        super().on_test_start()
        self.preds = {}

    def on_test_epoch_end(self):
        # Log metrics
        self.log_metrics("test")
        self._log_char_accuracy("test")
        self._log_length_accuracy("test")
        self._log_char_samples("test")

        # Reset metrics
        self._reset_metrics()

        # Save preds to file (JSON)
        results_path = os.path.join(self.trainer.default_root_dir, f"results.json")  # TODO Make it customizable
        results_dict = {"tasks": {}}
        for task in self.tasks.keys():
            results_dict["tasks"][task] = {"preds": [], "trues": [], "tokens": []}
            for batch_idx in sorted(self.preds.keys()):
                batch_preds, batch_refs = self.preds[batch_idx]
                for pred, ref_labels, ref_tokens in zip(
                        batch_preds[task], batch_refs["raw_tasks"][task], batch_refs["raw_words"]
                ):
                    results_dict["tasks"][task]["preds"].extend(pred)
                    results_dict["tasks"][task]["trues"].extend(ref_labels)
                    results_dict["tasks"][task]["tokens"].extend(ref_tokens)
        os.makedirs(self.trainer.default_root_dir, exist_ok=True)
        with open(results_path, "w") as f:
            json.dump(results_dict, f)

        super().on_test_epoch_end()

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        # inputs, target_tasks = batch
        inputs = {
            "word_ids": batch["word_ids"],
            "word_lengths": batch["word_lengths"],
            "char_ids": batch["char_ids"],
            "char_lengths": batch["char_lengths"],
            "raw_words": batch["raw_words"],  # needed by the ByT5 embedding
        }
        target_tasks = list(batch["tasks_encoded"].keys())  # Names of the tasks to predict

        # eval is already set during predict; inference_mode drops the autograd
        # graph for the autoregressive (lemma) decoder loop
        with torch.inference_mode():
            preds = self.model.predict(inputs, target_tasks, return_probs=False, use_lm=False)
        return preds

    # --- opt-in CPU inference levers ---------------------------------------

    def enable_cache(self, maxsize=100000):
        """Enable the char-embedding cache on the inner model (see RNNEmbedding)."""
        self.model.enable_cache(maxsize)

    def disable_cache(self):
        self.model.disable_cache()

    def quantize(self):
        """In-place INT8 dynamic quantization of the inner model's RNN/Linear
        layers for faster CPU inference. Call after loading, before predicting."""
        quantize_dynamic(self.model, inplace=True)
        return self

    def setup(self, stage=None):
        # warm start from `init_from` once, at the beginning of a fresh fit (never when resuming
        # from a checkpoint, and never in load_from_checkpoint, which does not call setup)
        if (stage == "fit" and self.init_from and not self._init_from_done
                and getattr(self.trainer, "ckpt_path", None) is None):
            if self.init_from_mode == "transfer":
                self.init_from_pretrained(self.init_from, exclude=self.init_from_exclude)
            else:
                ckpt = torch.load(self.init_from, map_location="cpu", weights_only=False)
                try:  # same architecture and vocabulary (e.g. silver -> gold): exact load
                    self.load_state_dict(ckpt["state_dict"], strict=True)
                except RuntimeError as e:
                    raise RuntimeError(
                        f"init_from={self.init_from!r} does not match this model (different architecture or "
                        f"label vocabulary). Set init_from_mode: transfer for a vocabulary-aware transfer. {e}") from e
            self._init_from_done = True

    def init_from_pretrained(self, ckpt_path, exclude=[]):
        """Warm-start this (freshly built) model from a pretrained papie
        checkpoint, transferring weights block-/label-by-label so the two may
        have different vocabularies or task sets. See
        ``PIEModel.load_state_dict_from_pretrained``."""
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        # strip the LightningModule's "model." prefix to get inner PIEModel keys
        inner = OrderedDict(
            (k[len("model."):], v) for k, v in ckpt['state_dict'].items()
            if k.startswith("model."))
        mle_pre = ckpt['hyper_parameters']['multilabelencoder']
        if not isinstance(mle_pre, MultiLabelEncoder):
            mle_pre = MultiLabelEncoder.from_dict(mle_pre)
        self.model.load_state_dict_from_pretrained(mle_pre, inner, exclude=exclude)
        return self


PieThunder = PaPie   # pre-rename name, kept so old configs/checkpoints that name it still resolve
