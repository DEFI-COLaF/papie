import json
import os
from copy import deepcopy

import lightning as L
from torchmetrics.classification import Accuracy

import torch
import torch.nn.functional as F
from torch import nn
import pytorch_optimizer

from piethunder.data.label_encoder import MultiLabelEncoder
from piethunder.utils.constants import UNK
from piethunder.utils import torch_utils
from piethunder.utils.task import Task
from piethunder.layers import embedding
from piethunder.layers.encoder import RNNEncoder
from piethunder.layers.decoders import LinearDecoder, AttentionalDecoder
from piethunder import metrics
from piethunder.taskscheduler import TaskScheduler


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
            dropout=0.0
    ):
        super().__init__()

        self.label_encoder = label_encoder
        self.tasks = tasks
        self.include_lm = include_lm

        self.dropout = dropout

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

        self.cemb = embedding.RNNEmbedding(
            num_embeddings=len(label_encoder.char),
            embedding_dim=cemb_dim,
            padding_idx=label_encoder.char.get_pad(),
            dropout=self.dropout,
            num_layers=cemb_layers,
            cell=rnn_cell
        )
        self.embedding = embedding.PIEEmbedding(self.wemb, self.cemb)

        # Sentence-level RNN
        self.encoder = RNNEncoder(
            in_size=self.embedding.embedding_dim,
            hidden_size=sent_hidden_size,
            num_layers=sent_layers,
            dropout=self.dropout,
            cell=rnn_cell
        )

        # Decoders
        decoders = {}
        for tname, task in self.tasks.items():

            if task['level'].lower() == 'char':
                if task['decoder'].lower() == 'attentional':
                    context_dim = 0
                    if task['context'].lower() == 'sentence':
                        context_dim = sent_hidden_size * 2  # bidirectional encoder
                    elif task['context'].lower() == 'word':
                        context_dim = wemb_dim
                    elif task['context'].lower() == 'both':
                        context_dim = sent_hidden_size * 2 + wemb_dim
                    decoder = AttentionalDecoder(
                        label_encoder.tasks[tname], cemb_dim,
                        self.cemb.embedding_dim, context_dim=context_dim,
                        num_layers=cemb_layers, cell=rnn_cell, dropout=self.dropout)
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
                    decoder = LinearDecoder(
                        label_encoder.tasks[tname],
                        sent_hidden_size * 2
                    )
                # crf
                elif task['decoder'].lower() == 'crf':
                    raise NotImplementedError(f"No CRFDecoder for token-level tasks yet")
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

    def forward(self, inputs, target_tasks, use_lm=False):
        word = inputs["word_ids"]
        wlen = inputs["word_lengths"]
        char = inputs["char_ids"]
        clen = inputs["char_lengths"]

        logits = {}

        # Embedding
        emb, (wemb, cemb, cemb_outs) = self.embedding(word, wlen, char, clen)

        # Encoder
        emb = F.dropout(emb, p=self.dropout, training=self.training)
        enc_outs = self.encoder(emb, wlen)

        # Decoder
        for task in target_tasks:
            outs = enc_outs[self.tasks[task]['layer']]
            # outs = F.dropout(outs, p=0, training=self.training)
            decoder = self.decoders[task]
            if self.tasks[task]['level'].lower() == 'char':
                # Teacher-forced logits for the attentional (lemma) decoder.
                # Needs the gold target char sequence, hence the full batch.
                if isinstance(decoder, AttentionalDecoder):
                    target = inputs["tasks_encoded"][task]
                    length = inputs["tasks_lengths"][task]
                    cemb_outs_d = F.dropout(
                        cemb_outs, p=self.dropout, training=self.training)
                    context = get_context(
                        outs, wemb, wlen, self.tasks[task]['context'])
                    logits[task] = decoder(
                        target, length, cemb_outs_d, clen, context=context)
                else:
                    raise NotImplementedError
            else:  # "token"
                if isinstance(decoder, LinearDecoder):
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

        # Are there any char-level tasks to decode autoregressively?
        char_tasks = [t for t in target_tasks
                      if self.label_encoder.tasks[t].level.lower() == 'char']
        token_tasks = [t for t in target_tasks if t not in char_tasks]

        preds, probs = {}, {}

        if char_tasks:
            emb, (wemb, cemb, cemb_outs) = self.embedding(word, wlen, char, clen)
            enc_outs = self.encoder(emb, wlen)
            for task in char_tasks:
                decoder = self.decoders[task]
                outs = enc_outs[self.tasks[task]['layer']]
                context = get_context(outs, wemb, wlen, self.tasks[task]['context'])
                hyps, prob = decoder.predict_max(cemb_outs, clen, context=context)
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
                if isinstance(decoder, AttentionalDecoder):
                    # logits: (seq_len x batch_words x vocab); forward dropped <bos>
                    scores, ids = torch.max(F.softmax(logits, dim=-1), dim=-1)
                    scores, ids = scores.transpose(0, 1), ids.transpose(0, 1)
                    lengths = inputs.get("tasks_lengths", {}).get(task)
                    le = self.label_encoder.tasks[task]
                    hyps, prob = [], []
                    for i in range(ids.size(0)):
                        seq = ids[i]
                        if lengths is not None:
                            seq = seq[:max(int(lengths[i]) - 1, 0)]
                        seq = seq.tolist()
                        hyps.append(le.inverse_transform(seq) if decode else seq)
                        prob.append(scores[i].tolist())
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
                if isinstance(decoder, AttentionalDecoder):
                    le = self.label_encoder.tasks[task]
                    decoded_preds[task] = [''.join(le.inverse_transform(seq))
                                           for seq in preds]
                else:
                    raise NotImplementedError

        return decoded_preds


class PieThunder(L.LightningModule):
    def __init__(
            self,
            multilabelencoder: MultiLabelEncoder,
            tasks_dict: dict[str, Task],
            include_lm: bool,
            model_config: dict,
            task_scheduler_config: dict,
            optimizer_config: dict,
            lr_scheduler_config: dict
    ):
        super().__init__()
        self.multilabelencoder = multilabelencoder
        self.tasks = tasks_dict
        self.include_lm = include_lm

        self.model = PIEModel(
            label_encoder=multilabelencoder,
            tasks=self.tasks,
            include_lm=include_lm,
            **model_config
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
        self.accuracy_known = {}
        self.accuracy_unk = {}
        self.accuracy_amb = {}
        self.accuracy_unk_targets = {}

        self._configure_metrics()

        # Save hyperparameters
        self.save_hyperparameters()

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

        self.metrics = {
            "accuracy": {
                "all": self.accuracy_all,
                "known": self.accuracy_known,
                "unknown": self.accuracy_unk,
                "ambiguous": self.accuracy_amb,
                "unknown_targets": self.accuracy_unk_targets
            }
        }

    def _reset_metrics(self):
        for metric_name, metric_dict in self.metrics.items():
            for subset_name, subset_dict in metric_dict.items():
                for task_name, task_metric in subset_dict.items():
                    task_metric.reset()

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
        optimizer = optimizer_class(self.parameters(), **optimizer_config_copy)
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
                if isinstance(decoder, AttentionalDecoder):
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
        self.log(f"{prefix}_loss_total", total_loss, batch_size=batch_size, **log_kwargs)
        for task, loss in tasks_losses.items():
            self.log(f"{prefix}_loss_{task}", loss, batch_size=batch_size, **log_kwargs)

    def log_metrics(self, prefix, on_step=False, on_epoch=True, **log_kwargs):
        metrics_dict = {}
        for metric_name, metric_dict in self.metrics.items():
            for subset_name, subset_dict in metric_dict.items():
                for task_name, task_metric in subset_dict.items():
                    score = task_metric.compute()
                    metric_full_name = f"{prefix}_{task_name}_{metric_name}_{subset_name}"
                    metrics_dict[metric_full_name] = score
        log_kwargs = {"on_step": on_step, "on_epoch": on_epoch, **log_kwargs}
        self.log_dict(metrics_dict, **log_kwargs)

    def training_step(self, batch, batch_idx):
        target_tasks = list(batch["tasks_encoded"])  # Names of the tasks to predict

        # Pass through the model (full batch: char-level decoders need the gold
        # target sequences for teacher forcing)
        logits = self.model(batch, target_tasks)

        # Compute loss
        total_loss, tasks_losses = self.compute_loss(batch, logits, target_tasks)

        # Log loss
        self.log_loss(total_loss, tasks_losses, "train", len(batch["word_lengths"]))

        return total_loss

    def validation_step(self, batch, batch_idx):
        target_tasks = list(batch["tasks_encoded"].keys())  # Names of the tasks to predict

        # Pass through the model
        logits = self.model(batch, target_tasks, use_lm=True)

        # Compute loss
        total_loss, tasks_losses = self.compute_loss(batch, logits, target_tasks)
        self.losses = tasks_losses

        # Log loss
        self.log_loss(total_loss, tasks_losses, "val", len(batch["word_lengths"]))

        # Compute metrics
        preds = self.model.logits_to_preds(batch, logits, return_probs=False, decode=False)
        self.compute_metrics(batch, preds)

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

        # Reset metrics
        self._reset_metrics()

        super().on_validation_epoch_end()

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        target_tasks = list(batch["tasks_encoded"].keys())  # Names of the tasks to predict

        # Pass through the model
        logits = self.model(batch, target_tasks, use_lm=False)

        # Compute loss
        total_loss, tasks_losses = self.compute_loss(batch, logits, target_tasks, skip_lm=True)

        # Log loss
        self.log_loss(total_loss, tasks_losses, "test", len(batch["word_lengths"]))

        # Compute metrics
        preds = self.model.logits_to_preds(batch, logits, return_probs=False, decode=False)
        self.compute_metrics(batch, deepcopy(preds))

        # Decode predictions
        self.preds[batch_idx] = (self.model.decode_preds(preds), batch)

        return total_loss

    def on_test_epoch_start(self):
        super().on_test_start()
        self.preds = {}

    def on_test_epoch_end(self):
        # Log metrics
        self.log_metrics("test")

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
        with open(results_path, "w") as f:
            json.dump(results_dict, f)

        super().on_test_epoch_end()

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        # inputs, target_tasks = batch
        inputs = {
            "word_ids": batch["word_ids"],
            "word_lengths": batch["word_lengths"],
            "char_ids": batch["char_ids"],
            "char_lengths": batch["char_lengths"]
        }
        target_tasks = list(batch["tasks_encoded"].keys())  # Names of the tasks to predict

        preds = self.model.predict(inputs, target_tasks, return_probs=False, use_lm=False)
        return preds
