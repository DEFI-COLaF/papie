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
from piethunder.layers.decoders import LinearDecoder
from piethunder import metrics
from piethunder.taskscheduler import TaskScheduler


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

        # Define all layers

        # Embedding layers
        self.wemb = None
        if wemb_dim > 0:
            self.wemb = embedding.WordEmbedding(
                num_embeddings=len(label_encoder.word),
                embedding_dim=wemb_dim,
                label_encoder=label_encoder.word,
                dropout=dropout
            )

        self.cemb = embedding.RNNEmbedding(
            num_embeddings=len(label_encoder.char),
            embedding_dim=cemb_dim,
            padding_idx=label_encoder.char.get_pad(),
            dropout=dropout,
            num_layers=cemb_layers,
            cell=rnn_cell
        )
        self.embedding = embedding.PIEEmbedding(self.wemb, self.cemb)

        # Sentence-level RNN
        self.encoder = RNNEncoder(
            in_size=self.embedding.embedding_dim,
            hidden_size=sent_hidden_size,
            num_layers=sent_layers,
            dropout=dropout,
            cell=rnn_cell
        )

        # Decoders
        decoders = {}
        for tname, task in self.tasks.items():

            if task['level'].lower() == 'char':
                raise NotImplementedError(f"char-level decoders not implemented yet")
                # if task['decoder'].lower() == 'linear':
                #     raise NotImplementedError(f"No LinearDecoder for char-level tasks yet")
                # elif task['decoder'].lower() == 'crf':
                #     raise NotImplementedError(f"No CRFDecoder for char-level tasks yet")
                # elif task['decoder'].lower() == 'attentional':
                #     raise NotImplementedError(f"No AttentionalDecoder for char-level tasks yet")
                # else:
                #     raise ValueError(
                #         "Unknown decoder type {} for char-level task: {}".format(
                #             task['decoder'], tname))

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
        # ((word, wlen), (char, clen)), tasks = inputs  # TODO Update with dataloader
        word = inputs["word_ids"]
        wlen = inputs["word_lengths"]
        char = inputs["char_ids"]
        clen = inputs["char_lengths"]

        logits = {}

        # Embedding
        emb, _ = self.embedding(word, wlen, char, clen)

        # Encoder
        emb = F.dropout(emb, p=self.dropout, training=self.training)
        enc_outs = self.encoder(emb, wlen)

        # Decoder
        for task in target_tasks:
            outs = enc_outs[self.tasks[task]['layer']]
            # outs = F.dropout(outs, p=0, training=self.training)
            decoder = self.decoders[task]
            if self.tasks[task]['level'].lower() == 'char':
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
                # lm_inputs = F.dropout(lm_inputs, p=0, training=self.training)
                fwd, bwd = lm_inputs.chunk(2, dim=2)
                # forward logits
                logits['lm_fwd'] = self.lm_fwd_decoder(torch_utils.pad(fwd[:-1], pos='pre'))
                # backward logits
                logits['lm_bwd'] = self.lm_bwd_decoder(torch_utils.pad(bwd[1:], pos='post'))

        return logits

    # def predict(self, inputs, *target_tasks, return_probs=False, use_lm=False):
    #     """
    #     inp : (word, wlen), (char, clen)
    #     tasks : list of str, target tasks
    #     """
    #     tasks = set(self.tasks if not len(target_tasks) else target_tasks)
    #     ((word, wlen), (char, clen)) = inputs
    #     preds, probs = {}, {}
    #
    #     # Embedding
    #     emb, _ = self.embedding(word, wlen, char, clen)
    #
    #     # Encoder
    #     enc_outs = self.encoder(emb, wlen)
    #
    #     # Decoders
    #     for task in target_tasks:
    #         decoder = self.decoders[task]
    #         outs = enc_outs[self.tasks[task]['layer']]
    #
    #         if self.label_encoder.tasks[task].level.lower() == 'char':
    #             raise NotImplementedError
    #         else:  # "token"
    #             if isinstance(decoder, LinearDecoder):
    #                 hyps, prob = decoder.predict(outs, wlen)
    #             else:
    #                 raise NotImplementedError
    #             # elif isinstance(decoder, CRFDecoder):
    #             #     hyps, prob = decoder.predict(outs, wlen)
    #
    #         preds[task] = hyps
    #         probs[task] = prob
    #
    #     if use_lm is True:
    #         if len(emb) > 1:  # can't compute loss for 1-length batches # TODO What if this happens during evaluation ?
    #             # always at first layer
    #             lm_inputs = enc_outs[0]
    #             fwd, bwd = lm_inputs.chunk(2, dim=2)
    #             # forward logits
    #             hyps, prob = self.lm_fwd_decoder.predict(torch_utils.pad(fwd[:-1], pos='pre'), wlen)
    #             preds["lm_fwd"] = hyps
    #             probs["lm_fwd"] = prob
    #             # backward logits
    #             hyps, prob = self.lm_fwd_decoder.predict(torch_utils.pad(bwd[1:], pos='post'), wlen)
    #             preds["lm_bwd"] = hyps
    #             probs["lm_bwd"] = prob
    #
    #     if return_probs:
    #         return preds, probs
    #     else:
    #         return preds

    def predict(self, inputs, target_tasks, return_probs=False, use_lm=False):
        """
        inputs : TODO (DataLoader batch)
        tasks : list of str, tasks to predict
        """
        logits = self(inputs, target_tasks, use_lm)
        return self.logits_to_preds(inputs, logits, return_probs)

    def logits_to_preds(self, inputs, task_to_logits, return_probs=False):
        preds = {}
        probs = {}

        # ((word, wlen), (char, clen)) = inputs  # TODO Update with dataloader
        word = inputs["word_ids"]
        wlen = inputs["word_lengths"]
        # char = inputs["char_ids"]
        # clen = inputs["char_lengths"]

        for task, logits in task_to_logits.items():
            decoder = self.decoders[task]
            if self.label_encoder.tasks[task].level.lower() == 'char':
                raise NotImplementedError
            else:  # "token"
                if isinstance(decoder, LinearDecoder):
                    hyps, prob = decoder.logits_to_preds(logits, wlen)
                else:
                    raise NotImplementedError
            preds[task] = hyps
            probs[task] = prob

        if return_probs:
            return preds, probs
        else:
            return preds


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
        self.task_scheduler_monitor = task_scheduler_config.pop("monitor")
        self.task_scheduler = TaskScheduler(list(self.tasks.values()), self.include_lm, **task_scheduler_config)
        self.optimizer_config = optimizer_config
        self.lr_scheduler_config = lr_scheduler_config

        # Setup evaluation metrics
        # self.known_tokens = known_tokens  # TODO Retrieve them from the multilabelencoder
        # self.ambiguous_tokens = ambiguous_tokens
        # self.known_targets = known_targets

        self.accuracy_all = {}
        self.accuracy_known = {}
        self.accuracy_unk = {}
        self.accuracy_amb = {}
        self.accuracy_unk_targets = {}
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
                "unknown_targets": self.accuracy_unk_targets
            }
        }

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

    def compute_loss(self, batch, logits_dict, target_tasks):
        # Compute loss for each task
        tasks_losses = {}
        for task in target_tasks:
            decoder = self.decoders[task]
            # target = batch[2][0]  # TODO Improve/Change with dataloader
            target = batch["tasks_encoded"][task]
            if self.tasks[task]['level'].lower() == 'char':
                raise NotImplementedError
            else:  # "token"
                if isinstance(decoder, LinearDecoder):
                    tasks_losses[task] = decoder.loss(logits_dict[task], target)

        if self.include_lm:
            # target_words = batch[0][0]  # TODO Improve/Change with dataloader
            target_words = batch["raw_words"]
            # Mark word targets with indexes to ignore (PAD and UNK)
            index_pad = self.multilabelencoder.word.get_pad()
            index_unk = self.multilabelencoder.word.table[UNK]
            ignore_indexes = torch.tensor([index_pad, index_unk]).to(target_words.device)
            target_words = torch.where(
                torch.isin(target_words, ignore_indexes),
                self.lm_fwd_decoder.loss_ignore_index,  # -100
                target_words
            )
            for lm_dir, lm_decoder in zip(
                    ["lm_fwd", "lm_bwd"],
                    [self.lm_fwd_decoder, self.lm_bwd_decoder]
            ):
                tasks_losses[lm_dir] = lm_decoder.loss(logits_dict[lm_dir], target_words)

        # Compute total loss as sum of weighted task losses
        task_weights = self.task_scheduler.get_weights()
        total_loss = sum([task_weights.get(task, 1) * loss for task, loss in tasks_losses.items()])

        return total_loss, tasks_losses

    def compute_metrics(self, inputs, logits_dict):
        preds = self.model.logits_to_preds(inputs, logits_dict, return_probs=False)

        # Flatten all tokens of all input lines
        tokens = [w for seq in inputs["raw_words"] for w in seq]

        # Get true values and flatten token-level predictions
        trues = {}
        for task in preds.keys():
            if task in ["lm_fwd", "lm_bwd"]:
                le = self.multilabelencoder.word
                # Flatten targets + Filter out sentences with only 1 word
                trues[task] = [w for seq in inputs["raw_words"] for w in seq
                               if len(seq) > 1]
            else:
                le = self.multilabelencoder.tasks[task]
                # Flatten targets
                trues[task] = [label for seq in inputs["raw_tasks"] for label in seq[task]]
            # Run preprocessing functions
            trues[task] = le.preprocess(trues[task])
            # Flatten predictions
            if le.level == "token":
                preds[task] = [pred for seq in preds[task] for pred in seq]

            # Compute accuracy on each split all/known/unk/amb/unk_trg
            # all
            self.accuracy_all[task](preds[task], trues[task])
            # subsets
            if task in self.accuracy_unk:
                # Split preds and trues into known/unk/amb/unk_trg
                known_targets = self.multilabelencoder.known_targets.get(task, None)
                # known_targets = self.known_targets if task['level'].lower() == 'char' else None
                subsets = metrics.split_known_unk_amb(
                    preds[task], trues[task], tokens,
                    self.multilabelencoder.known_tokens,
                    self.multilabelencoder.ambiguous_tokens,
                    known_targets
                )
                if known_targets:
                    subset_known, subset_unk, subset_amb, subset_unk_trg = subsets
                else:
                    subset_known, subset_unk, subset_amb = subsets
                # Compute known accuracy
                self.accuracy_known[task](*subset_known)
                # Compute unk accuracy
                self.accuracy_unk[task](*subset_unk)
                # Compute amb accuracy
                self.accuracy_amb[task](*subset_amb)
                if known_targets:
                    self.accuracy_unk_targets[task](*subset_unk_trg)

    def log_loss(self, total_loss, tasks_losses, prefix):
        self.log(f"{prefix}_loss_total", total_loss)
        for task, loss in tasks_losses.items():
            self.log(f"{prefix}_loss_{task}", loss)

    def log_metrics(self, prefix):
        metrics_dict = {}
        for metric_name, metric_dict in self.metrics.items():
            for subset_name, subset_dict in metric_dict.items():
                for task_name, task_metric in subset_dict.items():
                    metric_full_name = f"{prefix}_{task_name}_{metric_name}_{subset_name}"
                    metrics_dict[metric_full_name] = task_metric
        self.log_dict(metrics_dict)

    def training_step(self, batch, batch_idx):
        # inputs, target_tasks = batch
        inputs = {
            "word_ids": batch["word_ids"],
            "word_lengths": batch["word_lengths"],
            "char_ids": batch["char_ids"],
            "char_lengths": batch["char_lengths"]
        }
        target_tasks = list(batch["tasks_encoded"].keys())  # Names of the tasks to predict

        # Pass through the model
        logits = self.model(inputs, target_tasks)

        # Compute loss
        total_loss, tasks_losses = self.compute_loss(batch, logits, target_tasks)

        # Log loss
        self.log_loss(total_loss, tasks_losses, "train")

        return total_loss

    def validation_step(self, batch, batch_idx):
        # inputs, target_tasks = batch
        inputs = {
            "word_ids": batch["word_ids"],
            "word_lengths": batch["word_lengths"],
            "char_ids": batch["char_ids"],
            "char_lengths": batch["char_lengths"]
        }
        target_tasks = list(batch["tasks_encoded"].keys())  # Names of the tasks to predict

        # Pass through the model
        logits = self.model(inputs, target_tasks)

        # Compute loss
        total_loss, tasks_losses = self.compute_loss(batch, logits, target_tasks)

        # Log loss
        self.log_loss(total_loss, tasks_losses, "val")

        # Compute metrics
        self.compute_metrics(inputs, logits)

        # Log metrics
        self.log_metrics("val")

        return total_loss

    def on_validation_epoch_end(self):
        # Update task_scheduler
        metric_name, subset_name = self.task_scheduler_monitor.split("_")
        metric_dict = self.metrics[metric_name][subset_name]
        self.task_scheduler.step(scores=metric_dict)

        super().on_validation_epoch_end()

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
