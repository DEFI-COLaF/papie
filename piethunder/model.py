import lightning as L
import torch
import torch.nn.functional as F
from torch import nn

from piethunder.utils.constants import UNK
from piethunder.utils import torch_utils
from piethunder.layers import embedding
from piethunder.layers.encoder import RNNEncoder
from piethunder.layers.decoders import LinearDecoder
from piethunder.layers import initialization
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
            initialization.init_embeddings(self.wemb)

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

    def forward(self, inputs, *target_tasks, use_lm=False):
        ((word, wlen), (char, clen)), tasks = inputs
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
                lm_inputs = F.dropout(lm_inputs, p=0, training=self.training)
                fwd, bwd = lm_inputs.chunk(2, dim=2)
                # forward logits
                logits['lm_fwd'] = self.lm_fwd_decoder(torch_utils.pad(fwd[:-1], pos='pre'))
                # backward logits
                logits['lm_bwd'] = self.lm_bwd_decoder(torch_utils.pad(bwd[1:], pos='post'))

        return logits

    def predict(self, inputs, *target_tasks, return_probs=False, use_lm=False):
        """
        inp : (word, wlen), (char, clen)
        tasks : list of str, target tasks
        """
        tasks = set(self.tasks if not len(target_tasks) else target_tasks)
        ((word, wlen), (char, clen)) = inputs
        preds, probs = {}, {}

        # Embedding
        emb, _ = self.embedding(word, wlen, char, clen)

        # Encoder
        enc_outs = self.encoder(emb, wlen)

        # Decoders
        for task in target_tasks:
            decoder = self.decoders[task]
            outs = enc_outs[self.tasks[task]['layer']]

            if self.label_encoder.tasks[task].level.lower() == 'char':
                raise NotImplementedError
            else:  # "token"
                if isinstance(decoder, LinearDecoder):
                    hyps, prob = decoder.predict(outs, wlen)
                else:
                    raise NotImplementedError
                # elif isinstance(decoder, CRFDecoder):
                #     hyps, prob = decoder.predict(outs, wlen)

            preds[task] = hyps
            probs[task] = prob

        if use_lm is True:
            if len(emb) > 1:  # can't compute loss for 1-length batches # TODO What if this happens during evaluation ?
                # always at first layer
                lm_inputs = enc_outs[0]
                fwd, bwd = lm_inputs.chunk(2, dim=2)
                # forward logits
                hyps, prob = self.lm_fwd_decoder.predict(torch_utils.pad(fwd[:-1], pos='pre'), wlen)
                preds["lm_fwd"] = hyps
                probs["lm_fwd"] = prob
                # backward logits
                hyps, prob = self.lm_fwd_decoder.predict(torch_utils.pad(bwd[1:], pos='post'), wlen)
                preds["lm_bwd"] = hyps
                probs["lm_bwd"] = prob


class PieThunder(L.LightningModule):
    def __init__(
            self,
            label_encoder,
            tasks: dict,  # {task['name']: task for task in tasks}
            include_lm: bool,
            model_config,
            task_scheduler_config
    ):
        super().__init__()
        self.label_encoder = label_encoder
        self.tasks = tasks
        self.include_lm = include_lm

        self.model = PIEModel(
            label_encoder=label_encoder,
            tasks=tasks,
            **model_config
        )

        self.task_scheduler = TaskScheduler(list(self.tasks), self.include_lm, **task_scheduler_config)
        # Optimizer and LR scheduler should be set automatically via the passed config

    def compute_loss(self, batch, logits_dict, target_tasks):
        # Compute loss for each task
        tasks_losses = {}
        for task in target_tasks:
            decoder = self.decoders[task]
            target = batch[2][0]  # TODO Improve/Change with dataloader
            if self.tasks[task]['level'].lower() == 'char':
                raise NotImplementedError
            else:  # "token"
                if isinstance(decoder, LinearDecoder):
                    tasks_losses[task] = decoder.loss(logits_dict[task], target)

        if self.include_lm:
            target_words = batch[0][0]  # TODO Improve/Change with dataloader
            # Mark word targets with indexes to ignore (PAD and UNK)
            index_pad = self.label_encoder.word.get_pad()
            index_unk = self.label_encoder.word.table[UNK]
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

    def training_step(self, batch, batch_idx):
        inputs, target_tasks = batch

        # Pass through the model
        logits = self.model(inputs, *target_tasks)

        # Compute loss
        total_loss, tasks_losses = self.compute_loss(batch, logits, target_tasks)

        # TODO Log loss

        return total_loss

    def validation_step(self, batch, batch_idx):
        inputs, target_tasks = batch

        # Pass through the model
        logits = self.model(inputs, *target_tasks)

        # Compute loss
        total_loss, tasks_losses = self.compute_loss(batch, logits, target_tasks)

        # TODO Compute and log metrics

        return total_loss

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        inputs, target_tasks = batch
        preds = self.model.predict(inputs, target_tasks, return_probs=False, use_lm=False)
        return preds


