import logging
import os
from typing import List, Optional

import lightning as L
from torch.utils.data import DataLoader

from piethunder.data.label_encoder import MultiLabelEncoder
from piethunder.utils.task import Task
from piethunder.utils.torch_utils import pad_batch
from . import ext_to_reader_class, ext_to_dataset_class

logger = logging.getLogger(__name__)


class PieDataModule(L.LightningDataModule):
    def __init__(
            self,
            path_train,
            path_val,
            path_test,
            tasks: List[Task],
            multilabelencoder: dict,
            dataset_params: dict,
            reader_params: dict,
            dataloader_hparams: dict,
            sampling: Optional[dict] = None,
            noise: Optional[dict] = None
    ):
        """``sampling``: up-sample sentences with rare labels in the training set (see
        ``piethunder.data.sampling``). ``noise``: input-noise strategies for the training set only
        (see ``piethunder.data.noise``). Both are top-level ``data`` keys so a small yaml can be layered
        on any config with ``-c``."""
        super().__init__()
        self.sampling = sampling
        self.noise = noise
        self.path_train = path_train
        self.path_val = path_val
        self.path_test = path_test

        self.tasks_dict = {t.name: t for t in tasks}
        self.tasks_names = list(self.tasks_dict.keys())

        self.multilabelencoder_opts = multilabelencoder
        self.dataset_params = dataset_params
        self.reader_params = reader_params
        self.dataloader_hparams = dataloader_hparams

        self.prepare_data()

    @staticmethod
    def get_subset_opts(opts, subset):
        subset_opts = {}
        for k, v in opts.items():
            if k in ["all", subset]:
                subset_opts.update(v)
        return subset_opts

    def prepare_data(self):
        # Instantiate MultiLabelEncoder
        mle_path = self.multilabelencoder_opts.get("path")
        if mle_path and os.path.exists(mle_path):
            assert mle_path.endswith(".json"),  \
                f"Path to MultiLabelEncoder should have the .json extension"
            if not os.path.exists(mle_path):
                raise FileNotFoundError(f"MultiLabelEncoder JSON file not found: {mle_path}")
            logger.info("Loading MultiLabelEncoder from JSON")
            self.multilabelencoder = MultiLabelEncoder.from_json(mle_path)
        elif list(self.multilabelencoder_opts) == ["path"] and not os.path.exists(mle_path):
            raise FileNotFoundError(f"MultiLabelEncoder JSON file not found: {mle_path}")
        else:
            if mle_path:
                del self.multilabelencoder_opts["path"]
            logger.info("Building MultiLabelEncoder")
            self.multilabelencoder = MultiLabelEncoder(
                tasks=list(self.tasks_dict.values()),
                **self.multilabelencoder_opts
            )

            # Create vocabularies from the training data
            train_ext = os.path.splitext(self.path_train)[1]
            reader = ext_to_reader_class[train_ext](
                self.path_train,
                self.tasks_names,
                **self.get_subset_opts(self.reader_params, "train")
            )
            self.multilabelencoder.fit_reader(reader)

            # Set known and ambiguous tokens
            self.multilabelencoder.set_known_and_ambiguous_tokens(reader)

        # Save MultiLabelEncoder to JSON
        if mle_path and not os.path.exists(mle_path):
            logger.info(f"Saving MultiLabelEncoder to file ({mle_path})")
            mle_dir = os.path.dirname(mle_path)
            if mle_dir:
                os.makedirs(mle_dir, exist_ok=True)
            self.multilabelencoder.save(mle_path)

    def setup(self, stage: str):
        if stage == "fit":
            # Get dataset class for training and validation sets
            # Training dataset
            train_ext = os.path.splitext(self.path_train)[1]
            cls_dataset_train = ext_to_dataset_class[train_ext]
            self.dataset_train = cls_dataset_train(
                self.path_train,
                self.tasks_names,
                label_encoder=self.multilabelencoder,
                **{**self.get_subset_opts(self.dataset_params, "train"),
                   **({"noise": self.noise} if self.noise else {})},
                **self.get_subset_opts(self.reader_params, "train")
            )

            # Validation dataset
            val_ext = os.path.splitext(self.path_val)[1]
            cls_dataset_val = ext_to_dataset_class[val_ext]
            self.dataset_val = cls_dataset_val(
                self.path_val,
                self.tasks_names,
                label_encoder=self.multilabelencoder,
                **self.get_subset_opts(self.dataset_params, "val"),
                **self.get_subset_opts(self.reader_params, "val")
            )

        elif stage == "test":
            # Get test dataset
            test_ext = os.path.splitext(self.path_test)[1]
            cls_dataset_test = ext_to_dataset_class[test_ext]
            self.dataset_test = cls_dataset_test(
                self.path_test,
                self.tasks_names,
                label_encoder=self.multilabelencoder,
                **self.get_subset_opts(self.dataset_params, "test"),
                **self.get_subset_opts(self.reader_params, "test")
            )

    def _train_sampler(self):
        from torch.utils.data import WeightedRandomSampler
        from piethunder.data import sampling as S
        cfg = dict(self.sampling)
        task = cfg.pop("task", "lemma")
        epoch_size = cfg.pop("epoch_size", None)
        labels = self.dataset_train.sentence_labels(task)
        weights = S.sentence_weights(labels, **{k: v for k, v in cfg.items()
                                                if k in ("method", "alpha", "reference_count", "rare_threshold", "boost",
                                                         "aggregate", "max_weight")})
        info = S.describe(labels, weights, cfg.get("rare_threshold", 5))
        logger.info("Rare-label sampling on '%s': %d of %d labels rare; rare-token share per epoch %.2f%% "
                    "(uniform: %.2f%%); weights in [%.2f, %.2f]", task, info["rare_labels"], info["labels"],
                    100 * info["rare_token_share_weighted"], 100 * info["rare_token_share_uniform"],
                    info["min_weight"], info["max_weight"])
        return WeightedRandomSampler(weights, num_samples=epoch_size or len(weights), replacement=True)

    def train_dataloader(self):
        opts = dict(self.get_subset_opts(self.dataloader_hparams, "train"))
        if self.sampling:
            opts.pop("shuffle", None)  # the sampler draws the order
            opts["sampler"] = self._train_sampler()
        return DataLoader(
            self.dataset_train,
            collate_fn=DataCollatorForPIE(self.multilabelencoder),
            **opts
        )

    def val_dataloader(self):
        return DataLoader(
            self.dataset_val,
            collate_fn=DataCollatorForPIE(self.multilabelencoder),
            **self.get_subset_opts(self.dataloader_hparams, "val")
        )

    def test_dataloader(self):
        return DataLoader(
            self.dataset_test,
            collate_fn=DataCollatorForPIE(self.multilabelencoder),
            **self.get_subset_opts(self.dataloader_hparams, "test")
        )


class DataCollatorForPIE:
    """
    Data collator for PieDataset inputs


    for input = {
        "raw_words": list sent_words,
        "word_ids": list word_ids,
        "word_lengths": int len(sent_words),
        "char_ids": list char_ids,
        "char_lengths": list char_lengths,
        "raw_tasks": dict {task: list sent_task_labels},
        "tasks_encoded": dict {task: list task_encoded}
    }
    returns:
    batch = {
        "raw_words": list [sent_1_words, sent_2_words, ...],
        "word_ids": padded tensor [word_ids_1, word_ids_2, ...],
        "word_lengths": tensor [len(sent_1_words),len(sent_2_words)],
        "char_ids": padded tensor [char_ids_1, char_ids_2, ...],
        "char_lengths": padded tensor [char_lengths_1, char_lengths_2, ...],
        "raw_tasks": dict {task: list [sent_1_task_labels, sent_2_task_labels, ...]},
        "tasks_encoded": dict {task: padded tensor [task_encoded_1, tasks_encoded_2, ...]
    }
    """

    def __init__(self, label_encoder: MultiLabelEncoder):
        self.label_encoder = label_encoder

    def __call__(self, samples):
        batch = {}

        # Batch key 'raw_words'
        batch["raw_words"] = [s["raw_words"] for s in samples]

        # Batch key 'raw_tasks'
        tasks = list(samples[0]["raw_tasks"])
        batch["raw_tasks"] = {
            task: [s["raw_tasks"][task] for s in samples]
            for task in tasks
        }

        # Batch keys 'word_ids' and 'word_lengths'
        batch["word_ids"], batch["word_lengths"] = pad_batch(
            [s["word_ids"] for s in samples],
            self.label_encoder.word.get_pad(),
            return_lengths=True
        )

        # Batch key 'char_ids' and 'char_lengths'
        # Pack char IDs without sentence info (only group by words)
        char_ids = [word_chars for s in samples for word_chars in s["char_ids"]]
        batch["char_ids"], batch["char_lengths"] = pad_batch(
            char_ids,
            self.label_encoder.char.get_pad(),
            return_lengths=True
        )

        # Batch key 'tasks_encoded'
        batch["tasks_encoded"] = {}
        batch["tasks_lengths"] = {}
        for task in tasks:
            task_encoder = self.label_encoder.tasks[task]
            if task_encoder.level == "char":
                task_ids = [word_labels for s in samples for word_labels in s["tasks_encoded"][task]]
            else:
                task_ids = [s["tasks_encoded"][task] for s in samples]
            batch["tasks_encoded"][task], batch["tasks_lengths"][task] = pad_batch(
                task_ids,
                task_encoder.get_pad(),
                return_lengths=True
            )

        return batch
