import os
from abc import ABC, abstractmethod

import lightning as L
from torch.utils.data import Dataset, DataLoader

from . import ext_to_dataset_class


class Reader(ABC):
    def __init__(
            self,
            path,
            tasks,
            encoding="utf-8"
    ):
        self.path = path
        self.encoding = encoding

        self.tasks = tasks
        self.doc_columns = self._set_doc_tasks()
        self.check_tasks()

    @abstractmethod
    def _set_doc_tasks(self):
        raise NotImplementedError

    def check_tasks(self):
        missing_tasks = set(self.tasks) - set(self.doc_columns)
        if missing_tasks:
            raise ValueError(f"The following tasks were not found in the document: {sorted(missing_tasks)}")


class PieDataset(Dataset, ABC, Reader):

    def __init__(
            self,
            path,
            tasks,
            label_encoder,
            max_sents=None,
            max_sent_len=None,
            encoding="utf-8"
    ):
        self.path = path
        self.encoding = encoding

        self.tasks = tasks
        self.doc_columns = self._set_doc_tasks()
        self.check_tasks()

        self.word_encoder = label_encoder.word
        self.char_encoder = label_encoder.char

        self.tasks_encoders = {}
        for task in self.tasks:
            self.tasks_encoders[task] = label_encoder.tasks[task]

        self.max_sents = max_sents
        self.max_sent_len = max_sent_len

    @abstractmethod
    def __len__(self):
        raise NotImplementedError

    @abstractmethod
    def __getitem__(self, index: int):
        sample_dict = {
            "word_ids": None,
            "word_lengths": None,
            "char_ids": None,
            "char_lengths": None,
            "tasks": None
        }
        return sample_dict


class PieDataModule(L.LightningDataModule):
    def __init__(
            self,
            path_train,
            path_val,
            path_test,
            tasks: list,
            dataset_options_base,
            dataset_options_format,
            dataloader_hparams
    ):
        super().__init__()
        self.path_train = path_train
        self.path_val = path_val
        self.path_test = path_test

        self.tasks = tasks
        self.dataset_options_base = dataset_options_base
        self.dataset_options_format = dataset_options_format
        self.dataloader_hparams = dataloader_hparams

    def prepare_data(self):
        pass  # TODO Build label_encoder here ??

    def setup(self, stage: str):
        # TODO Load label_encoder

        if stage == "fit":
            # Get dataset class for training and validation sets
            # Training dataset
            train_ext = os.path.splitext(self.path_train)[1]
            cls_dataset_train = ext_to_dataset_class[train_ext]
            self.dataset_train = cls_dataset_train(
                self.path_train,
                self.tasks,
                label_encoder=None,  # TODO
                **self.dataset_options_base,
                **self.dataset_options_format["train"]
            )

            # Validation dataset
            val_ext = os.path.splitext(self.path_val)[1]
            cls_dataset_val = ext_to_dataset_class[val_ext]
            self.dataset_val = cls_dataset_val(
                self.path_val,
                self.tasks,
                label_encoder=None,  # TODO
                **self.dataset_options_base,
                **self.dataset_options_format["val"]
            )

        elif stage == "predict":
            # Get test dataset
            test_ext = os.path.splitext(self.path_test)[1]
            cls_dataset_test = ext_to_dataset_class[test_ext]
            self.dataset_test = cls_dataset_test(
                self.path_test,
                self.tasks,
                label_encoder=None,  # TODO
                **self.dataset_options_base,
                **self.dataset_options_format["test"]
            )

    def train_dataloader(self):
        return DataLoader(self.dataset_train, **self.dataloader_hparams["train"])

    def val_dataloader(self):
        return DataLoader(self.dataset_val, **self.dataloader_hparams["val"])

    def predict_dataloader(self):
        return DataLoader(self.dataset_test, **self.dataloader_hparams["test"])

