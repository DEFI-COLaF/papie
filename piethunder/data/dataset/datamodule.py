import os
from typing import List

import lightning as L
from torch.utils.data import DataLoader

from piethunder.data.label_encoder import MultiLabelEncoder
from piethunder.utils.task import Task
from . import ext_to_reader_class, ext_to_dataset_class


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
            dataloader_hparams: dict
    ):
        super().__init__()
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
        self.multilabelencoder.set_known_and_ambigous_tokens(reader)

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
                **self.get_subset_opts(self.dataset_params, "train"),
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

        elif stage == "predict":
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

    def train_dataloader(self):
        return DataLoader(
            self.dataset_train,
            **self.get_subset_opts(self.dataloader_hparams, "train")
        )

    def val_dataloader(self):
        return DataLoader(
            self.dataset_val,
            **self.get_subset_opts(self.dataloader_hparams, "val")
        )

    def predict_dataloader(self):
        return DataLoader(
            self.dataset_test,
            **self.get_subset_opts(self.dataloader_hparams, "test")
        )
