"""Main script to run piethunder"""

import os

from lightning.pytorch.cli import LightningCLI

from piethunder.model import PieThunder
from piethunder.data.dataset.dataset_base import PieDataModule
from piethunder.data.dataset import ext_to_reader_class
from piethunder.data.label_encoder import MultiLabelEncoder


class PieCLI(LightningCLI):
    def before_instantiate_classes(self):
        # TODO Config checker (tasks and multilabelencoder)

        # Setup tasks args for model and data modules
        tasks_dict = self.config.tasks
        self.config.model.tasks = tasks_dict
        tasks_list = list(tasks_dict.keys())
        self.config.data.tasks = tasks_list

        # Get main task
        target_task = None
        if len(tasks_list) == 1:
            target_task = tasks_list[0]
        else:
            for task in tasks_dict:
                if task.is_target is True:
                    target_task = task.name
                    break
        assert target_task, "No target_task found (one task should be marked with 'is_target:true')"

        # Create label_encoders
        path_train = self.config.data.path_train
        train_ext = os.path.splitext(path_train)[1]
        reader = ext_to_reader_class(train_ext)(
            path_train,
            tasks_list,
            **self.config.data.reader_opts
        )
        label_encoder = MultiLabelEncoder.from_settings(
            **self.config.multilabelencoder,
            tasks=tasks_list
        )
        label_encoder.fit_reader(reader)

        # Pass label to the model/data configs
        self.config.model.label_encoder = label_encoder
        self.config.data.label_encoder = label_encoder

        # TODO Make reader_opts as kwargs



def cli_main():
    cli = PieCLI(PieThunder, PieDataModule)


if __name__ == "__main__":
    cli_main()
