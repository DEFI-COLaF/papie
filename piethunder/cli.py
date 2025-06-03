from typing import List

from lightning.pytorch.cli import LightningCLI, LightningArgumentParser, ArgsType

from piethunder.utils.task import Task
from piethunder.model import PieThunder
from piethunder.data.dataset.datamodule import PieDataModule



class PieCLI(LightningCLI):

    def add_arguments_to_parser(self, parser):
        # Add argument for tasks
        parser.add_argument("--tasks", type=List[Task])

        # Link arguments to data module
        parser.link_arguments("tasks", "data.tasks", apply_on="parse")

        # Link arguments to model
        parser.link_arguments("data.tasks_dict", "model.tasks_dict", apply_on="instantiate")
        parser.link_arguments("data.multilabelencoder", "model.multilabelencoder", apply_on="instantiate")

    def parse_arguments(self, parser: LightningArgumentParser, args: ArgsType) -> None:
        super().parse_arguments(parser, args)
        # args = self.config
        if "test" in self.config:
            self.save_config_callback = None

    def _add_instantiators(self):
        # This is a (temporary ?) fix to save multilabelencoder in the model hyperparameters logs (https://github.com/Lightning-AI/pytorch-lightning/issues/20311)
        pass


def cli_main():
    PieCLI(PieThunder, PieDataModule)


if __name__ == "__main__":
    cli_main()
