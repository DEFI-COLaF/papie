from typing import List

import torch
from lightning.pytorch.cli import LightningCLI, LightningArgumentParser, ArgsType

from piethunder.utils.task import Task
from piethunder.model import PieThunder
from piethunder.data.dataset.datamodule import PieDataModule
from piethunder.data.label_encoder import MultiLabelEncoder, LabelEncoder

# torch>=2.6 defaults torch.load to weights_only=True, which refuses to unpickle
# the label encoder / Task objects stored in the checkpoint hyperparameters
# (so `validate`/`test`/`predict --ckpt_path` would fail). These are our own
# trusted classes; allow-list them so checkpoint reload works.
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([MultiLabelEncoder, LabelEncoder, Task])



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
    import sys
    torch.set_float32_matmul_precision("high")  # TF32 matmuls on Ampere+ (no-op on CPU)
    if len(sys.argv) > 1 and sys.argv[1] == "distill-embeddings":
        from piethunder.pretrain.distill import main
        return main(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] in ("export-model", "push-model"):
        from piethunder import hub
        return {"export-model": hub.export_main, "push-model": hub.push_main}[sys.argv[1]](sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] in ("fit-silver", "annotate"):
        from piethunder import silver
        return {"fit-silver": silver.fit_silver, "annotate": silver.annotate}[sys.argv[1]](sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "cpu-benchmark":
        from piethunder.benchmark import main
        return main(sys.argv[2:])
    PieCLI(PieThunder, PieDataModule)


if __name__ == "__main__":
    cli_main()
