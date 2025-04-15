"""Main script to run piethunder"""
from piethunder.cli import PieCLI
from piethunder.model import PieThunder
from piethunder.data.dataset.datamodule import PieDataModule


def cli_main():
    PieCLI(PieThunder, PieDataModule)


if __name__ == "__main__":
    cli_main()
