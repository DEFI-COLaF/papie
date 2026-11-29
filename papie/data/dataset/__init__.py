from .dataset_base import PieDataset
from .dataset_tsv import PieDatasetFromTSV, TSVReader

ext_to_reader_class = {
    ".tsv": TSVReader
}

ext_to_dataset_class = {
    ".tsv": PieDatasetFromTSV
}
