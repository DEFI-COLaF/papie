from abc import ABC, abstractmethod

from torch.utils.data import Dataset


class Reader(ABC):
    def __init__(
            self,
            path,
            tasks,
            encoding="utf-8",
            max_sents=None
    ):
        self.path = path
        self.encoding = encoding

        self.tasks = tasks
        self.doc_columns = self._set_doc_tasks()
        self.check_tasks()

        self.max_sents = max_sents

    @abstractmethod
    def _set_doc_tasks(self):
        raise NotImplementedError

    def check_tasks(self):
        missing_tasks = set(self.tasks) - set(self.doc_columns)
        if missing_tasks:
            raise ValueError(f"The following tasks were not found in the document: {sorted(missing_tasks)}")


class PieDataset(Reader, Dataset):  # FIXME PieDataset(ABC, Reader, Dataset) leads to error

    def __init__(
            self,
            path,
            tasks,
            label_encoder,
            max_sents=None,
            max_sent_len=None,
            encoding="utf-8"
    ):
        Dataset.__init__(self)
        Reader.__init__(self, path, tasks, encoding=encoding, max_sents=max_sents)
        self.path = path
        self.encoding = encoding

        self.tasks = tasks
        self.doc_columns = self._set_doc_tasks()
        self.check_tasks()

        self.label_encoder = label_encoder

        self.max_sent_len = max_sent_len  # TODO Move to Reader

    # @abstractmethod
    def __len__(self):
        raise NotImplementedError

    # @abstractmethod
    def __getitem__(self, index: int):
        sample_dict = {
            "word_ids": None,
            "word_lengths": None,
            "char_ids": None,
            "char_lengths": None,
            "tasks": None
        }
        return sample_dict
