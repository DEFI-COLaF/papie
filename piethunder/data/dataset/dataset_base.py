from abc import ABC, abstractmethod

from torch.utils.data import Dataset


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
        Reader.__init__(self, path, tasks, encoding=encoding)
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
