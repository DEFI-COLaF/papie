from collections import defaultdict

from piethunder.data.dataset.dataset_base import PieDataset, Reader


class TSVReader(Reader):
    def __init__(
            self,
            path,
            tasks,
            sep="\t",
            tasks_columns: dict = None,
            header=None,
            encoding="utf-8"
    ):
        self.sep = sep
        self.header = header

        self.tasks_columns = tasks_columns

        super().__init__(path, tasks, encoding)

        if not self.tasks_columns:
            self.tasks_columns = {t: i for i, t in enumerate(self.doc_columns)}

    def _set_doc_tasks(self):
        if self.tasks_columns:
            return list(self.tasks_columns.keys())
        elif self.header is None:
            raise ValueError(f"Cannot extract tasks from document. Add a header or set tasks_columns dict")
        else:
            # Read header
            with open(self.path, encoding=self.encoding) as f:
                header_line = f.readline()
            fields = header_line.strip().split(self.sep)
            return fields

    def readsents(self, **kwargs):
        with open(self.path, encoding=self.encoding) as f:
            sent_words = []
            sent_tasks_labels = defaultdict(list)
            for line_i, line in enumerate(f):
                if line_i == 0 and self.header is not None:
                    continue
                line = line.strip()
                if not line and sent_words:
                    yield sent_words, sent_tasks_labels
                    # Reset for next sentence
                    sent_words = []
                    sent_tasks_labels = defaultdict(list)
                    continue
                else:
                    fields = line.split(self.sep)
                    word = fields[0]
                    sent_words.append(word)
                    for task, col in self.tasks_columns.items():
                        sent_tasks_labels[task].append(fields[col])

        if sent_words:
            yield sent_words, sent_tasks_labels


class PieDatasetFromTSV(PieDataset, TSVReader):

    def __init__(
            self,
            path,
            tasks_names,
            sep="\t",
            tasks_columns: dict = None,
            header=None,
            **parent_settings
    ):
        self.sep = sep
        self.header = header
        self.tasks_columns = tasks_columns

        super().__init__(path, tasks_names, **parent_settings)

        if not self.tasks_columns:
            self.tasks_columns = {t: i for i, t in enumerate(self.doc_columns)}

        self.sent_starts = self.create_sent_start_index()

    def __len__(self):
        return len(self.sent_starts)

    def __getitem__(self, index: int):
        # Read sentence from file
        sent_words = []
        sent_tasks_labels = defaultdict(list)
        with open(self.path, "rb") as f:
            f.seek(self.sent_starts[index])
            for line in f:  # TODO Implement max_sent_len
                line = line.decode(self.encoding)
                if line == "\n":
                    break
                word_fields = line.strip().split(self.sep)
                # Get raw word
                word_raw = word_fields[0]
                sent_words.append(word_raw)
                # Get tasks labels
                for task, col in self.tasks_columns.items():
                    sent_tasks_labels[task].append(word_fields[col])

        # Encode words
        word_ids = [self.word_encoder.transform(w) for w in sent_words]

        # Encode characters
        char_ids = []
        for w in sent_words:
            char_ids.extend(self.char_encoder.transform(w))
        # Get number of characters in each word
        char_lengths = [len(w) for w in sent_words]

        # Encode tasks labels
        tasks_encoded = {}
        for tname, task_encoder in self.tasks_encoders.items():
            if task_encoder.level == "char":
                task_encoded = []
                for w_label in sent_tasks_labels[tname]:
                    task_encoded.extend(task_encoder.transform(w_label))
                tasks_encoded[tname] = task_encoded
            else:
                tasks_encoded[tname] = task_encoder.transform(sent_tasks_labels[tname])

        # Return sample
        sample_dict = {
            "raw_words": sent_words,
            "word_ids": word_ids,
            "word_lengths": len(sent_words),
            "char_ids": char_ids,
            "char_lengths": char_lengths,
            "raw_tasks": sent_tasks_labels,
            "tasks_encoded": tasks_encoded
        }
        return sample_dict

    def create_sent_start_index(self):
        """Extract the line indexes of all sentence starts
        (sentences are split across multiple lines, 1 per token)"""
        sent_starts = []
        cur_offset = 0
        with open(self.path, "rb") as f:
            last_line_empty = True
            line_i = -1
            while True:
                line_i += 1
                cur_offset = f.tell()
                line = f.readline()
                if line == b"":  # EOF
                    break
                if line_i == 0 and self.header is not None:
                    continue
                current_line_empty = not bool(line.strip())
                if current_line_empty is False and last_line_empty is True:
                    # Save start of new sentence
                    sent_starts.append(cur_offset)
                    # Check max_sents limit
                    if self.max_sents is not None and len(sent_starts) >= self.max_sents:
                        break
                last_line_empty = current_line_empty
        return sent_starts
