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
            encoding="utf-8",
            max_sents=None
    ):
        self.sep = sep
        self.header = header

        self.tasks_columns = tasks_columns

        super().__init__(path, tasks, encoding, max_sents)

        self.doc_columns = self._set_doc_tasks()
        if not self.tasks_columns:
            self.tasks_columns = {t: i for i, t in enumerate(self.doc_columns)}

        self.check_tasks()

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

    def check_tasks(self):
        missing_tasks = set(self.tasks) - set(self.doc_columns)
        if missing_tasks:
            raise ValueError(f"The following tasks were not found in the document: {sorted(missing_tasks)}")

    def readsents(self):
        with open(self.path, encoding=self.encoding) as f:
            n_sents = 0
            sent_words = []
            sent_tasks_labels = defaultdict(list)
            for line_i, line in enumerate(f):
                if line_i == 0 and self.header is not None:
                    continue
                if self.max_sents is not None and n_sents >= self.max_sents:
                    break
                line = line.strip()
                if not line and sent_words:
                    n_sents += 1
                    yield sent_words, sent_tasks_labels
                    # Reset for next sentence
                    sent_words = []
                    sent_tasks_labels = defaultdict(list)
                    continue
                elif not line:
                    continue  # repeated blank lines between sentences
                else:
                    fields = line.split(self.sep)
                    word = fields[0]
                    sent_words.append(word)
                    for task, col in self.tasks_columns.items():
                        sent_tasks_labels[task].append(fields[col])

        if sent_words:
            n_sents += 1
            yield sent_words, sent_tasks_labels


SENTENCE_PUNCT = ".;!?\u037e\u00b7\u0387:"  # . ; ! ? Greek question mark, middle dots, colon


def split_lengths(forms, max_len, split_chars=None, min_ratio=0.25):
    """Chunk lengths for a sentence of ``forms`` (one string per token) longer than ``max_len``.

    Without ``split_chars`` the sentence is cut every ``max_len`` tokens. With it, each cut is moved back
    to just after the last token whose *last character* is in ``split_chars`` (punctuation, also when glued
    to the word), provided that leaves a chunk of at least ``min_ratio * max_len`` tokens; otherwise the cut
    stays at ``max_len``.
    """
    n = len(forms)
    if not max_len or n <= max_len:
        return [n]
    out, i = [], 0
    while n - i > max_len:
        cut = i + max_len
        if split_chars:
            for j in range(i + max_len - 1, i + int(max_len * min_ratio) - 1, -1):
                if forms[j] and forms[j][-1] in split_chars:
                    cut = j + 1
                    break
        out.append(cut - i)
        i = cut
    out.append(n - i)
    return out


class PieDatasetFromTSV(PieDataset, TSVReader):

    def __init__(
            self,
            path,
            tasks_names,
            label_encoder,
            sep="\t",
            tasks_columns: dict = None,
            header=None,
            max_sents=None,
            max_sent_len=None,
            encoding="utf-8",
            noise=None,
            split_chars=None
    ):
        """``noise``: input-noise strategies applied to the words of each sample (see
        ``piethunder.data.noise``); labels are never changed. Set it for the training set only."""
        from piethunder.data import noise as noise_mod
        noise_mod.validate(noise)
        self.noise = noise or None
        self.split_chars = split_chars or None
        PieDataset.__init__(
            self, path, tasks_names,
            label_encoder=label_encoder,
            max_sents=max_sents,
            max_sent_len=max_sent_len,
            encoding=encoding
        )
        TSVReader.__init__(
            self, path, tasks_names,
            sep=sep,
            header=header,
            tasks_columns=tasks_columns,
            encoding=encoding,
            max_sents=max_sents  # was dropped (reset to None by the Reader base class)
        )

        self.check_tasks()

        self.sent_starts = self.create_sent_start_index()  # also fills self.sent_lengths

    def __len__(self):
        return len(self.sent_starts)

    def __getitem__(self, index: int):
        # Read sentence from file
        sent_words = []
        sent_tasks_labels = defaultdict(list)
        with open(self.path, "rb") as f:
            f.seek(self.sent_starts[index])  # TODO Refactor with memory_map instead ?
            for line in f:
                line = line.decode(self.encoding)
                if line == "\n" or len(sent_words) >= self.sent_lengths[index]:  # sentence end / chunk end
                    break
                word_fields = line.strip().split(self.sep)
                # Get raw word
                word_raw = word_fields[0]
                sent_words.append(word_raw)
                # Get tasks labels
                for task, col in self.tasks_columns.items():
                    sent_tasks_labels[task].append(word_fields[col])

        if self.noise:
            from piethunder.data.noise import apply_noise
            sent_words = apply_noise(sent_words, self.noise)

        # Encode words, chars and tasks into IDs
        word_ids = self.label_encoder.word.transform(sent_words)
        char_ids = self.label_encoder.char.transform(sent_words)
        tasks_encoded = {
            task: self.label_encoder.tasks[task].transform(sent_tasks_labels[task])
            for task in self.tasks_columns
        }

        # Get number of characters in each word
        char_lengths = [len(w) for w in sent_words]

        # Return sample
        sample_dict = {
            "raw_words": sent_words,
            "word_ids": word_ids,
            "word_lengths": len(sent_words),
            "char_ids": char_ids,
            "char_lengths": char_lengths,
            "raw_tasks": sent_tasks_labels,
            "tasks_encoded": tasks_encoded,
            "tasks_lengths": len(sent_words)
        }
        return sample_dict

    def _iter_samples(self):
        """Yield ``(offset, rows)`` for every sample in dataset order: ``offset`` is the byte offset of the
        first line, ``rows`` the split fields of its tokens. Long sentences are cut as in ``split_lengths``."""
        buf = []  # (offset, fields) of the current sentence

        def flush():
            forms = [r[1][0] for r in buf]
            i = 0
            for n in split_lengths(forms, self.max_sent_len, self.split_chars):
                yield buf[i][0], [r[1] for r in buf[i:i + n]]
                i += n

        with open(self.path, "rb") as f:
            line_i = -1
            while True:
                line_i += 1
                offset = f.tell()
                line = f.readline()
                if line == b"":
                    break
                if line_i == 0 and self.header is not None:
                    continue
                line = line.decode(self.encoding)
                if line.strip():
                    buf.append((offset, line.rstrip("\n").split(self.sep)))
                elif buf:
                    yield from flush()
                    buf = []
        if buf:
            yield from flush()

    def sentence_labels(self, task):
        """Gold labels of ``task`` for every sample, in dataset order (one pass over the file)."""
        col = self.tasks_columns[task]
        return [[r[col] for r in rows] for _, rows in self._iter_samples()][:len(self)]

    def create_sent_start_index(self):
        """Offsets of all samples (sentences are split across multiple lines, 1 per token).

        A sentence longer than ``max_sent_len`` tokens is cut into chunks (``split_lengths``), each indexed
        as its own sample; ``self.sent_lengths[i]`` is the number of tokens of sample ``i``."""
        sent_starts, self.sent_lengths = [], []
        for offset, rows in self._iter_samples():
            if self.max_sents is not None and len(sent_starts) >= self.max_sents:
                break
            sent_starts.append(offset)
            self.sent_lengths.append(len(rows))
        return sent_starts
