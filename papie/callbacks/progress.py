"""Progress-bar restyling.

``PieProgressBar`` reformats *only what the progress bar displays*; it does not
touch the underlying logged metric names (so ``ModelCheckpoint``/``EarlyStopping``
monitors and TensorBoard scalars keep working). It turns the default cluttered,
unsorted line

    v_num: 0_11 train_loss_total_step: 1.975 val_loss_total: 1.879 \
        val_lemma_accuracy_all: 0.756 train_loss_total_epoch: 1.878

into a split-sorted, bracketed line

    [Train][Step]Loss=1.975 [Train][Total]Loss=1.878 [Val][Total]Loss=1.879 \
        [Val][Lemma]Acc=0.756
"""

from collections import OrderedDict

from lightning.pytorch.callbacks import TQDMProgressBar


# split prefix -> (display label, sort order)
_SPLITS = {
    "train": ("Train", 0),
    "val": ("Val", 1),
    "test": ("Test", 2),
}


def _prettify(key):
    """Map a logged metric key to ``(split_order, metric_order, label)`` for the
    progress bar, or ``None`` to drop it (e.g. ``v_num``)."""
    parts = key.split("_", 1)
    if len(parts) != 2 or parts[0] not in _SPLITS:
        return None  # drop v_num and anything without a known split prefix
    split, rest = parts
    split_label, split_order = _SPLITS[split]

    # Lightning appends _step / _epoch when a metric is logged on both.
    step_suffix = None
    if rest.endswith("_step"):
        rest, step_suffix = rest[:-len("_step")], "step"
    elif rest.endswith("_epoch"):
        rest, step_suffix = rest[:-len("_epoch")], "epoch"

    if rest == "loss_total":
        if step_suffix == "step":
            metric_label, metric_order = "[Step]Loss", 0
        else:
            metric_label, metric_order = "[Total]Loss", 1
    elif rest.startswith("loss_"):
        task = rest[len("loss_"):]
        metric_label, metric_order = f"[{task.capitalize()}]Loss", 2
    elif rest.endswith("_accuracy_all"):
        task = rest[:-len("_accuracy_all")]
        metric_label, metric_order = f"[{task.capitalize()}]Acc", 3
    elif rest.endswith("_length_accuracy"):
        task = rest[:-len("_length_accuracy")]
        metric_label, metric_order = f"[{task.capitalize()}]LenAcc", 4
    else:
        # unknown metric: show the raw remainder but keep it after the known ones
        metric_label, metric_order = f"[{rest}]", 5

    return split_order, metric_order, f"[{split_label}]{metric_label}"


class PieProgressBar(TQDMProgressBar):
    """TQDM progress bar with split-sorted, bracketed metric labels."""

    def get_metrics(self, trainer, pl_module):
        items = super().get_metrics(trainer, pl_module)
        items.pop("v_num", None)

        rekeyed = []
        for key, value in items.items():
            pretty = _prettify(key)
            if pretty is None:
                continue
            split_order, metric_order, label = pretty
            rekeyed.append((split_order, metric_order, label, value))

        rekeyed.sort(key=lambda x: (x[0], x[1], x[2]))
        return OrderedDict((label, value) for _, _, label, value in rekeyed)
