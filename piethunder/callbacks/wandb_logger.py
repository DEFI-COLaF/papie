"""Thin WandbLogger wrapper with a jsonargparse-friendly signature.

Lightning's ``WandbLogger.__init__`` has annotations (wandb generics / unions)
that the Lightning CLI's jsonargparse parser cannot introspect, so referencing it
directly under ``trainer.logger`` in a YAML config fails to parse. ``PieWandbLogger``
exposes a small, plainly-typed ``__init__`` (which parses cleanly) and forwards
``group``/``tags`` -- normally ``**kwargs`` on ``WandbLogger`` -- to ``wandb.init``.
"""

from typing import List, Optional

from lightning.pytorch.loggers import WandbLogger


class PieWandbLogger(WandbLogger):
    def __init__(
        self,
        project: str,
        name: Optional[str] = None,
        save_dir: str = "lightning_logs/",
        offline: bool = False,
        group: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ):
        super().__init__(
            project=project, name=name, save_dir=save_dir, offline=offline,
            group=group, tags=tags,
        )
