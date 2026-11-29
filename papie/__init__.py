"""papie 1.x: lemmatization and tagging of historical languages (successor of PaPie 0.x / Pie)."""
import importlib
import importlib.abc
import importlib.util
import sys

__version__ = "1.0.0"


class _LegacyNameFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Checkpoints and configs written before the rename pickle/refer to ``piethunder.*``; serve those names from
    ``papie.*`` (same module objects) so they still load. Nothing is installed under the old name."""

    def find_spec(self, name, path=None, target=None):
        if name == "piethunder" or name.startswith("piethunder."):
            return importlib.util.spec_from_loader(name, self)
        return None

    def create_module(self, spec):
        return importlib.import_module("papie" + spec.name[len("piethunder"):])

    def exec_module(self, module):
        pass


if not any(isinstance(f, _LegacyNameFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _LegacyNameFinder())
