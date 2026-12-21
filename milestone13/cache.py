"""Bounded encoder cache for the evaluation loop."""


class Latest(dict):
    """Keep only the newest batch. The shared encoder cache stores GPU tensors,
    so on the 720-scene test panel a full cache fills an 80 GB card."""

    def __setitem__(self, key, value):
        self.clear()
        super().__setitem__(key, value)
