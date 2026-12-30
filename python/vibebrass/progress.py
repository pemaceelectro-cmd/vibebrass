"""How far a long computation is: a sentence for the person, with the share that is done when it is known."""
from __future__ import annotations


class Step(str):
    """A message, and `share` from 0 to 1. It is a string for all that only shows text, and can be sent to another process."""

    def __new__(cls, text, share=None):
        self = super().__new__(cls, text)
        self.share = None if share is None else min(1.0, max(0.0, float(share)))
        return self


__all__ = ["Step"]
