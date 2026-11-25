"""Console messages and step timing."""
from __future__ import annotations

import time
from contextlib import contextmanager


class Console:
    """Prints short progress messages; `quiet=True` keeps only step headers."""

    def __init__(self, quiet: bool = False):
        self.quiet = quiet

    def info(self, message: str) -> None:
        if not self.quiet:
            print(f"    {message}", flush=True)

    @contextmanager
    def step(self, title: str):
        """Print the step title, then its run time when it finishes."""
        print(f"\n== {title}", flush=True)
        start = time.time()
        yield
        print(f"   done in {time.time() - start:.0f} s", flush=True)
