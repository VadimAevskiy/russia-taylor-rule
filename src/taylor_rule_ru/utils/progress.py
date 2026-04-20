"""Small wrappers around tqdm for consistent progress display.

The wrappers set a uniform bar format with an estimate of the remaining
time and a description that fits within eighty characters.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable, Iterator, TypeVar

from tqdm.auto import tqdm

T = TypeVar("T")

_BAR_FORMAT = "{desc:<30} {percentage:3.0f} percent  elapsed {elapsed}  remaining {remaining}"


def progress(iterable: Iterable[T], description: str, total: int | None = None) -> Iterator[T]:
    """Return an iterator wrapped in a tqdm progress bar.

    Parameters
    ----------
    iterable : iterable
        The underlying iterable.
    description : str
        A short human readable label.
    total : int, optional
        Total number of items when the iterable has no known length.
    """
    return tqdm(iterable, desc=description, total=total, bar_format=_BAR_FORMAT, leave=False)


@contextmanager
def manual_progress(description: str, total: int):
    """Context manager that yields a tqdm bar for manual updates."""
    bar = tqdm(total=total, desc=description, bar_format=_BAR_FORMAT, leave=False)
    try:
        yield bar
    finally:
        bar.close()
