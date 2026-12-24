"""Batches of similar length: less padding, same random order between them."""

import random


def length_bucketed_batches(lengths, batch_size: int, rng: random.Random, window: int = 50):
    """Shuffle, sort by length inside windows of `window` batches, shuffle the batches."""
    order = list(range(len(lengths)))
    rng.shuffle(order)
    span = batch_size * window
    batches = []
    for start in range(0, len(order), span):
        chunk = sorted(order[start : start + span], key=lambda i: lengths[i])
        batches += [chunk[i : i + batch_size] for i in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


def padded_width(longest: int, multiple: int = 8) -> int:
    """Round up, so that a run sees a few batch widths instead of dozens."""
    return -(-longest // multiple) * multiple
