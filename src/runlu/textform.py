"""The answer line a generative model writes: `intent | slot: value | slot: value`."""

from dataclasses import dataclass

from runlu.data import Slot


@dataclass(frozen=True)
class Parse:
    intent: str
    slots: tuple[Slot, ...]


def render_answer(parse: Parse) -> str:
    return " | ".join([parse.intent, *(f"{s.type}: {s.value}" for s in parse.slots)])


def parse_answer(line: str) -> Parse:
    """Read the line back. Pieces that are not `type: value` are dropped, never repaired."""
    head, *pieces = line.strip().split("|")
    slots = []
    for piece in pieces:
        slot_type, colon, value = piece.partition(":")
        slot_type, value = slot_type.strip(), " ".join(value.split())
        if colon and slot_type and value:
            slots.append(Slot(slot_type, value))
    return Parse(head.strip(), tuple(slots))
