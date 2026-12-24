import pytest
import torch
import yaml

from runlu.data import Slot, Utterance
from runlu.encoder import (
    IGNORE,
    JointEncoder,
    LabelMaps,
    align_tags,
    decode_slots,
    load_tokenizer,
)
from runlu.run import ROOT


def test_label_maps_cover_only_what_training_holds():
    u = Utterance(
        "1", "в пять", "alarm_set", ("в", "пять"), ("O", "B-time"), (Slot("time", "пять"),)
    )
    maps = LabelMaps.from_training([u])
    assert maps.intents == ["alarm_set"]
    # Both borders of a seen type exist, so a longer value can be tagged later.
    assert maps.tags == ["O", "B-time", "I-time"]


def test_only_the_first_piece_of_a_word_carries_the_label():
    maps = LabelMaps(["x"], ["O", "B-time", "I-time"])
    word_ids = [None, 0, 1, 1, 1, 2, None]
    assert align_tags(("O", "B-time", "I-time"), word_ids, maps) == [
        IGNORE,
        0,
        1,
        IGNORE,
        IGNORE,
        2,
        IGNORE,
    ]


def test_decode_reads_the_first_piece_and_words_from_the_text():
    maps = LabelMaps(["x"], ["O", "B-time", "I-time"])
    slots = decode_slots(("в", "пять", "утра"), [None, 0, 1, 1, 2, None], [2, 0, 1, 0, 2, 2], maps)
    assert slots == (Slot("time", "пять утра"),)


def test_a_word_cut_off_by_truncation_is_outside():
    maps = LabelMaps(["x"], ["O", "B-time", "I-time"])
    assert decode_slots(("пять", "утра"), [None, 0, None], [0, 1, 0], maps) == (
        Slot("time", "пять"),
    )


def test_loss_ignores_masked_tags():
    class Body(torch.nn.Module):
        class config:
            hidden_size = 4

        def forward(self, input_ids, attention_mask):
            hidden = torch.nn.functional.one_hot(input_ids, 4).float()
            return type("Out", (), {"last_hidden_state": hidden})

    model = JointEncoder(Body(), intents=2, tags=3, dropout=0.0)
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.ones_like(ids)
    intent = torch.tensor([1])
    some = model.loss(ids, mask, intent, torch.tensor([[IGNORE, 1, IGNORE]]))
    none = model.loss(ids, mask, intent, torch.tensor([[IGNORE, IGNORE, IGNORE]]))
    assert torch.isfinite(none) and some > none


@pytest.mark.parametrize("name", ["xlm-r-base", "rubert-base", "rubert-tiny2"])
def test_tokenizer_keeps_the_letters_and_the_case(name):
    """ruBert-base ships no tokenizer settings, and the default would turn «мой» into «мои»."""
    cfg = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
    try:
        tokenizer = load_tokenizer(cfg, local_files_only=True)
    except OSError:
        pytest.skip(f"{cfg['model']} is not downloaded")
    text = "мой йогурт ещё Москва"
    ids = tokenizer(text, add_special_tokens=False).input_ids
    assert tokenizer.unk_token_id not in ids
    assert tokenizer.decode(ids).strip() == text


def test_batch_widths_are_rounded_up():
    from runlu.batching import padded_width

    assert [padded_width(n) for n in (1, 8, 9, 40, 41)] == [8, 8, 16, 40, 48]
