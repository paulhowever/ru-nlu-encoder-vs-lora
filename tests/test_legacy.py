import os
import pickle

import pytest
import torch

from runlu.legacy import load_into, read_legacy


def _save_old(value, path):
    torch.save(value, path, _use_new_zipfile_serialization=False)


def test_an_old_file_gives_back_its_tensors(tmp_path):
    source = torch.nn.Linear(3, 2)
    state = {f"bert.{k}": v for k, v in source.state_dict().items()}
    _save_old(state | {"cls.bias": torch.ones(1)}, tmp_path / "old.bin")
    target = torch.nn.Linear(3, 2)
    load_into(target, read_legacy(tmp_path / "old.bin"), "bert.")
    assert torch.equal(target.weight, source.weight)
    assert torch.equal(target.bias, source.bias)


def test_a_file_that_asks_for_code_is_refused(tmp_path):
    marker = tmp_path / "ran"

    class Trap:
        def __reduce__(self):
            return os.mkdir, (str(marker),)

    _save_old({"weight": Trap()}, tmp_path / "trap.bin")
    with pytest.raises(pickle.UnpicklingError, match="mkdir"):
        read_legacy(tmp_path / "trap.bin")
    assert not marker.exists()


def test_a_weight_absent_from_the_file_is_an_error():
    with pytest.raises(ValueError, match="bias"):
        load_into(torch.nn.Linear(3, 2), {"bert.weight": torch.zeros(2, 3)}, "bert.")
