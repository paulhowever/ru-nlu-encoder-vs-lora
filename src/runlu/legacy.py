"""Safe reading of weights saved in the pickle format that PyTorch used before version 1.6.

PyTorch refuses such a file in its safe mode, and its other mode runs whatever the pickle asks
for. Here the pickle may name only what a dictionary of tensors needs; anything else is an error.
"""

import pickle
import types
from pathlib import Path

import torch

ALLOWED = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch", "FloatStorage"),
}


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"{module}.{name} is not allowed in a weights file")
        return super().find_class(module, name)


def _load(file, **kwargs):
    return _Unpickler(file, **kwargs).load()


_restricted = types.SimpleNamespace(
    __name__="restricted_pickle",
    Unpickler=_Unpickler,
    load=_load,
    UnpicklingError=pickle.UnpicklingError,
)


def read_legacy(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=_restricted)


def load_into(body: torch.nn.Module, state: dict[str, torch.Tensor], prefix: str) -> None:
    """Fill the encoder; every weight of it must come from the file."""
    own = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
    missing = body.load_state_dict(own, strict=False).missing_keys
    if missing:
        raise ValueError(f"the file has no weights for {missing}")
