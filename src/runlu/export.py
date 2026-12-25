"""Turn a trained run into what the engines read.

python -m runlu.export onnx models/rubert-tiny2-p100-s0
python -m runlu.export merge models/qwen3-0.6b-lora-p100-s0 models/qwen3-merged
python -m runlu.export mlx models/qwen3-merged models/qwen3-mlx-4bit --bits 4
"""

import argparse
import json
import shutil
from pathlib import Path


def to_onnx(folder: Path) -> Path:
    """ONNX with 8-bit integer weights (dynamic quantisation) for CPU."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    from runlu import encoder

    tokenizer, model, _ = encoder.load(folder, "cpu")
    enc = tokenizer(["разбуди меня в пять", "привет"], return_tensors="pt", padding=True)
    full, small = folder / "model-fp32.onnx", folder / "model-int8.onnx"
    torch.onnx.export(
        model,
        (enc["input_ids"], enc["attention_mask"]),
        str(full),
        input_names=["input_ids", "attention_mask"],
        output_names=["intent", "tags"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "length"},
            "attention_mask": {0: "batch", 1: "length"},
            "intent": {0: "batch"},
            "tags": {0: "batch", 1: "length"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(full), str(small), weight_type=QuantType.QInt8)
    full.unlink()
    return small


def merge(folder: Path, out: Path) -> Path:
    """Fold the adapter into the base weights."""
    import torch
    from peft import PeftModel

    from runlu import lora

    cfg = json.loads((folder / "source.json").read_text())["config"]
    tokenizer, base = lora.load_base(cfg["model"], cfg["revision"], "cpu", torch.bfloat16)
    model = PeftModel.from_pretrained(base, folder).merge_and_unload()
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    shutil.copy(folder / "source.json", out / "source.json")
    return out


def to_mlx(folder: Path, out: Path, bits: int | None) -> Path:
    from mlx_lm import convert

    if (out / "source.json").exists():  # an earlier export; `convert` refuses to replace it
        shutil.rmtree(out)
    convert(str(folder), str(out), quantize=bool(bits), q_bits=bits, dtype="bfloat16")
    shutil.copy(folder / "source.json", out / "source.json")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["onnx", "merge", "mlx"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--bits", type=int)
    args = parser.parse_args()
    if args.what == "onnx":
        print(to_onnx(args.folder))
    elif args.what == "merge":
        print(merge(args.folder, args.out))
    else:
        print(to_mlx(args.folder, args.out, args.bits))


if __name__ == "__main__":
    main()
