"""Price of one model in one engine: latency, throughput, peak memory, disk, and its score.

    python -m runlu.bench --engine encoder-torch --folder models/xlm-r-base-p100-s0

One engine per process, alone on the machine. A request is text in, checked answer out:
tokenizing, the model and reading the answer are all inside the timer.
"""

import argparse
import ctypes
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from runlu import data
from runlu.machine import gpu_memory_used_gib
from runlu.run import ROOT, base_row, current_commit, score_part, write_predictions
from runlu.scoring import drop_ungrounded
from runlu.textform import parse_answer
from runlu.zeroshot import fixed_sample

BENCH = ROOT / "results" / "bench"
BATCH = 32
MAX_NEW_TOKENS = 128
MLX_CACHE_GIB = 1


def percentile(values, q: float) -> float:
    """Nearest rank: always one of the measured values."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


def read_vm_stat(text: str) -> int:
    """Pages read back from swap since the machine started."""
    return int(re.search(r"Swapins:\s+(\d+)", text).group(1))


def swapped_in_pages() -> int | None:
    if sys.platform != "darwin":
        return None
    return read_vm_stat(subprocess.run(["vm_stat"], capture_output=True, text=True).stdout)


def swap_used_mb() -> float | None:
    if sys.platform != "darwin":
        return None
    text = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(re.search(r"used = ([\d.]+)M", text).group(1))


def peak_footprint_gib() -> float | None:
    """Lifetime peak of the process: on macOS with Metal buffers, on Linux resident memory only."""
    if sys.platform == "linux":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    if sys.platform != "darwin":
        return None
    # struct rusage_info_v4: a 16-byte uuid, then uint64 fields;
    # ri_lifetime_max_phys_footprint is the 29th of them.
    buffer = (ctypes.c_uint64 * 64)()
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    if libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buffer)) != 0:
        return None
    return buffer[30] / 2**30


class EncoderTorch:
    batch = BATCH

    def __init__(self, folder: Path, device: str):
        from runlu import encoder

        self.lib, self.device = encoder, device
        self.tokenizer, self.model, self.maps = encoder.load(folder, device)
        self.weights = [folder / "model.safetensors"]

    def answer_many(self, texts):
        words = [tuple(t.split()) for t in texts]
        return self.lib.predict(self.model, self.tokenizer, words, self.maps, self.device, BATCH)

    def answer_one(self, text):
        return self.answer_many([text])[0]


class EncoderOnnx(EncoderTorch):
    """The same code path; only the forward pass goes to onnxruntime."""

    def __init__(self, folder: Path, device: str):
        import onnxruntime
        import torch
        from transformers import AutoTokenizer

        from runlu import encoder

        self.lib, self.device = encoder, "cpu"
        meta = json.loads((folder / "runlu.json").read_text())
        self.maps = encoder.LabelMaps(**meta["labels"])
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.weights = [folder / "model-int8.onnx"]
        session = onnxruntime.InferenceSession(self.weights[0], providers=["CPUExecutionProvider"])

        class Forward(torch.nn.Module):
            def forward(self, input_ids, attention_mask):
                feed = {"input_ids": input_ids.numpy(), "attention_mask": attention_mask.numpy()}
                return tuple(torch.from_numpy(x) for x in session.run(None, feed))

        self.model = Forward()


class LoraTorch:
    """The merged model in bfloat16 through `transformers`."""

    batch = BATCH

    def __init__(self, folder: Path, device: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from runlu import lora

        self.lib, self.device = lora, torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16)
        self.model.to(self.device).eval()
        self.weights = sorted(folder.glob("*.safetensors"))
        self.types = known_types()

    def raw_many(self, texts):
        return self.lib.generate(
            self.model, self.tokenizer, texts, self.device, BATCH, MAX_NEW_TOKENS
        )

    def answer_many(self, texts):
        return [
            drop_ungrounded(t, parse_answer(r), self.types)
            for t, r in zip(texts, self.raw_many(texts), strict=True)
        ]

    def answer_one(self, text):
        return self.answer_many([text])[0]


class LoraMlx(LoraTorch):
    """The merged model converted for `mlx-lm`."""

    def __init__(self, folder: Path, device: str):
        import mlx.core as mx
        import mlx_lm

        from runlu import lora

        # Without a limit MLX keeps every freed block, and the peak shows its cache, not its need.
        mx.set_cache_limit(MLX_CACHE_GIB * 2**30)
        self.lib, self.mlx = lora, mlx_lm
        self.model, self.tokenizer = mlx_lm.load(str(folder))
        self.tokenizer.add_eos_token(lora.END)
        self.weights = sorted(folder.glob("*.safetensors"))
        self.types = known_types()

    def _ids(self, text):
        prompt = self.lib.build_prompt(self.tokenizer, text)
        return self.tokenizer.encode(prompt, add_special_tokens=False)

    def raw_many(self, texts):
        if len(texts) == 1:
            return [
                self.mlx.generate(
                    self.model, self.tokenizer, self._ids(texts[0]), max_tokens=MAX_NEW_TOKENS
                )
            ]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        answers = [""] * len(texts)
        for start in range(0, len(order), BATCH):
            chunk = order[start : start + BATCH]
            reply = self.mlx.batch_generate(
                self.model,
                self.tokenizer,
                [self._ids(texts[i]) for i in chunk],
                max_tokens=MAX_NEW_TOKENS,
            )
            for i, text in zip(chunk, reply.texts, strict=True):
                answers[i] = text
        return answers


class LoraVllm(LoraTorch):
    """The merged model in vLLM; its scheduler does the batching.

    On a Mac this is the vLLM-Metal plugin, run with the Python that Homebrew installs for it.
    vLLM reserves a cache pool of the size it is allowed, so its memory is a setting, not a need.
    """

    batch = None  # it gets every command at once

    def __init__(self, folder: Path, device: str):
        # The engine stays in this process, otherwise its memory would not be counted.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM, SamplingParams

        from runlu import lora

        self.lib = lora
        cuda = device == "cuda"
        self.llm = LLM(
            model=str(folder),
            dtype="half" if cuda else "auto",
            max_model_len=512,
            gpu_memory_utilization=0.9 if cuda else 0.35,
            seed=0,
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.sampling = SamplingParams(temperature=0, max_tokens=MAX_NEW_TOKENS, stop=[lora.END])
        self.weights = sorted(folder.glob("*.safetensors"))
        self.types = known_types()

    def raw_many(self, texts):
        prompts = [self.lib.build_prompt(self.tokenizer, t) for t in texts]
        replies = self.llm.generate(prompts, self.sampling, use_tqdm=False)
        return [r.outputs[0].text for r in replies]


ENGINES = {
    "encoder-torch": EncoderTorch,
    "encoder-onnx-int8": EncoderOnnx,
    "lora-torch": LoraTorch,
    "lora-mlx": LoraMlx,
    "lora-vllm": LoraVllm,
}


def known_types() -> set[str]:
    return {s.type for u in data.load_splits()["train"] for s in u.slots}


def measure(engine, test, singles: int = 300, warmup: int = 20) -> dict:
    """Single requests one after another, then the whole test set in batches."""
    sample = fixed_sample(test, singles)
    for u in fixed_sample(test, singles + warmup)[:warmup]:
        engine.answer_one(u.text)
    milliseconds = []
    for u in sample:
        started = time.perf_counter()
        engine.answer_one(u.text)
        milliseconds.append((time.perf_counter() - started) * 1000)
    started = time.perf_counter()
    answers = engine.answer_many([u.text for u in test])
    seconds = time.perf_counter() - started
    return {
        "single_requests": len(sample),
        "p50_ms": percentile(milliseconds, 50),
        "p95_ms": percentile(milliseconds, 95),
        "batch_size": engine.batch,
        "requests_per_second": len(test) / seconds,
        "test": score_part(test, answers),
        "answers": answers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", choices=sorted(ENGINES), required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--name", required=True, help="name of the row, e.g. xlm-r-base-mps")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--singles", type=int, default=300)
    parser.add_argument("--out", type=Path, default=BENCH, help="folder of the row")
    parser.add_argument("--limit", type=int, help="part of test only, print, write nothing")
    args = parser.parse_args()
    commit = current_commit(allow_dirty=bool(args.limit))
    test = data.load_splits()["test"]
    if args.limit:
        test = fixed_sample(test, args.limit)
    load_before, swap_before = os.getloadavg()[0], swap_used_mb()
    started = time.perf_counter()
    engine = ENGINES[args.engine](args.folder, args.device)
    load_seconds = time.perf_counter() - started
    swapins = swapped_in_pages()
    result = measure(engine, test, min(args.singles, len(test) - 20))
    if swapins is not None:
        swapins = swapped_in_pages() - swapins
    answers = result.pop("answers")
    source = json.loads((args.folder / "source.json").read_text())
    row = base_row(
        source["config"],
        source["train_fraction"],
        source["seed"],
        source["train_size"],
        "cpu" if "onnx" in args.engine else args.device,
        commit,
    )
    row |= {
        "bench": args.name,
        "engine": args.engine,
        "load_seconds": load_seconds,
        "load_average_before": load_before,
        "load_average_after": os.getloadavg()[0],
        "swap_used_mb_before": swap_before,
        "swapped_in_pages_while_measuring": swapins,
        "peak_memory_gib": peak_footprint_gib(),
        **({"gpu_memory_used_gib": gpu_memory_used_gib()} if args.device == "cuda" else {}),
        "weights_mb": sum(w.stat().st_size for w in engine.weights) / 1e6,
        "weights_sha256": [data.sha256(w) for w in engine.weights],
        **result,
        "wall_seconds": time.perf_counter() - started,
    }
    print(json.dumps({k: v for k, v in row.items() if k != "config"}, indent=2))
    if args.limit:
        return
    write_predictions(
        ROOT / "results" / "predictions" / f"bench-{args.name}.jsonl.gz",
        [u.id for u in test],
        answers,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
