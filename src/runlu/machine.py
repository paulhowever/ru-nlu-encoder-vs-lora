"""What a row was measured on: the card, its driver, the processor, the library versions."""

import os
import platform
import re
import subprocess
from importlib import metadata
from pathlib import Path

LIBRARIES = ("torch", "transformers", "tokenizers", "peft", "onnxruntime", "vllm", "numpy")


def _smi(fields: str) -> str:
    command = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"]
    try:
        return subprocess.run(command, capture_output=True, text=True).stdout
    except FileNotFoundError:
        return ""


def parse_gpu(text: str) -> dict:
    parts = [p.strip() for p in text.strip().split(",")]
    if len(parts) != 3:
        return {}
    return {"gpu": parts[0], "driver": parts[1], "gpu_memory_mib": int(parts[2].split()[0])}


def parse_cpu(cpuinfo: str) -> str | None:
    found = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, flags=re.M)
    return found.group(1).strip() if found else None


def gpu_memory_used_gib() -> float | None:
    """Everything the card holds now. For vLLM this is the pool it was allowed, not its need."""
    text = _smi("memory.used").strip()
    return int(text.split()[0]) / 1024 if text else None


def versions() -> dict[str, str]:
    found = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def environment() -> dict:
    cpuinfo = Path("/proc/cpuinfo")
    return {
        **parse_gpu(_smi("name,driver_version,memory.total")),
        "cpu": parse_cpu(cpuinfo.read_text()) if cpuinfo.exists() else platform.processor(),
        "cpu_threads": os.cpu_count(),
        "memory_gib": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
        "system": platform.platform(),
        "versions": versions(),
    }


def describe(env: dict) -> str:
    """One line for a table: `Tesla T4; Intel(R) Xeon(R) CPU @ 2.00GHz, 2 threads, 13 GB`."""
    card = f"{env['gpu']}; " if env.get("gpu") else ""
    return f"{card}{env['cpu']}, {env['cpu_threads']} threads, {env['memory_gib']:.0f} GB"
