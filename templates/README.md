# Fine-tuned encoder or a small LLM with LoRA for Russian commands?

*[Русская версия](README.ru.md)*

A voice assistant turns «разбуди меня в пять утра» into an intent (`alarm_set`) and slots
(`time: пять утра`). A fine-tuned encoder tags the words; a small language model with a LoRA adapter
writes the answer as text. This project measures when the second one is worth it: accuracy, labelled
data, latency, memory and invented values, on the Russian part of the open MASSIVE dataset.

**Answer: only when labelled commands are very few.** With {{data.subset_sizes.p1|int}} of them LoRA is clearly
ahead. With {{data.subset_sizes.p10|int}} its lead over the best encoder is about a point, and with all {{data.subset_sizes.p100|int}} it is gone. Meanwhile the
encoder answers in {{cost.rubert-base-onnx-int8-cpu.p50_ms|ms}} ms on a CPU, and the LLM needs {{cost.qwen3-0.6b-lora-mlx-4bit.p50_ms|ms}} ms on a GPU.

| Full training set | Intent accuracy, % | Slot F1, % | Exact match, % | Fastest engine | One request, median | Exact match there, % | Peak memory |
|---|---|---|---|---|---|---|---|
| XLM-R base | {{quality.xlm-r-base.p100.intent_accuracy.mean|pct}} | {{quality.xlm-r-base.p100.slot_f1.mean|pct}} | {{quality.xlm-r-base.p100.exact_match.mean|pct}} | ONNX int8, CPU | {{cost.xlm-r-base-onnx-int8-cpu.p50_ms|ms}} ms | {{cost.xlm-r-base-onnx-int8-cpu.exact_match|pct}} | {{cost.xlm-r-base-onnx-int8-cpu.peak_memory_gib|gib}} GiB |
| ruBert-base | {{quality.rubert-base.p100.intent_accuracy.mean|pct}} | {{quality.rubert-base.p100.slot_f1.mean|pct}} | {{quality.rubert-base.p100.exact_match.mean|pct}} | ONNX int8, CPU | {{cost.rubert-base-onnx-int8-cpu.p50_ms|ms}} ms | {{cost.rubert-base-onnx-int8-cpu.exact_match|pct}} | {{cost.rubert-base-onnx-int8-cpu.peak_memory_gib|gib}} GiB |
| rubert-tiny2 | {{quality.rubert-tiny2.p100.intent_accuracy.mean|pct}} | {{quality.rubert-tiny2.p100.slot_f1.mean|pct}} | {{quality.rubert-tiny2.p100.exact_match.mean|pct}} | ONNX int8, CPU | {{cost.rubert-tiny2-onnx-int8-cpu.p50_ms|ms}} ms | {{cost.rubert-tiny2-onnx-int8-cpu.exact_match|pct}} | {{cost.rubert-tiny2-onnx-int8-cpu.peak_memory_gib|gib}} GiB |
| Qwen3-0.6B + LoRA | {{quality.qwen3-0.6b-lora-validated.p100.intent_accuracy.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p100.slot_f1.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p100.exact_match.mean|pct}} | MLX 4-bit, GPU | {{cost.qwen3-0.6b-lora-mlx-4bit.p50_ms|ms}} ms | {{cost.qwen3-0.6b-lora-mlx-4bit.exact_match|pct}} | {{cost.qwen3-0.6b-lora-mlx-4bit.peak_memory_gib|gib}} GiB |

Quality is the mean of {{quality.xlm-r-base.p100.seeds|int}} training seeds for each encoder and
{{quality.qwen3-0.6b-lora.p100.seeds|int}} for LoRA. The last four columns are one seed on one laptop, {{cost.rubert-base-cpu.machine|text}};
the exact match is measured again there, because the fastest engines use smaller weights. All engines
are in the [report](docs/report.md#cost-of-one-request). Brackets below are intervals over the choice of test
commands.

- **Accuracy:** ruBert-base minus LoRA in exact match is
  {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.difference|pp}} points
  [{{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.low|pp}}, {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.high|pp}}], XLM-R minus LoRA
  {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.difference|pp}}
  [{{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.low|pp}}, {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.high|pp}}]: no difference this test set can show.
  In the fastest engines ruBert-base is ahead, because four-bit weights cost LoRA accuracy: the
  difference is {{engine_comparisons.rubert-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.difference|pp}} [{{engine_comparisons.rubert-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.low|pp}}, {{engine_comparisons.rubert-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.high|pp}}].
- **Little data is where LoRA wins:** with {{data.subset_sizes.p1|int}} training commands it gets
  {{quality.qwen3-0.6b-lora-validated.p1.exact_match.mean|pct}}% exact match and the best encoder, XLM-R, {{quality.xlm-r-base.p1.exact_match.mean|pct}}%. With {{data.subset_sizes.p10|int}}, ruBert-base
  minus LoRA is {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.difference|pp}} [{{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.low|pp}}, {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.high|pp}}] points and XLM-R minus LoRA {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.difference|pp}} [{{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.low|pp}}, {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.high|pp}}].
- **Invented values:** LoRA wrote {{quality.qwen3-0.6b-lora.p100.invented_slots|int}} slot values out of
  {{quality.qwen3-0.6b-lora.p100.predicted_slots|int}} that are not in the command. A few lines of code
  catch them. With {{data.subset_sizes.p1|int}} training commands it was {{quality.qwen3-0.6b-lora.p1.invented_share|pct}}% of its values. An encoder cannot invent any.
- **Not done:** a larger LLM (Qwen3-1.7B) and a CUDA server with vLLM, for which a
  [script](kaggle/qwen3_1p7b_lora_vllm.py) is ready but was not run; real speech and recognition errors; a wide search of settings (only the
  learning rate and, on the smallest set, the length of training were searched, with one seed).

Training was planned after a timed trial: LoRA fitted into the time limit, so plan A was used, the full
one with {{quality.qwen3-0.6b-lora.p100.seeds|int}} LoRA seeds. This is a personal project of
December 2026 on open data.

<!-- first screen ends -->

## How much labelled data

![Exact match against the number of training commands](docs/img/learning-curve.en.png)

Bars are bootstrap intervals over test commands. The training sets are nested and the same for every
model.

## Speed

![Time of one request, median and 95th percentile](docs/img/cost.en.png)

The timer covers everything from the text to the checked answer. Load and swap during each test are in
the [report](docs/report.md#cost-of-one-request).

## Which one to take

- **Enough labelled commands:** ruBert-base in ONNX int8. It is as accurate as anything here, runs on
  a CPU and takes {{cost.rubert-base-onnx-int8-cpu.weights_mb|int}} MB on disk.
- **Speed above all:** rubert-tiny2. It answers in {{cost.rubert-tiny2-onnx-int8-cpu.p50_ms|ms}} ms and pays for it in accuracy.
- **Very few labels:** LoRA, if the delay is acceptable. But more labels help far more than the
  choice of model: from {{data.subset_sizes.p1|int}} to {{data.subset_sizes.p10|int}} commands LoRA goes from {{quality.qwen3-0.6b-lora-validated.p1.exact_match.mean|pct}}% to {{quality.qwen3-0.6b-lora-validated.p10.exact_match.mean|pct}}%.
- **No labels at all:** `qwen2.5:3b` with one prompt got
  {{zero_shot_sample.qwen2.5-3b-zeroshot.exact_match.mean|pct}}% exact match on
  {{zero_shot_sample.size|int}} commands. It leaves out most slots and rewrites
  many of the others (`08:00` for «восемь утра»), which counts as an error here.

## Run it

Needs [uv](https://docs.astral.sh/uv/). The demo works on a CPU.

```bash
make setup   # Python 3.12 and the locked dependencies
make data    # MASSIVE from its official address, with a check of SHA-256 and sizes
make demo    # trains rubert-tiny2 on 10% of the data and prints the three scores
make test
```

The full runs need a GPU or an Apple computer. A run that already has a row in `results/` is skipped,
and all of them have one, so delete the rows you want to repeat:

```bash
uv sync --all-extras
rm results/bench/*-{mps,cpu,4bit}.json
for m in rubert-tiny2 rubert-base xlm-r-base qwen3-0.6b-lora; do
  rm results/runs/$m-p100-s0.json
  scripts/train.sh $m 1.0 0                  # <config> <share of train> <seeds>
done
scripts/export.sh                            # ONNX int8, merged LoRA, MLX 4-bit
scripts/bench.sh                             # speed and memory; keep the machine idle
make results                                 # results.json, figures, pages
```

The report keeps the error reading of the original runs. The vLLM row stays as it is: to repeat it, install the Homebrew formula `vllm-metal` and delete
`results/bench/qwen3-0.6b-lora-vllm.json` too. The speed script is written for a Mac.

## What is where

| Path | Content |
|---|---|
| [docs/report.md](docs/report.md) | method, all tables with intervals, errors read one by one, limits |
| [results/results.json](results/results.json) | every number on these pages; a test compares the pages with it |
| `results/predictions/` | the answers of every run, so the scores can be computed again |
| `src/runlu/scoring.py` | the one scorer used for every model |
| [MODEL_CARD.md](MODEL_CARD.md) | the LoRA adapter; its weights are not published |

## Data and licences

[MASSIVE](https://github.com/alexa/massive) 1.1 by Amazon (FitzGerald et al.,
[arXiv](https://arxiv.org/abs/2204.08582)), licence
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The ru-RU part is used unchanged and is
downloaded by the code, not stored here. The code is under the [MIT licence](LICENSE).
