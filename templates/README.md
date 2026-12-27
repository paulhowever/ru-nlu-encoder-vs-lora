# Fine-tuned encoder or a small LLM with LoRA for Russian commands?

*[Русская версия](README.ru.md)*

A voice assistant turns «разбуди меня в пять утра» into an intent (`alarm_set`) and slots
(`time: пять утра`). A fine-tuned encoder tags the words; a small language model with a LoRA adapter
writes the answer as text. This project measures when the second one is worth it: accuracy, labelled
data, latency, memory and invented values, on the Russian part of the open MASSIVE dataset.

**Answer: only when labelled commands are very few.** With {{data.subset_sizes.p1|int}} of them LoRA is clearly ahead, with
{{data.subset_sizes.p10|int}} its lead over the better encoder is about a point and no longer certain, and with all {{data.subset_sizes.p100|int}} it is gone. The encoder is also many times
faster, even on the same GPU.

| Exact match, %, by training commands | {{data.subset_sizes.p1|int}} | {{data.subset_sizes.p10|int}} | {{data.subset_sizes.p30|int}} | {{data.subset_sizes.p100|int}} |
|---|---|---|---|---|
| XLM-R base | {{quality.xlm-r-base.p1.exact_match.mean|pct}} | {{quality.xlm-r-base.p10.exact_match.mean|pct}} | {{quality.xlm-r-base.p30.exact_match.mean|pct}} | {{quality.xlm-r-base.p100.exact_match.mean|pct}} |
| ruBert-base | {{quality.rubert-base.p1.exact_match.mean|pct}} | {{quality.rubert-base.p10.exact_match.mean|pct}} | {{quality.rubert-base.p30.exact_match.mean|pct}} | {{quality.rubert-base.p100.exact_match.mean|pct}} |
| Qwen3-0.6B + LoRA | {{quality.qwen3-0.6b-lora-validated.p1.exact_match.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p10.exact_match.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p30.exact_match.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p100.exact_match.mean|pct}} |

Exact match means that the intent and every slot are right. Each number is the mean of
{{quality.xlm-r-base.p100.seeds|int}} training seeds on {{data.test|int}} test commands.

**The price of one request**, on one laptop ({{cost.rubert-base-cpu.machine|text}}):

| Model | Engine | Median | 95th percentile | Exact match, % | Peak memory |
|---|---|---|---|---|---|
| ruBert-base | ONNX int8, CPU | {{cost.rubert-base-onnx-int8-cpu.p50_ms|ms}} ms | {{cost.rubert-base-onnx-int8-cpu.p95_ms|ms}} ms | {{cost.rubert-base-onnx-int8-cpu.exact_match|pct}} | {{cost.rubert-base-onnx-int8-cpu.peak_memory_gib|gib}} GiB |
| ruBert-base | PyTorch, GPU | {{cost.rubert-base-mps.p50_ms|ms}} ms | {{cost.rubert-base-mps.p95_ms|ms}} ms | {{cost.rubert-base-mps.exact_match|pct}} | {{cost.rubert-base-mps.peak_memory_gib|gib}} GiB |
| XLM-R base | ONNX int8, CPU | {{cost.xlm-r-base-onnx-int8-cpu.p50_ms|ms}} ms | {{cost.xlm-r-base-onnx-int8-cpu.p95_ms|ms}} ms | {{cost.xlm-r-base-onnx-int8-cpu.exact_match|pct}} | {{cost.xlm-r-base-onnx-int8-cpu.peak_memory_gib|gib}} GiB |
| rubert-tiny2 | ONNX int8, CPU | {{cost.rubert-tiny2-onnx-int8-cpu.p50_ms|ms}} ms | {{cost.rubert-tiny2-onnx-int8-cpu.p95_ms|ms}} ms | {{cost.rubert-tiny2-onnx-int8-cpu.exact_match|pct}} | {{cost.rubert-tiny2-onnx-int8-cpu.peak_memory_gib|gib}} GiB |
| Qwen3-0.6B + LoRA | MLX 4-bit, GPU | {{cost.qwen3-0.6b-lora-mlx-4bit.p50_ms|ms}} ms | {{cost.qwen3-0.6b-lora-mlx-4bit.p95_ms|ms}} ms | {{cost.qwen3-0.6b-lora-mlx-4bit.exact_match|pct}} | {{cost.qwen3-0.6b-lora-mlx-4bit.peak_memory_gib|gib}} GiB |
| Qwen3-0.6B + LoRA | PyTorch, GPU | {{cost.qwen3-0.6b-lora-mps.p50_ms|ms}} ms | {{cost.qwen3-0.6b-lora-mps.p95_ms|ms}} ms | {{cost.qwen3-0.6b-lora-mps.exact_match|pct}} | {{cost.qwen3-0.6b-lora-mps.peak_memory_gib|gib}} GiB |

- **With few labels LoRA is ahead.** The better encoder minus LoRA in exact match is
  {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p1.exact_match.difference|pp}} [{{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p1.exact_match.low|pp}}, {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p1.exact_match.high|pp}}] points on {{data.subset_sizes.p1|int}} commands (XLM-R) and
  {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.difference|pp}} [{{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.low|pp}}, {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.high|pp}}] on {{data.subset_sizes.p10|int}} (ruBert-base).
- **On the same GPU the encoder is still faster.** In PyTorch ruBert-base answers in
  {{cost.rubert-base-mps.p50_ms|ms}} ms and LoRA in {{cost.qwen3-0.6b-lora-mps.p50_ms|ms}} ms. An encoder reads the command once; the LLM
  writes its answer token by token. On a CPU ruBert-base needs only {{cost.rubert-base-onnx-int8-cpu.p50_ms|ms}} ms.
- **With all the data the test shows no difference in accuracy.** ruBert-base minus LoRA in exact match is
  {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.difference|pp}} [{{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.low|pp}}, {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.high|pp}}] points, XLM-R minus LoRA
  {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.difference|pp}} [{{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.low|pp}}, {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.high|pp}}].
- **Speeding up the LLM costs accuracy.** Its fastest engine uses four-bit weights, and there ruBert-base
  is ahead: the difference is {{engine_comparisons.rubert-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.difference|pp}} [{{engine_comparisons.rubert-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.low|pp}}, {{engine_comparisons.rubert-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.high|pp}}] points.
- **The LLM can invent a slot value, a tagger cannot.** After full training {{quality.qwen3-0.6b-lora.p100.invented_slots|int}} of
  {{quality.qwen3-0.6b-lora.p100.predicted_slots|int}} values were not in the command; after {{data.subset_sizes.p1|int}} commands it was {{quality.qwen3-0.6b-lora.p1.invented_share|pct}}%. A short
  check in code removes them.

Brackets are bootstrap intervals over the choice of test commands. The price table is one seed.

**Where these conclusions end.** They are about one small LLM, Qwen3-0.6B, on one laptop. A larger model
and a server with an NVIDIA card were not measured; [more on the limits](#limits).

A personal project of December 2026 on open data.

<!-- first screen ends -->

## All scores on the full training set

| Model | Intent accuracy, % | Slot F1, % | Exact match, % |
|---|---|---|---|
| XLM-R base | {{quality.xlm-r-base.p100.intent_accuracy.mean|pct}} | {{quality.xlm-r-base.p100.slot_f1.mean|pct}} | {{quality.xlm-r-base.p100.exact_match.mean|pct}} |
| ruBert-base | {{quality.rubert-base.p100.intent_accuracy.mean|pct}} | {{quality.rubert-base.p100.slot_f1.mean|pct}} | {{quality.rubert-base.p100.exact_match.mean|pct}} |
| rubert-tiny2 | {{quality.rubert-tiny2.p100.intent_accuracy.mean|pct}} | {{quality.rubert-tiny2.p100.slot_f1.mean|pct}} | {{quality.rubert-tiny2.p100.exact_match.mean|pct}} |
| Qwen3-0.6B + LoRA | {{quality.qwen3-0.6b-lora-validated.p100.intent_accuracy.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p100.slot_f1.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p100.exact_match.mean|pct}} |

Intervals, every engine and fifty errors read one by one are in the [report](docs/report.md).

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

## Limits

- **A larger LLM was not trained.** Qwen3-1.7B may be more accurate with little data, and nothing here
  says by how much. Expect it to be slower than the small one on the same machine.
- **No NVIDIA server was measured.** All times are from one laptop, one request at a time. The order of
  the models is clear from it; the exact milliseconds will differ elsewhere.
- The code for both is written: [gpu/t4.py](gpu/t4.py) trains Qwen3-1.7B and times every model on one
  T4. It was rehearsed on stand-in results and has never run on a card, so no number here comes from it.
- **No real speech.** MASSIVE commands are typed text; recognition errors and noise were not tested.
- **Light tuning.** Only the learning rate and, on the smallest set, the length of training were
  searched, with one seed.

## Data and licences

[MASSIVE](https://github.com/alexa/massive) 1.1 by Amazon (FitzGerald et al.,
[arXiv](https://arxiv.org/abs/2204.08582)), licence
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The ru-RU part is used unchanged and is
downloaded by the code, not stored here.
