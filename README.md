# Fine-tuned encoder or a small LLM with LoRA for Russian commands?

*[Русская версия](README.ru.md)*

A voice assistant turns «разбуди меня в пять утра» into an intent (`alarm_set`) and slots
(`time: пять утра`). A fine-tuned encoder tags the words; a small language model with a LoRA adapter
writes the answer as text. This project measures when the second one is worth it: accuracy, labelled
data, latency, memory and invented values, on the Russian part of the open MASSIVE dataset.

**Answer: only when labelled commands are very few.** With 115 of them LoRA is clearly ahead, with
1,151 its lead over the better encoder is about a point and no longer certain, and with all 11,514 it is gone. The encoder is also many times
faster, even on the same GPU.

| Exact match, %, by training commands | 115 | 1,151 | 3,454 | 11,514 |
|---|---|---|---|---|
| XLM-R base | 25.4 | 53.3 | 61.3 | 67.9 |
| ruBert-base | 23.0 | 54.1 | 62.3 | 67.1 |
| Qwen3-0.6B + LoRA | 30.0 | 55.2 | 62.5 | 67.1 |

Exact match means that the intent and every slot are right. Each number is the mean of
3 training seeds on 2,974 test commands.

**The price of one request**, on one laptop (Apple M5, 16 GB):

| Model | Engine | Median | 95th percentile | Exact match, % | Peak memory |
|---|---|---|---|---|---|
| ruBert-base | ONNX int8, CPU | 2.3 ms | 3.7 ms | 67.6 | 0.7 GiB |
| ruBert-base | PyTorch, GPU | 4.7 ms | 5.4 ms | 67.2 | 2.1 GiB |
| XLM-R base | ONNX int8, CPU | 2.7 ms | 3.9 ms | 66.7 | 1.1 GiB |
| rubert-tiny2 | ONNX int8, CPU | 0.3 ms | 0.4 ms | 61.9 | 0.4 GiB |
| Qwen3-0.6B + LoRA | MLX 4-bit, GPU | 49 ms | 106 ms | 65.7 | 3.7 GiB |
| Qwen3-0.6B + LoRA | PyTorch, GPU | 145 ms | 319 ms | 67.4 | 2.9 GiB |

- **With few labels LoRA is ahead.** The better encoder minus LoRA in exact match is
  −4.7 [−5.9, −3.4] points on 115 commands (XLM-R) and
  −1.0 [−2.3, +0.2] on 1,151 (ruBert-base).
- **On the same GPU the encoder is still faster.** In PyTorch ruBert-base answers in
  4.7 ms and LoRA in 145 ms. An encoder reads the command once; the LLM
  writes its answer token by token. On a CPU ruBert-base needs only 2.3 ms.
- **With all the data the test shows no difference in accuracy.** ruBert-base minus LoRA in exact match is
  0.0 [−1.0, +1.0] points, XLM-R minus LoRA
  +0.7 [−0.3, +1.7].
- **Speeding up the LLM costs accuracy.** Its fastest engine uses four-bit weights, and there ruBert-base
  is ahead: the difference is +1.9 [+0.5, +3.3] points.
- **The LLM can invent a slot value, a tagger cannot.** After full training 8 of
  8,495 values were not in the command; after 115 commands it was 3.8%. A short
  check in code removes them.

Brackets are bootstrap intervals over the choice of test commands. The price table is one seed.

**Where these conclusions end.** They are about one small LLM, Qwen3-0.6B, on one laptop. A larger model
and a server with an NVIDIA card were not measured; [more on the limits](#limits).

A personal project of December 2026 on open data.

<!-- first screen ends -->

## All scores on the full training set

| Model | Intent accuracy, % | Slot F1, % | Exact match, % |
|---|---|---|---|
| XLM-R base | 88.0 | 75.7 | 67.9 |
| ruBert-base | 87.7 | 76.3 | 67.1 |
| rubert-tiny2 | 86.0 | 70.8 | 61.8 |
| Qwen3-0.6B + LoRA | 87.1 | 76.7 | 67.1 |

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
  a CPU and takes 179 MB on disk.
- **Speed above all:** rubert-tiny2. It answers in 0.3 ms and pays for it in accuracy.
- **Very few labels:** LoRA, if the delay is acceptable. But more labels help far more than the
  choice of model: from 115 to 1,151 commands LoRA goes from 30.0% to 55.2%.
- **No labels at all:** `qwen2.5:3b` with one prompt got
  19.3% exact match on
  300 commands. It leaves out most slots and rewrites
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
