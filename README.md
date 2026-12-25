# Fine-tuned encoder or a small LLM with LoRA for Russian commands?

*[Русская версия](README.ru.md)*

A voice assistant turns «разбуди меня в пять утра» into an intent (`alarm_set`) and slots
(`time: пять утра`). A fine-tuned encoder tags the words; a small language model with a LoRA adapter
writes the answer as text. This project measures when the second one is worth it: accuracy, labelled
data, latency, memory and invented values, on the Russian part of the open MASSIVE dataset.

**Answer: only when labelled commands are very few.** With 115 of them LoRA is clearly
ahead. With 1,151 its lead over the best encoder is about a point, and with all 11,514 it is gone. Meanwhile the
encoder answers in 2.3 ms on a CPU, and the LLM needs 49 ms on a GPU.

| Full training set | Intent accuracy, % | Slot F1, % | Exact match, % | Fastest engine | One request, median | Exact match there, % | Peak memory |
|---|---|---|---|---|---|---|---|
| XLM-R base | 88.0 | 75.7 | 67.9 | ONNX int8, CPU | 2.7 ms | 66.7 | 1.1 GiB |
| ruBert-base | 87.7 | 76.3 | 67.1 | ONNX int8, CPU | 2.3 ms | 67.6 | 0.7 GiB |
| rubert-tiny2 | 86.0 | 70.8 | 61.8 | ONNX int8, CPU | 0.3 ms | 61.9 | 0.4 GiB |
| Qwen3-0.6B + LoRA | 87.1 | 76.7 | 67.1 | MLX 4-bit, GPU | 49 ms | 65.7 | 3.7 GiB |

Quality is the mean of 3 training seeds for each encoder and
3 for LoRA. The last four columns are one seed on one laptop, Apple M5, 16 GB;
the exact match is measured again there, because the fastest engines use smaller weights. All engines
are in the [report](docs/report.md#cost-of-one-request). Brackets below are intervals over the choice of test
commands.

- **Accuracy:** ruBert-base minus LoRA in exact match is
  0.0 points
  [−1.0, +1.0], XLM-R minus LoRA
  +0.7
  [−0.3, +1.7]: no difference this test set can show.
  In the fastest engines ruBert-base is ahead, because four-bit weights cost LoRA accuracy: the
  difference is +1.9 [+0.5, +3.3].
- **Little data is where LoRA wins:** with 115 training commands it gets
  30.0% exact match and the best encoder, XLM-R, 25.4%. With 1,151, ruBert-base
  minus LoRA is −1.0 [−2.3, +0.2] points and XLM-R minus LoRA −1.8 [−3.0, −0.7].
- **Invented values:** LoRA wrote 8 slot values out of
  8,495 that are not in the command. A few lines of code
  catch them. With 115 training commands it was 3.8% of its values. An encoder cannot invent any.
- **Not done:** a larger LLM (Qwen3-1.7B) and a CUDA server with vLLM, for which a
  [script](kaggle/qwen3_1p7b_lora_vllm.py) is ready but was not run; real speech and recognition errors; a wide search of settings (only the
  learning rate and, on the smallest set, the length of training were searched, with one seed).

Training was planned after a timed trial: LoRA fitted into the time limit, so plan A was used, the full
one with 3 LoRA seeds. This is a personal project of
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

## Data and licences

[MASSIVE](https://github.com/alexa/massive) 1.1 by Amazon (FitzGerald et al.,
[arXiv](https://arxiv.org/abs/2204.08582)), licence
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The ru-RU part is used unchanged and is
downloaded by the code, not stored here. The code is under the [MIT licence](LICENSE).
