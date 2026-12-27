# Report: encoders against Qwen3-0.6B with LoRA on Russian commands

This page holds the details behind the README: what was run, how it was scored, what the gate
measured, the full tables, and fifty errors read one by one. Every result is filled in from
`results/results.json` by `make results`.

## The question

A voice assistant has to turn a command such as «разбуди меня в пять утра» into an intent
(`alarm_set`) and slots (`time: пять утра`). A fine-tuned encoder tags the words. A small
language model with a LoRA adapter writes the answer as text. When is the second one worth it, if
accuracy, labelled data, latency and memory all count?

## Data

[MASSIVE](https://github.com/alexa/massive) 1.1, the ru-RU part, with its own splits:
11,514 commands to train, 2,033 for development, 2,974 to test,
60 intents and 55 slot types. The code checks the SHA-256 of
the archive and the size of every split.

- 208 test commands also occur, word for word, in the training part.
  The splits are the official ones and were left as they are. The table «Without repeated commands»
  below shows the scores without them.
- The smaller training sets are nested: the 1% set is inside the 10% set, and so on. They are
  stratified by intent, made once with a fixed seed, and are the same for every model. The smallest
  has 115 commands and only 52 of the
  60 intents, so no model can be perfect there.

## Models

| Model | How it answers | Trained part |
|---|---|---|
| TF-IDF + logistic regression | intent only, no slots | all of it; the floor of the comparison |
| rubert-tiny2, ruBert-base, XLM-R base | intent from the first position, a BIO tag for each word | the whole network |
| Qwen3-0.6B + LoRA | writes `intent \| slot: value` | a rank 16 adapter (`peft`) |
| qwen2.5:3b, no training | JSON under a schema with all intent and slot names | nothing |

The learning rate of each trained model was picked on the development set, with 10% of the training
data and one seed, by one rule for the encoders and the language model: three values first, then
further values beyond the edge for as long as the best one sits there. Every value tried is in
`results/results.json` under `sweeps`.
There is no early stopping, and the last weights are the result.

The length of training on the smallest set was first set by hand. The first results showed XLM-R
marking far too few slots there, a sign that it had stopped too early, which would have flattered the
language model. So the length was then searched for every model on the development set by the same
edge rule: doubled or halved for as long as the best one sits at an edge. The smallest set was trained
again with the lengths found. On 1,151 commands twice the length was tried for every model: exact match on
the development set rose by 0.3 points for rubert-tiny2 and fell for the other three, so the lengths
there stayed. The choice was made on the development set only, but the first test
scores had been seen by then.

`ai-forever/ruBert-base` is a cased model that ships without tokenizer settings. With the default
ones its input is lowercased and «й» and «ё» lose their marks, which changes almost half of the
commands. The config switches that off, and a test guards it.

## Scoring

One scorer reads every model's answer.

- **Intent accuracy:** the share of commands with the right intent.
- **Slot F1:** a slot counts when both its type and its value are right. The values of one command
  are compared as a multiset, so the order does not matter.
- **Exact match:** the intent and all slots are right.
- **Invented slot:** a value that is not a run of whole words of the command, or is used more times
  than the command holds it. It is a false positive in slot F1.

A tagger cannot invent a value, because it only marks words that are there. A generator can. The
**validator** is a few lines of code that drop invented values and unknown slot types from the
generated answer. Rows marked «validated» are after it.

Intervals are 95% bootstrap intervals over test commands (2,974 of them), on the mean of
the seeds. Differences between two models use a paired bootstrap: both are scored on the same
resampled commands. These intervals do not cover the spread between training seeds; the seed values
are in `results/results.json`.

## The gate: is LoRA affordable on this machine?

The machine is a laptop with 16 GB of memory. Before any training, 50 LoRA steps were timed on real
batches of 16. The rule was fixed in advance: up to 25 minutes per epoch means plan A, three LoRA
seeds; up to 45 minutes, plan B, one seed and the learning curve; above that, a cut-down version.

| Attempt | Mean step, s | Median step, s | Memory held by Metal, GiB | Epoch, minutes | Plan by the rule |
|---|---|---|---|---|---|
| As first written | 5.453 | 1.202 | 9.35 | 65.4 | cut-down |
| Cache bounded, widths rounded up to 8 | 0.769 | 0.641 | 5.46 | 9.2 | A |

The first attempt said «cut-down». Its mean step was several times its median, which is what a
machine that swaps looks like. PyTorch on Metal keeps the memory of old batches for reuse, and
batches came in many widths, so it kept more and more. The second attempt releases that cache above
a limit and rounds batch widths up to a multiple of 8. A try with batches of
32, made between the two, was stopped after
80 minutes without finishing its 50 steps, so
batches of 16 stayed.

Both rows were timed while other programs were using the same memory, and not the same programs, so
the table does not show how much of the gain comes from the change alone. The change does not touch
what the model learns, apart from rounding in padded batches. **Plan A was chosen.**

## Results on the full training set, %

Mean over seeds, with the 95% interval over test commands.

| Model | Seeds | Intent accuracy | Slot F1 | Exact match | Invented slots |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 1 | 83.2 [81.8, 84.5] | – | – | – |
| rubert-tiny2 | 3 | 86.0 [84.8, 87.2] | 70.8 [69.2, 72.3] | 61.8 [60.2, 63.5] | 0 of 9,186 |
| ruBert-base | 3 | 87.7 [86.6, 88.8] | 76.3 [74.8, 77.7] | 67.1 [65.5, 68.7] | 0 of 8,819 |
| XLM-R base | 3 | 88.0 [86.9, 89.1] | 75.7 [74.2, 77.2] | 67.9 [66.3, 69.4] | 0 of 8,986 |
| Qwen3-0.6B + LoRA, as generated | 3 | 87.1 [86.0, 88.2] | 76.7 [75.3, 78.0] | 67.1 [65.5, 68.6] | 8 of 8,495 |
| Qwen3-0.6B + LoRA, validated | 3 | 87.1 [86.0, 88.2] | 76.7 [75.3, 78.1] | 67.1 [65.5, 68.6] | 0 of 8,485 |

### Without repeated commands

The same models on the test commands whose text does not occur in the training part.

| Model | Intent accuracy | Slot F1 | Exact match |
|---|---|---|---|
| TF-IDF + logistic regression | 82.2 [80.8, 83.6] | – | – |
| rubert-tiny2 | 85.3 [84.1, 86.6] | 70.1 [68.4, 71.8] | 59.9 [58.1, 61.6] |
| ruBert-base | 87.1 [86.0, 88.3] | 75.8 [74.3, 77.3] | 65.6 [63.9, 67.2] |
| XLM-R base | 87.5 [86.3, 88.6] | 75.4 [73.8, 77.0] | 66.5 [64.9, 68.2] |
| Qwen3-0.6B + LoRA, as generated | 86.5 [85.3, 87.6] | 76.2 [74.8, 77.7] | 65.6 [64.1, 67.3] |
| Qwen3-0.6B + LoRA, validated | 86.5 [85.3, 87.6] | 76.3 [74.8, 77.7] | 65.7 [64.1, 67.3] |

### Differences, percentage points

Paired bootstrap on the full training set; an interval that leaves out zero is a difference larger
than the choice of test commands explains.

| Comparison | Intent accuracy | Slot F1 | Exact match |
|---|---|---|---|
| XLM-R base minus LoRA, validated | +0.9 [+0.2, +1.6] | −1.0 [−1.9, 0.0] | +0.7 [−0.3, +1.7] |
| ruBert-base minus LoRA, validated | +0.6 [−0.1, +1.3] | −0.5 [−1.4, +0.5] | 0.0 [−1.0, +1.0] |
| rubert-tiny2 minus LoRA, validated | −1.1 [−1.9, −0.3] | −5.9 [−7.1, −4.8] | −5.3 [−6.5, −4.1] |
| XLM-R base minus ruBert-base | +0.3 [−0.4, +1.0] | −0.5 [−1.4, +0.4] | +0.8 [−0.2, +1.7] |
| LoRA: validated minus as generated | 0.0 [0.0, 0.0] | 0.0 [0.0, +0.1] | 0.0 [0.0, 0.0] |

## How much labelled data each model needs

![Exact match against the number of training commands](img/learning-curve.en.png)

| Exact match, % | 115 commands | 1,151 commands | 3,454 commands | 11,514 commands |
|---|---|---|---|---|
| rubert-tiny2 | 21.7 | 45.7 | 54.5 | 61.8 |
| ruBert-base | 23.0 | 54.1 | 62.3 | 67.1 |
| XLM-R base | 25.4 | 53.3 | 61.3 | 67.9 |
| Qwen3-0.6B + LoRA, as generated | 28.7 | 54.8 | 62.4 | 67.1 |
| Qwen3-0.6B + LoRA, validated | 30.0 | 55.2 | 62.5 | 67.1 |

Exact match of an encoder minus LoRA after the validator, percentage points, paired bootstrap:

| Encoder | 115 commands | 1,151 commands | 3,454 commands | 11,514 commands |
|---|---|---|---|---|
| rubert-tiny2 | −8.3 [−9.7, −7.0] | −9.4 [−10.8, −8.0] | −8.0 [−9.4, −6.6] | −5.3 [−6.5, −4.1] |
| ruBert-base | −7.0 [−8.4, −5.7] | −1.0 [−2.3, +0.2] | −0.3 [−1.4, +0.9] | 0.0 [−1.0, +1.0] |
| XLM-R base | −4.7 [−5.9, −3.4] | −1.8 [−3.0, −0.7] | −1.3 [−2.4, −0.2] | +0.7 [−0.3, +1.7] |

With less data LoRA also invents more. Slot values that are not in the command, before the validator, all
seeds together:

|  | 115 commands | 1,151 commands | 3,454 commands | 11,514 commands |
|---|---|---|---|---|
| Invented values | 326 of 8,623 | 59 of 8,613 | 20 of 8,430 | 8 of 8,495 |
| Share, % | 3.78 | 0.69 | 0.24 | 0.09 |

## Cost of one request

One engine at a time, with no other test or training running (Apple M5, 16 GB). A request is text in, checked answer out, with
tokenizing and the validator inside the timer. The first two columns come from 300 single requests sent one
after another; requests per second from the whole test set in batches of 32, except for vLLM, which gets
all commands at once and makes its own batches.

| Model | Engine | Median, ms | 95th percentile, ms | Requests per second | Peak memory, GiB | Weights, MB | Exact match, % | Load average | Pages read from swap |
|---|---|---|---|---|---|---|---|---|---|
| rubert-tiny2 | PyTorch, CPU | 0.8 | 0.8 | 8,506 | 0.5 | 117 | 61.9 | 2.6 | 4 |
| rubert-tiny2 | ONNX int8, CPU | 0.3 | 0.4 | 5,193 | 0.4 | 29 | 61.9 | 2.7 | 0 |
| rubert-tiny2 | PyTorch, GPU | 1.7 | 1.9 | 4,070 | 1.6 | 117 | 61.9 | 2.5 | 16 |
| ruBert-base | PyTorch, CPU | 11 | 12 | 512 | 1.2 | 711 | 67.2 | 2.6 | 32 |
| ruBert-base | ONNX int8, CPU | 2.3 | 3.7 | 539 | 0.7 | 179 | 67.6 | 2.6 | 8 |
| ruBert-base | PyTorch, GPU | 4.7 | 5.4 | 1,086 | 2.1 | 711 | 67.2 | 2.7 | 36 |
| XLM-R base | PyTorch, CPU | 11 | 11 | 419 | 1.8 | 1,110 | 67.6 | 3.2 | 28 |
| XLM-R base | ONNX int8, CPU | 2.7 | 3.9 | 426 | 1.1 | 278 | 66.7 | 3.3 | 12 |
| XLM-R base | PyTorch, GPU | 5.0 | 5.4 | 865 | 2.9 | 1,110 | 67.6 | 3.3 | 4 |
| Qwen3-0.6B + LoRA | PyTorch, GPU | 145 | 319 | 45 | 2.9 | 1,192 | 67.4 | 3.4 | 4,971 |
| Qwen3-0.6B + LoRA | MLX, 4-bit weights, GPU | 49 | 106 | 46 | 3.7 | 335 | 65.7 | 2.1 | 2,920 |
| Qwen3-0.6B + LoRA | vLLM-Metal, GPU | 127 | 286 | 149 | 3.2 | 1,192 | 67.3 | 2.7 | 4,792 |

- All rows are seed 0. Exact match is measured again in each engine, so it shows what the smaller
  weights cost.
- «Pages read from swap» counts the whole system during the test. A page is 16 KB, so even the
  largest value is under 100 MB over minutes of work.
- Peak memory is the footprint of the process and includes the caches of the engine. MLX runs with a
  1 GiB cache limit; without one its cache pushed the peak several times higher. vLLM reserves a pool of the size it is
  given, so its number is a setting rather than a need.
- vLLM pays off when many requests come at once: 149 per second against 46 for MLX and
  45 for PyTorch. ruBert-base on the CPU still serves 539. A CUDA server was not measured.

The fastest engines use smaller weights, and that is not free for LoRA. Differences in exact match
between the answers given during these tests, percentage points, paired bootstrap, seed 0:

| Comparison | Exact match |
|---|---|
| ruBert-base ONNX int8 minus LoRA MLX 4-bit | +1.9 [+0.5, +3.3] |
| XLM-R base ONNX int8 minus LoRA MLX 4-bit | +1.0 [−0.3, +2.4] |
| rubert-tiny2 ONNX int8 minus LoRA MLX 4-bit | −3.8 [−5.3, −2.3] |
| LoRA PyTorch minus LoRA MLX 4-bit | +1.7 [+0.9, +2.5] |

![Time of one request, median and 95th percentile](img/cost.en.png)

## A larger model without training

`qwen2.5:3b` through ollama got the names of all intents and slots, a JSON schema, and the instruction
to copy the words exactly. It answered a fixed sample of 300 test commands. The other rows are the trained
models on the same commands.

| Model | Intent accuracy | Slot F1 | Exact match | Invented slots |
|---|---|---|---|---|
| qwen2.5:3b, no training | 60.0 | 5.9 | 19.3 | 49 of 94 |
| qwen2.5:3b, no training, validated | 60.0 | 6.7 | 19.3 | 0 of 45 |
| Qwen3-0.6B + LoRA, validated | 89.9 | 77.2 | 65.4 | 0 of 920 |
| ruBert-base | 89.7 | 77.0 | 65.9 | 0 of 935 |
| XLM-R base | 89.2 | 75.2 | 66.2 | 0 of 971 |

Its slot score is low mainly because it leaves slots out: it filled
94 where the reference has 311. Of those it did fill, about half are not words of the command,
often a rewritten form: «08:00» for «восемь утра», «томск» for «томске». The task asks for the words
of the command, so these count as errors. One prompt was tried, without examples; a better one may do
better.

## Against the MASSIVE paper

The authors of the dataset report XLM-R base on ru-RU (arXiv 2204.08582, Tables 7, 8 and 9).

| | Intent accuracy | Slot F1 | Exact match |
|---|---|---|---|
| Paper | 87.2 | 74.9 | 66.2 |
| Here, mean of the seeds | 88.0 | 75.7 | 67.9 |

The two setups differ: the paper trained one model on all 51 locales and searched over many more
settings, here one model saw Russian only. The paper used version 1.0 of the dataset, this project 1.1.
Slots here are compared by type and value without their position, and the paper may count them another
way, so its slot F1 is the least comparable column. The row is a check that the code is sound, not a claim to
beat the paper.

## Fifty errors read one by one

On 1,192 of the 2,974 test commands at least one of two models is wrong: ruBert-base and LoRA after the
validator, both seed 0 and full training data. A random 50 of them were read. Both models are wrong on
34, only the encoder on 8, only LoRA on 8.

| Main cause | Commands | Example |
|---|---|---|
| The reference is wrong, incomplete or one of several fair readings | 16 | «очистить данные» is labelled `audio_volume_mute` |
| Right words, wrong slot type | 9 | «яндекс go» is a `transport_type`; the encoder split it, LoRA called it an agency |
| A value with a word too many, too few, or split | 7 | «хип хоп девяностых» lost «девяностых» to `time` |
| Wrong intent for a clear command | 7 | «я ненавижу эту песню»: LoRA answered `music_likeness` |
| Too short or too odd to read one way | 6 | «включи», «тема» |
| A slot absent, or one that should not be there | 5 | «какие координаты экватора»: LoRA left out «экватора» |

Each command was read once and given one class, so the counts are a judgement. The largest
class is the labels themselves: part of the gap to a full score cannot be closed by a better model.
The classes are in `results/errors.json`; `python -m runlu.errors` prints the commands with all three
answers.

What an invented slot looks like after full training: «песо» became «песло», and «руслайн» became
«руслайн я в яости». The validator drops both.

## What was not done

- **A larger LLM and an NVIDIA server.** `gpu/t4.py` trains Qwen3-1.7B with LoRA and times every model on
  one T4. It was rehearsed on stand-in results and has never run on a card, so nothing here says how a
  larger model or a server under load behaves.
- **Tuning is light.** For each model one setting was searched at a time, with one seed, on the
  development set: the learning rate on 1,151 commands and the length of training on
  115. LoRA rank, batch size and the length of training on the two larger sets were set once.
- **Speed is from one laptop** with other programs open. The order of the models is clear from it;
  the exact milliseconds will differ elsewhere. All speed rows are seed 0.
- **No real speech.** MASSIVE commands are typed translations. Recognition errors, noise and slang were
  not tested, nor was a command outside the 60 intents.
- **One prompt for the model without training,** no examples in it, and 300 commands instead of the
  whole test set.
- **No constrained decoding.** A grammar that lets the LLM copy only words of the command would remove
  invented values during generation; here they are removed after it.
