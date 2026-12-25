# Report: encoders against Qwen3-0.6B with LoRA on Russian commands

This page holds the details behind the README: what was run, how it was scored, what the gate
measured, the full tables, and fifty errors read by hand. Every result is filled in from
`results/results.json` by `make results`.

## The question

A voice assistant has to turn a command such as «разбуди меня в пять утра» into an intent
(`alarm_set`) and slots (`time: пять утра`). A fine-tuned encoder tags the words. A small
language model with a LoRA adapter writes the answer as text. When is the second one worth it, if
accuracy, labelled data, latency and memory all count?

## Data

[MASSIVE](https://github.com/alexa/massive) 1.1, the ru-RU part, with its own splits:
{{data.train|int}} commands to train, {{data.dev|int}} for development, {{data.test|int}} to test,
{{data.intents|int}} intents and {{data.slot_types|int}} slot types. The code checks the SHA-256 of
the archive and the size of every split.

- {{data.test_texts_seen_in_train|int}} test commands also occur, word for word, in the training part.
  The splits are the official ones and were left as they are. The table «Without repeated commands»
  below shows the scores without them.
- The smaller training sets are nested: the 1% set is inside the 10% set, and so on. They are
  stratified by intent, made once with a fixed seed, and are the same for every model. The smallest
  has {{data.subset_sizes.p1|int}} commands and only {{data.subset_intents.p1|int}} of the
  {{data.intents|int}} intents, so no model can be perfect there.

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
There is no early stopping, and the last weights are the result. The test set was not used for any
choice.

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

Intervals are 95% bootstrap intervals over test commands ({{data.test|int}} of them), on the mean of
the seeds. Differences between two models use a paired bootstrap: both are scored on the same
resampled commands. These intervals do not cover the spread between training seeds; the seed values
are in `results/results.json`.

## The gate: is LoRA affordable on this machine?

The machine is a laptop with 16 GB of memory. Before any training, 50 LoRA steps were timed on real
batches of 16. The rule was fixed in advance: up to 25 minutes per epoch means plan A, three LoRA
seeds; up to 45 minutes, plan B, one seed and the learning curve; above that, a cut-down version.

| Attempt | Mean step, s | Median step, s | Memory held by Metal, GiB | Epoch, minutes | Plan by the rule |
|---|---|---|---|---|---|
| As first written | {{gate.0.mean_step_seconds|text}} | {{gate.0.median_step_seconds|text}} | {{gate.0.peak_gpu_gib|text}} | {{gate.0.epoch_minutes|text}} | {{gate.0.plan|text}} |
| Cache bounded, widths rounded up to 8 | {{gate.1.mean_step_seconds|text}} | {{gate.1.median_step_seconds|text}} | {{gate.1.peak_gpu_gib|text}} | {{gate.1.epoch_minutes|text}} | {{gate.1.plan|text}} |

The first attempt said «cut-down». Its mean step was several times its median, which is what a
machine that swaps looks like. PyTorch on Metal keeps the memory of old batches for reuse, and
batches came in many widths, so it kept more and more. The second attempt releases that cache above
a limit and rounds batch widths up to a multiple of 8. A try with batches of
{{gate.2.batch_size|text}}, made between the two, was stopped after
{{gate.2.stopped_after_minutes|text}} minutes without finishing its {{gate.2.steps|text}} steps, so
batches of {{gate.1.batch_size|text}} stayed.

Both rows were timed while other programs were using the same memory, and not the same programs, so
the table does not show how much of the gain comes from the change alone. The change does not touch
what the model learns, apart from rounding in padded batches. **Plan A was chosen.**

## Results on the full training set, %

Mean over seeds, with the 95% interval over test commands.

| Model | Seeds | Intent accuracy | Slot F1 | Exact match | Invented slots |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | {{quality.tfidf-logreg.p100.seeds|int}} | {{quality.tfidf-logreg.p100.intent_accuracy.mean|pct}} [{{quality.tfidf-logreg.p100.intent_accuracy.low|pct}}, {{quality.tfidf-logreg.p100.intent_accuracy.high|pct}}] | – | – | – |
| rubert-tiny2 | {{quality.rubert-tiny2.p100.seeds|int}} | {{quality.rubert-tiny2.p100.intent_accuracy.mean|pct}} [{{quality.rubert-tiny2.p100.intent_accuracy.low|pct}}, {{quality.rubert-tiny2.p100.intent_accuracy.high|pct}}] | {{quality.rubert-tiny2.p100.slot_f1.mean|pct}} [{{quality.rubert-tiny2.p100.slot_f1.low|pct}}, {{quality.rubert-tiny2.p100.slot_f1.high|pct}}] | {{quality.rubert-tiny2.p100.exact_match.mean|pct}} [{{quality.rubert-tiny2.p100.exact_match.low|pct}}, {{quality.rubert-tiny2.p100.exact_match.high|pct}}] | {{quality.rubert-tiny2.p100.invented_slots|int}} of {{quality.rubert-tiny2.p100.predicted_slots|int}} |
| ruBert-base | {{quality.rubert-base.p100.seeds|int}} | {{quality.rubert-base.p100.intent_accuracy.mean|pct}} [{{quality.rubert-base.p100.intent_accuracy.low|pct}}, {{quality.rubert-base.p100.intent_accuracy.high|pct}}] | {{quality.rubert-base.p100.slot_f1.mean|pct}} [{{quality.rubert-base.p100.slot_f1.low|pct}}, {{quality.rubert-base.p100.slot_f1.high|pct}}] | {{quality.rubert-base.p100.exact_match.mean|pct}} [{{quality.rubert-base.p100.exact_match.low|pct}}, {{quality.rubert-base.p100.exact_match.high|pct}}] | {{quality.rubert-base.p100.invented_slots|int}} of {{quality.rubert-base.p100.predicted_slots|int}} |
| XLM-R base | {{quality.xlm-r-base.p100.seeds|int}} | {{quality.xlm-r-base.p100.intent_accuracy.mean|pct}} [{{quality.xlm-r-base.p100.intent_accuracy.low|pct}}, {{quality.xlm-r-base.p100.intent_accuracy.high|pct}}] | {{quality.xlm-r-base.p100.slot_f1.mean|pct}} [{{quality.xlm-r-base.p100.slot_f1.low|pct}}, {{quality.xlm-r-base.p100.slot_f1.high|pct}}] | {{quality.xlm-r-base.p100.exact_match.mean|pct}} [{{quality.xlm-r-base.p100.exact_match.low|pct}}, {{quality.xlm-r-base.p100.exact_match.high|pct}}] | {{quality.xlm-r-base.p100.invented_slots|int}} of {{quality.xlm-r-base.p100.predicted_slots|int}} |
| Qwen3-0.6B + LoRA, as generated | {{quality.qwen3-0.6b-lora.p100.seeds|int}} | {{quality.qwen3-0.6b-lora.p100.intent_accuracy.mean|pct}} [{{quality.qwen3-0.6b-lora.p100.intent_accuracy.low|pct}}, {{quality.qwen3-0.6b-lora.p100.intent_accuracy.high|pct}}] | {{quality.qwen3-0.6b-lora.p100.slot_f1.mean|pct}} [{{quality.qwen3-0.6b-lora.p100.slot_f1.low|pct}}, {{quality.qwen3-0.6b-lora.p100.slot_f1.high|pct}}] | {{quality.qwen3-0.6b-lora.p100.exact_match.mean|pct}} [{{quality.qwen3-0.6b-lora.p100.exact_match.low|pct}}, {{quality.qwen3-0.6b-lora.p100.exact_match.high|pct}}] | {{quality.qwen3-0.6b-lora.p100.invented_slots|int}} of {{quality.qwen3-0.6b-lora.p100.predicted_slots|int}} |
| Qwen3-0.6B + LoRA, validated | {{quality.qwen3-0.6b-lora-validated.p100.seeds|int}} | {{quality.qwen3-0.6b-lora-validated.p100.intent_accuracy.mean|pct}} [{{quality.qwen3-0.6b-lora-validated.p100.intent_accuracy.low|pct}}, {{quality.qwen3-0.6b-lora-validated.p100.intent_accuracy.high|pct}}] | {{quality.qwen3-0.6b-lora-validated.p100.slot_f1.mean|pct}} [{{quality.qwen3-0.6b-lora-validated.p100.slot_f1.low|pct}}, {{quality.qwen3-0.6b-lora-validated.p100.slot_f1.high|pct}}] | {{quality.qwen3-0.6b-lora-validated.p100.exact_match.mean|pct}} [{{quality.qwen3-0.6b-lora-validated.p100.exact_match.low|pct}}, {{quality.qwen3-0.6b-lora-validated.p100.exact_match.high|pct}}] | {{quality.qwen3-0.6b-lora-validated.p100.invented_slots|int}} of {{quality.qwen3-0.6b-lora-validated.p100.predicted_slots|int}} |

### Without repeated commands

The same models on the test commands whose text does not occur in the training part.

| Model | Intent accuracy | Slot F1 | Exact match |
|---|---|---|---|
| TF-IDF + logistic regression | {{quality.tfidf-logreg.p100_unseen_texts.intent_accuracy.mean|pct}} [{{quality.tfidf-logreg.p100_unseen_texts.intent_accuracy.low|pct}}, {{quality.tfidf-logreg.p100_unseen_texts.intent_accuracy.high|pct}}] | – | – |
| rubert-tiny2 | {{quality.rubert-tiny2.p100_unseen_texts.intent_accuracy.mean|pct}} [{{quality.rubert-tiny2.p100_unseen_texts.intent_accuracy.low|pct}}, {{quality.rubert-tiny2.p100_unseen_texts.intent_accuracy.high|pct}}] | {{quality.rubert-tiny2.p100_unseen_texts.slot_f1.mean|pct}} [{{quality.rubert-tiny2.p100_unseen_texts.slot_f1.low|pct}}, {{quality.rubert-tiny2.p100_unseen_texts.slot_f1.high|pct}}] | {{quality.rubert-tiny2.p100_unseen_texts.exact_match.mean|pct}} [{{quality.rubert-tiny2.p100_unseen_texts.exact_match.low|pct}}, {{quality.rubert-tiny2.p100_unseen_texts.exact_match.high|pct}}] |
| ruBert-base | {{quality.rubert-base.p100_unseen_texts.intent_accuracy.mean|pct}} [{{quality.rubert-base.p100_unseen_texts.intent_accuracy.low|pct}}, {{quality.rubert-base.p100_unseen_texts.intent_accuracy.high|pct}}] | {{quality.rubert-base.p100_unseen_texts.slot_f1.mean|pct}} [{{quality.rubert-base.p100_unseen_texts.slot_f1.low|pct}}, {{quality.rubert-base.p100_unseen_texts.slot_f1.high|pct}}] | {{quality.rubert-base.p100_unseen_texts.exact_match.mean|pct}} [{{quality.rubert-base.p100_unseen_texts.exact_match.low|pct}}, {{quality.rubert-base.p100_unseen_texts.exact_match.high|pct}}] |
| XLM-R base | {{quality.xlm-r-base.p100_unseen_texts.intent_accuracy.mean|pct}} [{{quality.xlm-r-base.p100_unseen_texts.intent_accuracy.low|pct}}, {{quality.xlm-r-base.p100_unseen_texts.intent_accuracy.high|pct}}] | {{quality.xlm-r-base.p100_unseen_texts.slot_f1.mean|pct}} [{{quality.xlm-r-base.p100_unseen_texts.slot_f1.low|pct}}, {{quality.xlm-r-base.p100_unseen_texts.slot_f1.high|pct}}] | {{quality.xlm-r-base.p100_unseen_texts.exact_match.mean|pct}} [{{quality.xlm-r-base.p100_unseen_texts.exact_match.low|pct}}, {{quality.xlm-r-base.p100_unseen_texts.exact_match.high|pct}}] |
| Qwen3-0.6B + LoRA, as generated | {{quality.qwen3-0.6b-lora.p100_unseen_texts.intent_accuracy.mean|pct}} [{{quality.qwen3-0.6b-lora.p100_unseen_texts.intent_accuracy.low|pct}}, {{quality.qwen3-0.6b-lora.p100_unseen_texts.intent_accuracy.high|pct}}] | {{quality.qwen3-0.6b-lora.p100_unseen_texts.slot_f1.mean|pct}} [{{quality.qwen3-0.6b-lora.p100_unseen_texts.slot_f1.low|pct}}, {{quality.qwen3-0.6b-lora.p100_unseen_texts.slot_f1.high|pct}}] | {{quality.qwen3-0.6b-lora.p100_unseen_texts.exact_match.mean|pct}} [{{quality.qwen3-0.6b-lora.p100_unseen_texts.exact_match.low|pct}}, {{quality.qwen3-0.6b-lora.p100_unseen_texts.exact_match.high|pct}}] |
| Qwen3-0.6B + LoRA, validated | {{quality.qwen3-0.6b-lora-validated.p100_unseen_texts.intent_accuracy.mean|pct}} [{{quality.qwen3-0.6b-lora-validated.p100_unseen_texts.intent_accuracy.low|pct}}, {{quality.qwen3-0.6b-lora-validated.p100_unseen_texts.intent_accuracy.high|pct}}] | {{quality.qwen3-0.6b-lora-validated.p100_unseen_texts.slot_f1.mean|pct}} [{{quality.qwen3-0.6b-lora-validated.p100_unseen_texts.slot_f1.low|pct}}, {{quality.qwen3-0.6b-lora-validated.p100_unseen_texts.slot_f1.high|pct}}] | {{quality.qwen3-0.6b-lora-validated.p100_unseen_texts.exact_match.mean|pct}} [{{quality.qwen3-0.6b-lora-validated.p100_unseen_texts.exact_match.low|pct}}, {{quality.qwen3-0.6b-lora-validated.p100_unseen_texts.exact_match.high|pct}}] |

### Differences, percentage points

Paired bootstrap on the full training set; an interval that leaves out zero is a difference larger
than the choice of test commands explains.

| Comparison | Intent accuracy | Slot F1 | Exact match |
|---|---|---|---|
| XLM-R base minus LoRA, validated | {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.intent_accuracy.difference|pp}} [{{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.intent_accuracy.low|pp}}, {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.intent_accuracy.high|pp}}] | {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.slot_f1.difference|pp}} [{{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.slot_f1.low|pp}}, {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.slot_f1.high|pp}}] | {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.difference|pp}} [{{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.low|pp}}, {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.high|pp}}] |
| ruBert-base minus LoRA, validated | {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.intent_accuracy.difference|pp}} [{{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.intent_accuracy.low|pp}}, {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.intent_accuracy.high|pp}}] | {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.slot_f1.difference|pp}} [{{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.slot_f1.low|pp}}, {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.slot_f1.high|pp}}] | {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.difference|pp}} [{{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.low|pp}}, {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.high|pp}}] |
| rubert-tiny2 minus LoRA, validated | {{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p100.intent_accuracy.difference|pp}} [{{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p100.intent_accuracy.low|pp}}, {{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p100.intent_accuracy.high|pp}}] | {{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p100.slot_f1.difference|pp}} [{{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p100.slot_f1.low|pp}}, {{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p100.slot_f1.high|pp}}] | {{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p100.exact_match.difference|pp}} [{{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p100.exact_match.low|pp}}, {{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p100.exact_match.high|pp}}] |
| XLM-R base minus ruBert-base | {{comparisons.xlm-r-base_minus_rubert-base.p100.intent_accuracy.difference|pp}} [{{comparisons.xlm-r-base_minus_rubert-base.p100.intent_accuracy.low|pp}}, {{comparisons.xlm-r-base_minus_rubert-base.p100.intent_accuracy.high|pp}}] | {{comparisons.xlm-r-base_minus_rubert-base.p100.slot_f1.difference|pp}} [{{comparisons.xlm-r-base_minus_rubert-base.p100.slot_f1.low|pp}}, {{comparisons.xlm-r-base_minus_rubert-base.p100.slot_f1.high|pp}}] | {{comparisons.xlm-r-base_minus_rubert-base.p100.exact_match.difference|pp}} [{{comparisons.xlm-r-base_minus_rubert-base.p100.exact_match.low|pp}}, {{comparisons.xlm-r-base_minus_rubert-base.p100.exact_match.high|pp}}] |
| LoRA: validated minus as generated | {{comparisons.qwen3-0.6b-lora-validated_minus_qwen3-0.6b-lora.p100.intent_accuracy.difference|pp}} [{{comparisons.qwen3-0.6b-lora-validated_minus_qwen3-0.6b-lora.p100.intent_accuracy.low|pp}}, {{comparisons.qwen3-0.6b-lora-validated_minus_qwen3-0.6b-lora.p100.intent_accuracy.high|pp}}] | {{comparisons.qwen3-0.6b-lora-validated_minus_qwen3-0.6b-lora.p100.slot_f1.difference|pp}} [{{comparisons.qwen3-0.6b-lora-validated_minus_qwen3-0.6b-lora.p100.slot_f1.low|pp}}, {{comparisons.qwen3-0.6b-lora-validated_minus_qwen3-0.6b-lora.p100.slot_f1.high|pp}}] | {{comparisons.qwen3-0.6b-lora-validated_minus_qwen3-0.6b-lora.p100.exact_match.difference|pp}} [{{comparisons.qwen3-0.6b-lora-validated_minus_qwen3-0.6b-lora.p100.exact_match.low|pp}}, {{comparisons.qwen3-0.6b-lora-validated_minus_qwen3-0.6b-lora.p100.exact_match.high|pp}}] |

## How much labelled data each model needs

![Exact match against the number of training commands](img/learning-curve.en.png)

| Exact match, % | {{data.subset_sizes.p1|int}} commands | {{data.subset_sizes.p10|int}} commands | {{data.subset_sizes.p30|int}} commands | {{data.subset_sizes.p100|int}} commands |
|---|---|---|---|---|
| rubert-tiny2 | {{quality.rubert-tiny2.p1.exact_match.mean|pct}} | {{quality.rubert-tiny2.p10.exact_match.mean|pct}} | {{quality.rubert-tiny2.p30.exact_match.mean|pct}} | {{quality.rubert-tiny2.p100.exact_match.mean|pct}} |
| ruBert-base | {{quality.rubert-base.p1.exact_match.mean|pct}} | {{quality.rubert-base.p10.exact_match.mean|pct}} | {{quality.rubert-base.p30.exact_match.mean|pct}} | {{quality.rubert-base.p100.exact_match.mean|pct}} |
| XLM-R base | {{quality.xlm-r-base.p1.exact_match.mean|pct}} | {{quality.xlm-r-base.p10.exact_match.mean|pct}} | {{quality.xlm-r-base.p30.exact_match.mean|pct}} | {{quality.xlm-r-base.p100.exact_match.mean|pct}} |
| Qwen3-0.6B + LoRA, as generated | {{quality.qwen3-0.6b-lora.p1.exact_match.mean|pct}} | {{quality.qwen3-0.6b-lora.p10.exact_match.mean|pct}} | {{quality.qwen3-0.6b-lora.p30.exact_match.mean|pct}} | {{quality.qwen3-0.6b-lora.p100.exact_match.mean|pct}} |
| Qwen3-0.6B + LoRA, validated | {{quality.qwen3-0.6b-lora-validated.p1.exact_match.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p10.exact_match.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p30.exact_match.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p100.exact_match.mean|pct}} |
