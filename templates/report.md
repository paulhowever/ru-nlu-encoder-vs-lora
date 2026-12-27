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
There is no early stopping, and the last weights are the result.

The length of training on the smallest set was first set by hand. The first results showed XLM-R
marking far too few slots there, a sign that it had stopped too early, which would have flattered the
language model. So the length was then searched for every model on the development set by the same
edge rule: doubled or halved for as long as the best one sits at an edge. The smallest set was trained
again with the lengths found. On {{data.subset_sizes.p10|int}} commands twice the length was tried for every model: exact match on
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

Exact match of an encoder minus LoRA after the validator, percentage points, paired bootstrap:

| Encoder | {{data.subset_sizes.p1|int}} commands | {{data.subset_sizes.p10|int}} commands | {{data.subset_sizes.p30|int}} commands | {{data.subset_sizes.p100|int}} commands |
|---|---|---|---|---|
| rubert-tiny2 | {{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p1.exact_match.difference|pp}} [{{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p1.exact_match.low|pp}}, {{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p1.exact_match.high|pp}}] | {{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p10.exact_match.difference|pp}} [{{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p10.exact_match.low|pp}}, {{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p10.exact_match.high|pp}}] | {{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p30.exact_match.difference|pp}} [{{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p30.exact_match.low|pp}}, {{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p30.exact_match.high|pp}}] | {{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p100.exact_match.difference|pp}} [{{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p100.exact_match.low|pp}}, {{comparisons.rubert-tiny2_minus_qwen3-0.6b-lora-validated.p100.exact_match.high|pp}}] |
| ruBert-base | {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p1.exact_match.difference|pp}} [{{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p1.exact_match.low|pp}}, {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p1.exact_match.high|pp}}] | {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.difference|pp}} [{{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.low|pp}}, {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.high|pp}}] | {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p30.exact_match.difference|pp}} [{{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p30.exact_match.low|pp}}, {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p30.exact_match.high|pp}}] | {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.difference|pp}} [{{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.low|pp}}, {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.high|pp}}] |
| XLM-R base | {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p1.exact_match.difference|pp}} [{{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p1.exact_match.low|pp}}, {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p1.exact_match.high|pp}}] | {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.difference|pp}} [{{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.low|pp}}, {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.high|pp}}] | {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p30.exact_match.difference|pp}} [{{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p30.exact_match.low|pp}}, {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p30.exact_match.high|pp}}] | {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.difference|pp}} [{{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.low|pp}}, {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.high|pp}}] |

With less data LoRA also invents more. Slot values that are not in the command, before the validator, all
seeds together:

|  | {{data.subset_sizes.p1|int}} commands | {{data.subset_sizes.p10|int}} commands | {{data.subset_sizes.p30|int}} commands | {{data.subset_sizes.p100|int}} commands |
|---|---|---|---|---|
| Invented values | {{quality.qwen3-0.6b-lora.p1.invented_slots|int}} of {{quality.qwen3-0.6b-lora.p1.predicted_slots|int}} | {{quality.qwen3-0.6b-lora.p10.invented_slots|int}} of {{quality.qwen3-0.6b-lora.p10.predicted_slots|int}} | {{quality.qwen3-0.6b-lora.p30.invented_slots|int}} of {{quality.qwen3-0.6b-lora.p30.predicted_slots|int}} | {{quality.qwen3-0.6b-lora.p100.invented_slots|int}} of {{quality.qwen3-0.6b-lora.p100.predicted_slots|int}} |
| Share, % | {{quality.qwen3-0.6b-lora.p1.invented_share|pct2}} | {{quality.qwen3-0.6b-lora.p10.invented_share|pct2}} | {{quality.qwen3-0.6b-lora.p30.invented_share|pct2}} | {{quality.qwen3-0.6b-lora.p100.invented_share|pct2}} |

## Cost of one request

One engine at a time, with no other test or training running ({{cost.rubert-base-cpu.machine|text}}). A request is text in, checked answer out, with
tokenizing and the validator inside the timer. The first two columns come from {{cost.rubert-base-cpu.single_requests|int}} single requests sent one
after another; requests per second from the whole test set in batches of {{cost.rubert-base-cpu.batch_size|int}}, except for vLLM, which gets
all commands at once and makes its own batches.

| Model | Engine | Median, ms | 95th percentile, ms | Requests per second | Peak memory, GiB | Weights, MB | Exact match, % | Load average | Pages read from swap |
|---|---|---|---|---|---|---|---|---|---|
| rubert-tiny2 | PyTorch, CPU | {{cost.rubert-tiny2-cpu.p50_ms|ms}} | {{cost.rubert-tiny2-cpu.p95_ms|ms}} | {{cost.rubert-tiny2-cpu.requests_per_second|int}} | {{cost.rubert-tiny2-cpu.peak_memory_gib|gib}} | {{cost.rubert-tiny2-cpu.weights_mb|int}} | {{cost.rubert-tiny2-cpu.exact_match|pct}} | {{cost.rubert-tiny2-cpu.load_average_before|gib}} | {{cost.rubert-tiny2-cpu.swapped_in_pages_while_measuring|int}} |
| rubert-tiny2 | ONNX int8, CPU | {{cost.rubert-tiny2-onnx-int8-cpu.p50_ms|ms}} | {{cost.rubert-tiny2-onnx-int8-cpu.p95_ms|ms}} | {{cost.rubert-tiny2-onnx-int8-cpu.requests_per_second|int}} | {{cost.rubert-tiny2-onnx-int8-cpu.peak_memory_gib|gib}} | {{cost.rubert-tiny2-onnx-int8-cpu.weights_mb|int}} | {{cost.rubert-tiny2-onnx-int8-cpu.exact_match|pct}} | {{cost.rubert-tiny2-onnx-int8-cpu.load_average_before|gib}} | {{cost.rubert-tiny2-onnx-int8-cpu.swapped_in_pages_while_measuring|int}} |
| rubert-tiny2 | PyTorch, GPU | {{cost.rubert-tiny2-mps.p50_ms|ms}} | {{cost.rubert-tiny2-mps.p95_ms|ms}} | {{cost.rubert-tiny2-mps.requests_per_second|int}} | {{cost.rubert-tiny2-mps.peak_memory_gib|gib}} | {{cost.rubert-tiny2-mps.weights_mb|int}} | {{cost.rubert-tiny2-mps.exact_match|pct}} | {{cost.rubert-tiny2-mps.load_average_before|gib}} | {{cost.rubert-tiny2-mps.swapped_in_pages_while_measuring|int}} |
| ruBert-base | PyTorch, CPU | {{cost.rubert-base-cpu.p50_ms|ms}} | {{cost.rubert-base-cpu.p95_ms|ms}} | {{cost.rubert-base-cpu.requests_per_second|int}} | {{cost.rubert-base-cpu.peak_memory_gib|gib}} | {{cost.rubert-base-cpu.weights_mb|int}} | {{cost.rubert-base-cpu.exact_match|pct}} | {{cost.rubert-base-cpu.load_average_before|gib}} | {{cost.rubert-base-cpu.swapped_in_pages_while_measuring|int}} |
| ruBert-base | ONNX int8, CPU | {{cost.rubert-base-onnx-int8-cpu.p50_ms|ms}} | {{cost.rubert-base-onnx-int8-cpu.p95_ms|ms}} | {{cost.rubert-base-onnx-int8-cpu.requests_per_second|int}} | {{cost.rubert-base-onnx-int8-cpu.peak_memory_gib|gib}} | {{cost.rubert-base-onnx-int8-cpu.weights_mb|int}} | {{cost.rubert-base-onnx-int8-cpu.exact_match|pct}} | {{cost.rubert-base-onnx-int8-cpu.load_average_before|gib}} | {{cost.rubert-base-onnx-int8-cpu.swapped_in_pages_while_measuring|int}} |
| ruBert-base | PyTorch, GPU | {{cost.rubert-base-mps.p50_ms|ms}} | {{cost.rubert-base-mps.p95_ms|ms}} | {{cost.rubert-base-mps.requests_per_second|int}} | {{cost.rubert-base-mps.peak_memory_gib|gib}} | {{cost.rubert-base-mps.weights_mb|int}} | {{cost.rubert-base-mps.exact_match|pct}} | {{cost.rubert-base-mps.load_average_before|gib}} | {{cost.rubert-base-mps.swapped_in_pages_while_measuring|int}} |
| XLM-R base | PyTorch, CPU | {{cost.xlm-r-base-cpu.p50_ms|ms}} | {{cost.xlm-r-base-cpu.p95_ms|ms}} | {{cost.xlm-r-base-cpu.requests_per_second|int}} | {{cost.xlm-r-base-cpu.peak_memory_gib|gib}} | {{cost.xlm-r-base-cpu.weights_mb|int}} | {{cost.xlm-r-base-cpu.exact_match|pct}} | {{cost.xlm-r-base-cpu.load_average_before|gib}} | {{cost.xlm-r-base-cpu.swapped_in_pages_while_measuring|int}} |
| XLM-R base | ONNX int8, CPU | {{cost.xlm-r-base-onnx-int8-cpu.p50_ms|ms}} | {{cost.xlm-r-base-onnx-int8-cpu.p95_ms|ms}} | {{cost.xlm-r-base-onnx-int8-cpu.requests_per_second|int}} | {{cost.xlm-r-base-onnx-int8-cpu.peak_memory_gib|gib}} | {{cost.xlm-r-base-onnx-int8-cpu.weights_mb|int}} | {{cost.xlm-r-base-onnx-int8-cpu.exact_match|pct}} | {{cost.xlm-r-base-onnx-int8-cpu.load_average_before|gib}} | {{cost.xlm-r-base-onnx-int8-cpu.swapped_in_pages_while_measuring|int}} |
| XLM-R base | PyTorch, GPU | {{cost.xlm-r-base-mps.p50_ms|ms}} | {{cost.xlm-r-base-mps.p95_ms|ms}} | {{cost.xlm-r-base-mps.requests_per_second|int}} | {{cost.xlm-r-base-mps.peak_memory_gib|gib}} | {{cost.xlm-r-base-mps.weights_mb|int}} | {{cost.xlm-r-base-mps.exact_match|pct}} | {{cost.xlm-r-base-mps.load_average_before|gib}} | {{cost.xlm-r-base-mps.swapped_in_pages_while_measuring|int}} |
| Qwen3-0.6B + LoRA | PyTorch, GPU | {{cost.qwen3-0.6b-lora-mps.p50_ms|ms}} | {{cost.qwen3-0.6b-lora-mps.p95_ms|ms}} | {{cost.qwen3-0.6b-lora-mps.requests_per_second|int}} | {{cost.qwen3-0.6b-lora-mps.peak_memory_gib|gib}} | {{cost.qwen3-0.6b-lora-mps.weights_mb|int}} | {{cost.qwen3-0.6b-lora-mps.exact_match|pct}} | {{cost.qwen3-0.6b-lora-mps.load_average_before|gib}} | {{cost.qwen3-0.6b-lora-mps.swapped_in_pages_while_measuring|int}} |
| Qwen3-0.6B + LoRA | MLX, 4-bit weights, GPU | {{cost.qwen3-0.6b-lora-mlx-4bit.p50_ms|ms}} | {{cost.qwen3-0.6b-lora-mlx-4bit.p95_ms|ms}} | {{cost.qwen3-0.6b-lora-mlx-4bit.requests_per_second|int}} | {{cost.qwen3-0.6b-lora-mlx-4bit.peak_memory_gib|gib}} | {{cost.qwen3-0.6b-lora-mlx-4bit.weights_mb|int}} | {{cost.qwen3-0.6b-lora-mlx-4bit.exact_match|pct}} | {{cost.qwen3-0.6b-lora-mlx-4bit.load_average_before|gib}} | {{cost.qwen3-0.6b-lora-mlx-4bit.swapped_in_pages_while_measuring|int}} |
| Qwen3-0.6B + LoRA | vLLM-Metal, GPU | {{cost.qwen3-0.6b-lora-vllm.p50_ms|ms}} | {{cost.qwen3-0.6b-lora-vllm.p95_ms|ms}} | {{cost.qwen3-0.6b-lora-vllm.requests_per_second|int}} | {{cost.qwen3-0.6b-lora-vllm.peak_memory_gib|gib}} | {{cost.qwen3-0.6b-lora-vllm.weights_mb|int}} | {{cost.qwen3-0.6b-lora-vllm.exact_match|pct}} | {{cost.qwen3-0.6b-lora-vllm.load_average_before|gib}} | {{cost.qwen3-0.6b-lora-vllm.swapped_in_pages_while_measuring|int}} |

- All rows are seed 0. Exact match is measured again in each engine, so it shows what the smaller
  weights cost.
- «Pages read from swap» counts the whole system during the test. A page is 16 KB, so even the
  largest value is under 100 MB over minutes of work.
- Peak memory is the footprint of the process and includes the caches of the engine. MLX runs with a
  1 GiB cache limit; without one its cache pushed the peak several times higher. vLLM reserves a pool of the size it is
  given, so its number is a setting rather than a need.
- vLLM pays off when many requests come at once: {{cost.qwen3-0.6b-lora-vllm.requests_per_second|int}} per second against {{cost.qwen3-0.6b-lora-mlx-4bit.requests_per_second|int}} for MLX and
  {{cost.qwen3-0.6b-lora-mps.requests_per_second|int}} for PyTorch. ruBert-base on the CPU still serves {{cost.rubert-base-onnx-int8-cpu.requests_per_second|int}}. A CUDA server was not measured.

The fastest engines use smaller weights, and that is not free for LoRA. Differences in exact match
between the answers given during these tests, percentage points, paired bootstrap, seed 0:

| Comparison | Exact match |
|---|---|
| ruBert-base ONNX int8 minus LoRA MLX 4-bit | {{engine_comparisons.rubert-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.difference|pp}} [{{engine_comparisons.rubert-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.low|pp}}, {{engine_comparisons.rubert-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.high|pp}}] |
| XLM-R base ONNX int8 minus LoRA MLX 4-bit | {{engine_comparisons.xlm-r-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.difference|pp}} [{{engine_comparisons.xlm-r-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.low|pp}}, {{engine_comparisons.xlm-r-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.high|pp}}] |
| rubert-tiny2 ONNX int8 minus LoRA MLX 4-bit | {{engine_comparisons.rubert-tiny2-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.difference|pp}} [{{engine_comparisons.rubert-tiny2-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.low|pp}}, {{engine_comparisons.rubert-tiny2-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.high|pp}}] |
| LoRA PyTorch minus LoRA MLX 4-bit | {{engine_comparisons.qwen3-0.6b-lora-mps_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.difference|pp}} [{{engine_comparisons.qwen3-0.6b-lora-mps_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.low|pp}}, {{engine_comparisons.qwen3-0.6b-lora-mps_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.high|pp}}] |

![Time of one request, median and 95th percentile](img/cost.en.png)

## A larger model without training

`qwen2.5:3b` through ollama got the names of all intents and slots, a JSON schema, and the instruction
to copy the words exactly. It answered a fixed sample of {{zero_shot_sample.size|int}} test commands. The other rows are the trained
models on the same commands.

| Model | Intent accuracy | Slot F1 | Exact match | Invented slots |
|---|---|---|---|---|
| qwen2.5:3b, no training | {{zero_shot_sample.qwen2.5-3b-zeroshot.intent_accuracy.mean|pct}} | {{zero_shot_sample.qwen2.5-3b-zeroshot.slot_f1.mean|pct}} | {{zero_shot_sample.qwen2.5-3b-zeroshot.exact_match.mean|pct}} | {{zero_shot_sample.qwen2.5-3b-zeroshot.invented_slots|int}} of {{zero_shot_sample.qwen2.5-3b-zeroshot.predicted_slots|int}} |
| qwen2.5:3b, no training, validated | {{zero_shot_sample.qwen2.5-3b-zeroshot-validated.intent_accuracy.mean|pct}} | {{zero_shot_sample.qwen2.5-3b-zeroshot-validated.slot_f1.mean|pct}} | {{zero_shot_sample.qwen2.5-3b-zeroshot-validated.exact_match.mean|pct}} | {{zero_shot_sample.qwen2.5-3b-zeroshot-validated.invented_slots|int}} of {{zero_shot_sample.qwen2.5-3b-zeroshot-validated.predicted_slots|int}} |
| Qwen3-0.6B + LoRA, validated | {{zero_shot_sample.qwen3-0.6b-lora-validated.intent_accuracy.mean|pct}} | {{zero_shot_sample.qwen3-0.6b-lora-validated.slot_f1.mean|pct}} | {{zero_shot_sample.qwen3-0.6b-lora-validated.exact_match.mean|pct}} | {{zero_shot_sample.qwen3-0.6b-lora-validated.invented_slots|int}} of {{zero_shot_sample.qwen3-0.6b-lora-validated.predicted_slots|int}} |
| ruBert-base | {{zero_shot_sample.rubert-base.intent_accuracy.mean|pct}} | {{zero_shot_sample.rubert-base.slot_f1.mean|pct}} | {{zero_shot_sample.rubert-base.exact_match.mean|pct}} | {{zero_shot_sample.rubert-base.invented_slots|int}} of {{zero_shot_sample.rubert-base.predicted_slots|int}} |
| XLM-R base | {{zero_shot_sample.xlm-r-base.intent_accuracy.mean|pct}} | {{zero_shot_sample.xlm-r-base.slot_f1.mean|pct}} | {{zero_shot_sample.xlm-r-base.exact_match.mean|pct}} | {{zero_shot_sample.xlm-r-base.invented_slots|int}} of {{zero_shot_sample.xlm-r-base.predicted_slots|int}} |

Its slot score is low mainly because it leaves slots out: it filled
{{zero_shot_sample.qwen2.5-3b-zeroshot.predicted_slots|int}} where the reference has {{zero_shot_sample.gold_slots|int}}. Of those it did fill, about half are not words of the command,
often a rewritten form: «08:00» for «восемь утра», «томск» for «томске». The task asks for the words
of the command, so these count as errors. One prompt was tried, without examples; a better one may do
better.

## Against the MASSIVE paper

The authors of the dataset report XLM-R base on ru-RU (arXiv 2204.08582, Tables 7, 8 and 9).

| | Intent accuracy | Slot F1 | Exact match |
|---|---|---|---|
| Paper | {{reference.massive_paper.intent_accuracy|pct}} | {{reference.massive_paper.slot_f1|pct}} | {{reference.massive_paper.exact_match|pct}} |
| Here, mean of the seeds | {{quality.xlm-r-base.p100.intent_accuracy.mean|pct}} | {{quality.xlm-r-base.p100.slot_f1.mean|pct}} | {{quality.xlm-r-base.p100.exact_match.mean|pct}} |

The two setups differ: the paper trained one model on all 51 locales and searched over many more
settings, here one model saw Russian only. The paper used version 1.0 of the dataset, this project 1.1.
Slots here are compared by type and value without their position, and the paper may count them another
way, so its slot F1 is the least comparable column. The row is a check that the code is sound, not a claim to
beat the paper.

## Fifty errors read one by one

On {{errors.commands_with_an_error|int}} of the {{data.test|int}} test commands at least one of two models is wrong: ruBert-base and LoRA after the
validator, both seed 0 and full training data. A random {{errors.sample|int}} of them were read. Both models are wrong on
{{errors.both|int}}, only the encoder on {{errors.encoder_only|int}}, only LoRA on {{errors.lora_only|int}}.

| Main cause | Commands | Example |
|---|---|---|
| The reference is wrong, incomplete or one of several fair readings | {{errors.classes.doubtful_label|int}} | «очистить данные» is labelled `audio_volume_mute` |
| Right words, wrong slot type | {{errors.classes.slot_type|int}} | «яндекс go» is a `transport_type`; the encoder split it, LoRA called it an agency |
| A value with a word too many, too few, or split | {{errors.classes.slot_border|int}} | «хип хоп девяностых» lost «девяностых» to `time` |
| Wrong intent for a clear command | {{errors.classes.intent|int}} | «я ненавижу эту песню»: LoRA answered `music_likeness` |
| Too short or too odd to read one way | {{errors.classes.vague_command|int}} | «включи», «тема» |
| A slot absent, or one that should not be there | {{errors.classes.slot_missed_or_extra|int}} | «какие координаты экватора»: LoRA left out «экватора» |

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
  development set: the learning rate on {{data.subset_sizes.p10|int}} commands and the length of training on
  {{data.subset_sizes.p1|int}}. LoRA rank, batch size and the length of training on the two larger sets were set once.
- **Speed is from one laptop** with other programs open. The order of the models is clear from it;
  the exact milliseconds will differ elsewhere. All speed rows are seed 0.
- **No real speech.** MASSIVE commands are typed translations. Recognition errors, noise and slang were
  not tested, nor was a command outside the {{data.intents|int}} intents.
- **One prompt for the model without training,** no examples in it, and {{zero_shot_sample.size|int}} commands instead of the
  whole test set.
- **No constrained decoding.** A grammar that lets the LLM copy only words of the command would remove
  invented values during generation; here they are removed after it.
