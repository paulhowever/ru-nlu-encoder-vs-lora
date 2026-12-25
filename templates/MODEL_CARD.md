# Model card: Qwen3-0.6B LoRA adapter for Russian commands

The weights are **not published**. This card describes what `scripts/train.sh qwen3-0.6b-lora 1.0 0`
makes, so that anyone who trains it knows what they get. (Delete `results/runs/qwen3-0.6b-lora-p100-s0.json`
first: a run that has a row is skipped.) The SHA-256 of each adapter is in
`results/results.json`.

| | |
|---|---|
| Base model | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache 2.0, revision pinned in `configs/qwen3-0.6b-lora.yaml` |
| Method | LoRA through `peft`, rank 16, alpha 32, on the attention and feed-forward layers |
| Data | MASSIVE 1.1, ru-RU, {{data.train|int}} training commands, CC BY 4.0 |
| Language | Russian |
| Task | one spoken-style command in, one line `intent \| slot: value` out |
| Seeds trained | {{quality.qwen3-0.6b-lora.p100.seeds|int}} |

## Scores on the MASSIVE ru-RU test set, %

| | Intent accuracy | Slot F1 | Exact match |
|---|---|---|---|
| As generated | {{quality.qwen3-0.6b-lora.p100.intent_accuracy.mean|pct}} | {{quality.qwen3-0.6b-lora.p100.slot_f1.mean|pct}} | {{quality.qwen3-0.6b-lora.p100.exact_match.mean|pct}} |
| After the validator | {{quality.qwen3-0.6b-lora-validated.p100.intent_accuracy.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p100.slot_f1.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p100.exact_match.mean|pct}} |

## Use

- The prompt is `Разбери команду: <text>` in the chat template of the base model, with the thinking
  mode off, greedy decoding, and the stop token `<|im_end|>`.
- Run every answer through `drop_ungrounded`. The model can write a slot value that is not in the
  command: {{quality.qwen3-0.6b-lora.p100.invented_slots|int}} of
  {{quality.qwen3-0.6b-lora.p100.predicted_slots|int}} slots over all seeds on the test set. The
  validator removes those. It does not catch a wrong intent or a wrong slot type.

## Limits

- It knows the {{data.intents|int}} intents of MASSIVE and nothing else. A command outside them still
  gets one of those labels: there is no «I do not know».
- The training commands were translated and localised by crowd workers from English ones. Real speech,
  recognition errors and slang were not tested.
- Only Russian was tested. Behaviour outside short commands was not tested.
- It is a personal project of December 2026 on open data, not a production model.
