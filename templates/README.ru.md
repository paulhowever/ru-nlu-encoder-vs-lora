# Обученный энкодер или маленькая LLM с LoRA для русских команд?

*[English version](README.md)*

Голосовой помощник превращает «разбуди меня в пять утра» в намерение (`alarm_set`) и слоты
(`time: пять утра`). Обученный энкодер размечает слова, а маленькая языковая модель с адаптером LoRA
пишет ответ текстом. Здесь измерено, когда второй путь оправдан: точность, объём разметки, задержка,
память и выдуманные значения. Данные открытые: русская часть MASSIVE.

**Ответ: примерно от {{data.subset_sizes.p10|int}} размеченных команд LLM себя не оправдывает.** После
обучения на всех {{data.subset_sizes.p100|int}} командах модели обоих видов полностью верно разбирают
около двух третей тестовых команд, но энкодер отвечает за
{{cost.rubert-base-onnx-int8-cpu.p50_ms|ms}} мс на процессоре, а LLM за
{{cost.qwen3-0.6b-lora-mlx-4bit.p50_ms|ms}} мс на GPU.

| Все обучающие данные | Точность намерения, % | F1 по слотам, % | Точное совпадение, % | Один запрос, медиана | Пик памяти |
|---|---|---|---|---|---|
| XLM-R base | {{quality.xlm-r-base.p100.intent_accuracy.mean|pct}} | {{quality.xlm-r-base.p100.slot_f1.mean|pct}} | {{quality.xlm-r-base.p100.exact_match.mean|pct}} | {{cost.xlm-r-base-onnx-int8-cpu.p50_ms|ms}} мс, CPU | {{cost.xlm-r-base-onnx-int8-cpu.peak_memory_gib|gib}} ГиБ |
| ruBert-base | {{quality.rubert-base.p100.intent_accuracy.mean|pct}} | {{quality.rubert-base.p100.slot_f1.mean|pct}} | {{quality.rubert-base.p100.exact_match.mean|pct}} | {{cost.rubert-base-onnx-int8-cpu.p50_ms|ms}} мс, CPU | {{cost.rubert-base-onnx-int8-cpu.peak_memory_gib|gib}} ГиБ |
| rubert-tiny2 | {{quality.rubert-tiny2.p100.intent_accuracy.mean|pct}} | {{quality.rubert-tiny2.p100.slot_f1.mean|pct}} | {{quality.rubert-tiny2.p100.exact_match.mean|pct}} | {{cost.rubert-tiny2-onnx-int8-cpu.p50_ms|ms}} мс, CPU | {{cost.rubert-tiny2-onnx-int8-cpu.peak_memory_gib|gib}} ГиБ |
| Qwen3-0.6B + LoRA | {{quality.qwen3-0.6b-lora-validated.p100.intent_accuracy.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p100.slot_f1.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p100.exact_match.mean|pct}} | {{cost.qwen3-0.6b-lora-mlx-4bit.p50_ms|ms}} мс, GPU | {{cost.qwen3-0.6b-lora-mlx-4bit.peak_memory_gib|gib}} ГиБ |

Качество: среднее по запускам обучения с разными seed, {{quality.xlm-r-base.p100.seeds|int}} на каждый
энкодер и {{quality.qwen3-0.6b-lora.p100.seeds|int}} на LoRA. Скорость и память: самый быстрый движок
каждой модели (ONNX int8 для энкодеров, MLX 4-bit для LoRA) на одном ноутбуке,
{{cost.rubert-base-cpu.machine|text}}. Точное совпадение в этих движках измерено отдельно, оно есть в
[отчёте](docs/report.md#cost-of-one-request) (на английском).

- **Точность.** Разность точного совпадения ruBert-base и LoRA:
  {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.difference|pp}} п. п.
  [{{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.low|pp}}, {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.high|pp}}], XLM-R и LoRA:
  {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.difference|pp}} п. п.
  [{{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.low|pp}}, {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.high|pp}}]. Такой разницы этот тест не различает.
- **LoRA выигрывает, когда разметки мало.** SMALLDATA
- **Выдуманные значения.** {{quality.qwen3-0.6b-lora.p100.invented_slots|int}} из
  {{quality.qwen3-0.6b-lora.p100.predicted_slots|int}} значений слотов, которые написала LoRA, в команде
  нет. Их отсекает короткая проверка в коде. Энкодер выдумать значение не может.
- **Не сделано:** LLM крупнее (Qwen3-1.7B) и сервер с CUDA и vLLM. [Скрипт](kaggle/qwen3_1p7b_lora_vllm.py)
  готов, но не запускался. Живая речь и ошибки распознавания не проверялись.

План выбран после пробного замера: обучение LoRA уложилось в лимит времени, поэтому выполнен план A,
полный, с {{quality.qwen3-0.6b-lora.p100.seeds|int}} seed для LoRA. Это личный проект, сделанный в
декабре 2026 на открытых данных.

<!-- first screen ends -->

## Сколько нужно разметки

![Точное совпадение и число обучающих команд](docs/img/learning-curve.ru.png)

Отрезки: бутстрэп-интервалы по тестовым командам. Обучающие наборы вложены друг в друга и одинаковы для
всех моделей.

## Скорость

![Время одного запроса, медиана и 95-й перцентиль](docs/img/cost.ru.png)

В замер входит всё от текста до проверенного ответа. Загрузка машины и подкачка во время каждого замера
указаны в [отчёте](docs/report.md#cost-of-one-request).

## Что выбрать

- **Разметки достаточно:** ruBert-base в ONNX int8. Точнее него здесь никто заметно не отвечает, он
  работает на процессоре и занимает {{cost.rubert-base-onnx-int8-cpu.weights_mb|int}} МБ на диске.
- **Важнее всего скорость:** rubert-tiny2. Ответ за {{cost.rubert-tiny2-onnx-int8-cpu.p50_ms|ms}} мс, но точность ниже.
- **Разметки очень мало:** SMALLTAKE
- **Разметки нет совсем:** `qwen2.5:3b` с одним промптом дала
  {{zero_shot_sample.qwen2.5-3b-zeroshot.exact_match.mean|pct}}% точных совпадений на
  {{zero_shot_sample.size|int}} командах. Она часто переписывает значения (`08:00` вместо «восемь утра»), а
  здесь это считается ошибкой.

## Как запустить

Нужен [uv](https://docs.astral.sh/uv/). Для демо хватит процессора.

```bash
make setup   # Python 3.12 и зависимости из lock-файла
make data    # MASSIVE с официального адреса, с проверкой SHA-256 и размеров
make demo    # обучает rubert-tiny2 на 10% данных и печатает три метрики
make test
```

Для полных запусков нужна видеокарта или компьютер Apple:

```bash
scripts/train.sh rubert-base 1.0 0 1 2       # <конфиг> <доля данных> <seed>...
scripts/train.sh qwen3-0.6b-lora 1.0 0 1 2
scripts/bench.sh                             # скорость и память; машина должна быть свободна
make results                                 # results.json, графики, страницы
```

## Что где лежит

| Путь | Содержание |
|---|---|
| [docs/report.md](docs/report.md) | метод, все таблицы с интервалами, разбор ошибок, ограничения (на английском) |
| [results/results.json](results/results.json) | все числа этих страниц; тест сверяет страницы с файлом |
| `results/predictions/` | ответы всех запусков, по ним можно пересчитать метрики |
| `src/runlu/scoring.py` | один подсчёт метрик для всех моделей |
| [MODEL_CARD.md](MODEL_CARD.md) | описание адаптера LoRA; веса не опубликованы |

## Данные и лицензии

[MASSIVE](https://github.com/alexa/massive) 1.1 от Amazon (FitzGerald et al.,
[arXiv](https://arxiv.org/abs/2204.08582)), лицензия
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Русская часть взята без изменений; её скачивает
код, в репозитории её нет. Код под [лицензией MIT](LICENSE).
