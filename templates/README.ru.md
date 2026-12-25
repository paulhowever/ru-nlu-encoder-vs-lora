# Обученный энкодер или маленькая LLM с LoRA для русских команд?

*[English version](README.md)*

Голосовой помощник превращает «разбуди меня в пять утра» в намерение (`alarm_set`) и слоты
(`time: пять утра`). Обученный энкодер размечает слова, а маленькая языковая модель с адаптером LoRA
пишет ответ текстом. Здесь измерено, когда второй путь оправдан: точность, объём разметки, задержка,
память и выдуманные значения. Данные открытые: русская часть MASSIVE.

**Ответ: только когда размеченных команд совсем мало.** На {{data.subset_sizes.p1|int}} командах LoRA заметно
впереди. На {{data.subset_sizes.p10|int}} её преимущество над лучшим энкодером около одного пункта, а на всех {{data.subset_sizes.p100|int}} его уже нет. При
этом энкодер отвечает за {{cost.rubert-base-onnx-int8-cpu.p50_ms|ms}} мс на процессоре, а LLM за {{cost.qwen3-0.6b-lora-mlx-4bit.p50_ms|ms}} мс на GPU.

| Все обучающие данные | Точность намерения, % | F1 по слотам, % | Точное совпадение, % | Самый быстрый движок | Один запрос, медиана | Точное совпадение в нём, % | Пик памяти |
|---|---|---|---|---|---|---|---|
| XLM-R base | {{quality.xlm-r-base.p100.intent_accuracy.mean|pct}} | {{quality.xlm-r-base.p100.slot_f1.mean|pct}} | {{quality.xlm-r-base.p100.exact_match.mean|pct}} | ONNX int8, CPU | {{cost.xlm-r-base-onnx-int8-cpu.p50_ms|ms}} мс | {{cost.xlm-r-base-onnx-int8-cpu.exact_match|pct}} | {{cost.xlm-r-base-onnx-int8-cpu.peak_memory_gib|gib}} ГиБ |
| ruBert-base | {{quality.rubert-base.p100.intent_accuracy.mean|pct}} | {{quality.rubert-base.p100.slot_f1.mean|pct}} | {{quality.rubert-base.p100.exact_match.mean|pct}} | ONNX int8, CPU | {{cost.rubert-base-onnx-int8-cpu.p50_ms|ms}} мс | {{cost.rubert-base-onnx-int8-cpu.exact_match|pct}} | {{cost.rubert-base-onnx-int8-cpu.peak_memory_gib|gib}} ГиБ |
| rubert-tiny2 | {{quality.rubert-tiny2.p100.intent_accuracy.mean|pct}} | {{quality.rubert-tiny2.p100.slot_f1.mean|pct}} | {{quality.rubert-tiny2.p100.exact_match.mean|pct}} | ONNX int8, CPU | {{cost.rubert-tiny2-onnx-int8-cpu.p50_ms|ms}} мс | {{cost.rubert-tiny2-onnx-int8-cpu.exact_match|pct}} | {{cost.rubert-tiny2-onnx-int8-cpu.peak_memory_gib|gib}} ГиБ |
| Qwen3-0.6B + LoRA | {{quality.qwen3-0.6b-lora-validated.p100.intent_accuracy.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p100.slot_f1.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p100.exact_match.mean|pct}} | MLX 4-bit, GPU | {{cost.qwen3-0.6b-lora-mlx-4bit.p50_ms|ms}} мс | {{cost.qwen3-0.6b-lora-mlx-4bit.exact_match|pct}} | {{cost.qwen3-0.6b-lora-mlx-4bit.peak_memory_gib|gib}} ГиБ |

Качество: среднее по запускам обучения с разными seed, {{quality.xlm-r-base.p100.seeds|int}} на каждый
энкодер и {{quality.qwen3-0.6b-lora.p100.seeds|int}} на LoRA. Последние четыре столбца: один seed и один
ноутбук, {{cost.rubert-base-cpu.machine|text}}. Точное совпадение там измерено заново, потому что самые
быстрые движки работают со сжатыми весами. Все движки есть в
[отчёте](docs/report.md#cost-of-one-request) (на английском). В скобках ниже: интервалы по выбору
тестовых команд.

- **Точность.** Разность точного совпадения ruBert-base и LoRA:
  {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.difference|pp}} п. п.
  [{{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.low|pp}}, {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.high|pp}}], XLM-R и LoRA:
  {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.difference|pp}} п. п.
  [{{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.low|pp}}, {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.high|pp}}]. Такую разницу этот тест не различает.
  В самых быстрых движках ruBert-base впереди, потому что LoRA теряет точность на четырёхбитных весах:
  разность {{engine_comparisons.rubert-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.difference|pp}} [{{engine_comparisons.rubert-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.low|pp}}, {{engine_comparisons.rubert-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.high|pp}}] п. п.
- **LoRA выигрывает, когда разметки мало.** На {{data.subset_sizes.p1|int}} обучающих командах у неё
  {{quality.qwen3-0.6b-lora-validated.p1.exact_match.mean|pct}}% точных совпадений, у лучшего энкодера, XLM-R, {{quality.xlm-r-base.p1.exact_match.mean|pct}}%. На {{data.subset_sizes.p10|int}} команде
  разность ruBert-base и LoRA {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.difference|pp}} [{{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.low|pp}}, {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.high|pp}}] п. п., XLM-R и LoRA {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.difference|pp}} [{{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.low|pp}}, {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.high|pp}}] п. п.
- **Выдуманные значения.** {{quality.qwen3-0.6b-lora.p100.invented_slots|int}} из
  {{quality.qwen3-0.6b-lora.p100.predicted_slots|int}} значений слотов, которые написала LoRA, в команде
  нет. Их отсекает короткая проверка в коде. При
  {{data.subset_sizes.p1|int}} обучающих командах таких значений было {{quality.qwen3-0.6b-lora.p1.invented_share|pct}}%. Энкодер выдумать значение не может.
- **Не сделано:** LLM крупнее (Qwen3-1.7B) и сервер с CUDA и vLLM. [Скрипт](kaggle/qwen3_1p7b_lora_vllm.py)
  готов, но не запускался. Живая речь и ошибки распознавания не проверялись. Широкого подбора настроек
  не было: искали только скорость обучения и, для самого малого набора, длину обучения, с одним seed.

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
- **Разметки очень мало:** LoRA, если задержка терпима. Но разметка даёт гораздо больше, чем выбор модели:
  с {{data.subset_sizes.p1|int}} до {{data.subset_sizes.p10|int}} команды LoRA вырастает с {{quality.qwen3-0.6b-lora-validated.p1.exact_match.mean|pct}}% до {{quality.qwen3-0.6b-lora-validated.p10.exact_match.mean|pct}}%.
- **Разметки нет совсем:** `qwen2.5:3b` с одним промптом дала
  {{zero_shot_sample.qwen2.5-3b-zeroshot.exact_match.mean|pct}}% точных совпадений на
  {{zero_shot_sample.size|int}} командах. Большую часть слотов она пропускает, а
  многие из остальных переписывает (`08:00` вместо «восемь утра»), и здесь это ошибка.

## Как запустить

Нужен [uv](https://docs.astral.sh/uv/). Для демо хватит процессора.

```bash
make setup   # Python 3.12 и зависимости из lock-файла
make data    # MASSIVE с официального адреса, с проверкой SHA-256 и размеров
make demo    # обучает rubert-tiny2 на 10% данных и печатает три метрики
make test
```

Для полных запусков нужна видеокарта или компьютер Apple. Запуск, у которого уже есть строка в
`results/`, пропускается, а строки есть у всех. Удалите те, что хотите повторить:

```bash
uv sync --all-extras
rm results/bench/*-{mps,cpu,4bit}.json
for m in rubert-tiny2 rubert-base xlm-r-base qwen3-0.6b-lora; do
  rm results/runs/$m-p100-s0.json
  scripts/train.sh $m 1.0 0                  # <конфиг> <доля данных> <seed>...
done
scripts/export.sh                            # ONNX int8, модель с влитым адаптером LoRA, MLX 4-bit
scripts/bench.sh                             # скорость и память; машина должна быть свободна
make results                                 # results.json, графики, страницы
```

Разбор ошибок в отчёте останется от исходных запусков. Строка vLLM остаётся прежней: чтобы повторить и её, установите формулу Homebrew `vllm-metal` и удалите
`results/bench/qwen3-0.6b-lora-vllm.json`. Скрипт замера скорости написан для Mac.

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
