# Обученный энкодер или маленькая LLM с LoRA для русских команд?

*[English version](README.md)*

Голосовой помощник превращает «разбуди меня в пять утра» в намерение (`alarm_set`) и слоты
(`time: пять утра`). Обученный энкодер размечает слова, а маленькая языковая модель с адаптером LoRA
пишет ответ текстом. Здесь измерено, когда второй путь оправдан: точность, объём разметки, задержка,
память и выдуманные значения. Данные открытые: русская часть MASSIVE.

**Ответ: только когда размеченных команд совсем мало.** На {{data.subset_sizes.p1|int}} командах LoRA заметно впереди, на
{{data.subset_sizes.p10|int}} её отрыв от лучшего энкодера около пункта и уже не доказан, а на всех {{data.subset_sizes.p100|int}} его уже нет. При этом энкодер во много
раз быстрее, даже на той же видеокарте.

| Точное совпадение, %, по числу обучающих команд | {{data.subset_sizes.p1|int}} | {{data.subset_sizes.p10|int}} | {{data.subset_sizes.p30|int}} | {{data.subset_sizes.p100|int}} |
|---|---|---|---|---|
| XLM-R base | {{quality.xlm-r-base.p1.exact_match.mean|pct}} | {{quality.xlm-r-base.p10.exact_match.mean|pct}} | {{quality.xlm-r-base.p30.exact_match.mean|pct}} | {{quality.xlm-r-base.p100.exact_match.mean|pct}} |
| ruBert-base | {{quality.rubert-base.p1.exact_match.mean|pct}} | {{quality.rubert-base.p10.exact_match.mean|pct}} | {{quality.rubert-base.p30.exact_match.mean|pct}} | {{quality.rubert-base.p100.exact_match.mean|pct}} |
| Qwen3-0.6B + LoRA | {{quality.qwen3-0.6b-lora-validated.p1.exact_match.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p10.exact_match.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p30.exact_match.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p100.exact_match.mean|pct}} |

Точное совпадение: верны и намерение, и все слоты. Каждое число — среднее по
{{quality.xlm-r-base.p100.seeds|int}} обучениям с разными seed, проверка на {{data.test|int}} тестовых командах.

**Цена одного запроса** на одном ноутбуке ({{cost.rubert-base-cpu.machine|text}}):

| Модель | Движок | Медиана | 95-й перцентиль | Точное совпадение, % | Пик памяти |
|---|---|---|---|---|---|
| ruBert-base | ONNX int8, CPU | {{cost.rubert-base-onnx-int8-cpu.p50_ms|ms}} мс | {{cost.rubert-base-onnx-int8-cpu.p95_ms|ms}} мс | {{cost.rubert-base-onnx-int8-cpu.exact_match|pct}} | {{cost.rubert-base-onnx-int8-cpu.peak_memory_gib|gib}} ГиБ |
| ruBert-base | PyTorch, GPU | {{cost.rubert-base-mps.p50_ms|ms}} мс | {{cost.rubert-base-mps.p95_ms|ms}} мс | {{cost.rubert-base-mps.exact_match|pct}} | {{cost.rubert-base-mps.peak_memory_gib|gib}} ГиБ |
| XLM-R base | ONNX int8, CPU | {{cost.xlm-r-base-onnx-int8-cpu.p50_ms|ms}} мс | {{cost.xlm-r-base-onnx-int8-cpu.p95_ms|ms}} мс | {{cost.xlm-r-base-onnx-int8-cpu.exact_match|pct}} | {{cost.xlm-r-base-onnx-int8-cpu.peak_memory_gib|gib}} ГиБ |
| rubert-tiny2 | ONNX int8, CPU | {{cost.rubert-tiny2-onnx-int8-cpu.p50_ms|ms}} мс | {{cost.rubert-tiny2-onnx-int8-cpu.p95_ms|ms}} мс | {{cost.rubert-tiny2-onnx-int8-cpu.exact_match|pct}} | {{cost.rubert-tiny2-onnx-int8-cpu.peak_memory_gib|gib}} ГиБ |
| Qwen3-0.6B + LoRA | MLX 4-bit, GPU | {{cost.qwen3-0.6b-lora-mlx-4bit.p50_ms|ms}} мс | {{cost.qwen3-0.6b-lora-mlx-4bit.p95_ms|ms}} мс | {{cost.qwen3-0.6b-lora-mlx-4bit.exact_match|pct}} | {{cost.qwen3-0.6b-lora-mlx-4bit.peak_memory_gib|gib}} ГиБ |
| Qwen3-0.6B + LoRA | PyTorch, GPU | {{cost.qwen3-0.6b-lora-mps.p50_ms|ms}} мс | {{cost.qwen3-0.6b-lora-mps.p95_ms|ms}} мс | {{cost.qwen3-0.6b-lora-mps.exact_match|pct}} | {{cost.qwen3-0.6b-lora-mps.peak_memory_gib|gib}} ГиБ |

- **Когда разметки мало, впереди LoRA.** Разность точного совпадения лучшего энкодера и LoRA:
  {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p1.exact_match.difference|pp}} [{{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p1.exact_match.low|pp}}, {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p1.exact_match.high|pp}}] п. п. на {{data.subset_sizes.p1|int}} командах (XLM-R) и
  {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.difference|pp}} [{{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.low|pp}}, {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p10.exact_match.high|pp}}] п. п. на {{data.subset_sizes.p10|int}} (ruBert-base).
- **На той же видеокарте энкодер всё равно быстрее.** В PyTorch ruBert-base отвечает за
  {{cost.rubert-base-mps.p50_ms|ms}} мс, LoRA за {{cost.qwen3-0.6b-lora-mps.p50_ms|ms}} мс. Энкодер читает команду один раз, а LLM пишет ответ
  токен за токеном. На процессоре ruBert-base хватает {{cost.rubert-base-onnx-int8-cpu.p50_ms|ms}} мс.
- **На всех данных разницы в точности не видно.** Разность точного совпадения ruBert-base и LoRA:
  {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.difference|pp}} [{{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.low|pp}}, {{comparisons.rubert-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.high|pp}}] п. п., XLM-R и LoRA:
  {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.difference|pp}} [{{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.low|pp}}, {{comparisons.xlm-r-base_minus_qwen3-0.6b-lora-validated.p100.exact_match.high|pp}}] п. п.
- **Ускорение LLM стоит точности.** Самый быстрый её движок работает с четырёхбитными весами, и там
  ruBert-base впереди: разность {{engine_comparisons.rubert-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.difference|pp}} [{{engine_comparisons.rubert-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.low|pp}}, {{engine_comparisons.rubert-base-onnx-int8-cpu_minus_qwen3-0.6b-lora-mlx-4bit.exact_match.high|pp}}] п. п.
- **LLM может выдумать значение слота, энкодер не может.** После полного обучения в команде не было
  {{quality.qwen3-0.6b-lora.p100.invented_slots|int}} из {{quality.qwen3-0.6b-lora.p100.predicted_slots|int}} значений, после обучения на {{data.subset_sizes.p1|int}} командах — {{quality.qwen3-0.6b-lora.p1.invented_share|pct}}%. Их убирает
  короткая проверка в коде.

В скобках бутстрэп-интервалы по выбору тестовых команд. Таблица цены снята на одном seed.

**Где кончаются эти выводы.** Они об одной маленькой LLM, Qwen3-0.6B, и об одном ноутбуке. Модель крупнее
и сервер с картой NVIDIA не измерены; [подробнее об ограничениях](#ограничения).

Личный проект, декабрь 2026, открытые данные.

<!-- first screen ends -->

## Все метрики на полном обучающем наборе

| Модель | Точность намерения, % | F1 по слотам, % | Точное совпадение, % |
|---|---|---|---|
| XLM-R base | {{quality.xlm-r-base.p100.intent_accuracy.mean|pct}} | {{quality.xlm-r-base.p100.slot_f1.mean|pct}} | {{quality.xlm-r-base.p100.exact_match.mean|pct}} |
| ruBert-base | {{quality.rubert-base.p100.intent_accuracy.mean|pct}} | {{quality.rubert-base.p100.slot_f1.mean|pct}} | {{quality.rubert-base.p100.exact_match.mean|pct}} |
| rubert-tiny2 | {{quality.rubert-tiny2.p100.intent_accuracy.mean|pct}} | {{quality.rubert-tiny2.p100.slot_f1.mean|pct}} | {{quality.rubert-tiny2.p100.exact_match.mean|pct}} |
| Qwen3-0.6B + LoRA | {{quality.qwen3-0.6b-lora-validated.p100.intent_accuracy.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p100.slot_f1.mean|pct}} | {{quality.qwen3-0.6b-lora-validated.p100.exact_match.mean|pct}} |

Интервалы, все движки и разбор пятидесяти ошибок есть в [отчёте](docs/report.md) (на английском).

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

## Ограничения

- **LLM крупнее не обучалась.** Qwen3-1.7B может оказаться точнее, когда разметки мало, но насколько,
  отсюда не видно. На той же машине она, скорее всего, будет медленнее маленькой.
- **Сервер с NVIDIA не измерен.** Всё время снято на одном ноутбуке, запросы шли по одному. Порядок
  моделей по нему ясен, а точные миллисекунды на другой машине будут другими.
- Код для обоих замеров написан: [gpu/t4.py](gpu/t4.py) обучает Qwen3-1.7B и замеряет все модели на одной
  T4. Он прошёл репетицию на подставных результатах, но на карте не запускался, и чисел из него здесь нет.
- **Живой речи не было.** Команды MASSIVE — набранный текст; ошибки распознавания и шум не проверялись.
- **Подбор настроек узкий.** Искали только скорость обучения и, для самого малого набора, длину обучения,
  с одним seed.

## Данные и лицензии

[MASSIVE](https://github.com/alexa/massive) 1.1 от Amazon (FitzGerald et al.,
[arXiv](https://arxiv.org/abs/2204.08582)), лицензия
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Русская часть взята без изменений; её скачивает
код, в репозитории её нет.
