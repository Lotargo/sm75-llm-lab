# SM75 LLM Lab

[English](README.md) · **Русский**

Локальный исследовательский архив для RTX 2070 Super 8 ГиБ (NVIDIA Turing, SM75). Для `Qwen3 4B` сравниваем `INT8 ConvRot`, `W4A4 ConvRot`, адаптацию `TQK6/7` и `llama.cpp Q8_0`, а также влияние файлового контейнера при побайтно одинаковых весах `INT8 CR`. В `experiments/` также сохранены эксперименты по `Qwen4` и быстрому стеку `Krea 2 / Moody v4`.

[Qwen3 4B с TQK6/7](results/tq67/report.md) · [Gyro-S на 8 ГиБ и протокол Strata](results/gyro-s/report.md) · [W4A4 и проверка контейнеров](results/w4a4/report.md) · [Первый замер INT8 CR](results/strata-cr/report.md) · [Точность INT8 CR](results/strata-cr/quality.json) · [Архив первого сравнения](results/qwen3-4b-q8_0/report.md) · [Qwen4 SM75](experiments/qwen4-cr75/README.md) · [Krea 2 Fast SM75](experiments/krea2-fast-sm75/README.md)

**Связанные репозитории:** [sm75-quant-lab](https://github.com/Lotargo/sm75-quant-lab) (публичные бенчмарки и инструменты диффузии/энкодеров) · [sm75-quant-studio](https://github.com/Lotargo/sm75-quant-studio) (Windows GUI/CLI конвертер) · [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75) (точный побайтный эталон RGB) · [Лицензия Apache-2.0](LICENSE) · [Уведомления](NOTICE.md)

## Конвертер Dense GGUF

[Запуск и сборка](dense_converter/README.md) · [Профиль точности](dense_converter/qwen3-dense-v1.json) · [Контрольные суммы](dense_converter/verification.json)

Преобразует стандартную плотную Qwen3 из safetensors или исходного GGUF на CPU. На `Qwen3-4B-Instruct-2507` результат побайтно совпал с файлом из [сравнения с ConvRot](results/cr2507/report.md).

## Граница интеграции

[Оригинал Strata](https://github.com/Niko1221/Strata/tree/715c2c3b1d19d4b87b1a930e20a3286d25765d11) загружен без правок. Локальная сборка утилит `strata-gguf` и `strata-plan` сконфигурирована с CUDA 75. Штатный проверяющий модуль для Flash-Next ожидает `qwen4exp` и отклоняет плотную `qwen3`. В этой ревизии нет штатного пути для `Qwen3 4B` с `INT8 CR`. Проверка архитектуры сохранена в [журнале](results/strata-cr/strata-check.txt). Утилита может завершаться с кодом 0 даже при сообщении `FAIL`.

Код в `cuda/cr.cu` собирается в отдельную DLL вместе с исходными `elementwise.cu` и `bf16_gemv.cu` из Strata. Используются RMSNorm, SiLU, преобразование FP32 в BF16, выходная проекция BF16 и макрос `STRATA_DP4A`. Модель и её кеш обслуживает `scripts/qwen_cr.py`. Поворот Адамара по 256 каналов, квантование активаций и однострочное умножение реализованы в локальном модуле. На входе `torch._int_mm` умножает INT8 с накоплением INT32, при генерации работает CUDA Graph с DP4A. Для RoPE, внимания и работы с тензорами используется PyTorch. Штатный сервер Strata, его маршрутизация экспертов и готовые модели MoE в эксперимент не входят.

## Qwen3 4B с TQK6 и TQK7

[Качество, скорость и проверки весов](results/tq67/report.md). Взяты типы и раскладка битов Gyro-S для трёх проекций MLP. Это экспериментальная адаптация к плотной сети без маршрутизации экспертов. Оригинальный BF16 и INT8 CR хранятся отдельно. Внимание использует готовые INT8 CR, MLP кодируется непосредственно из BF16. Полученный safetensors работает через локальный адаптер, только на SM75 в проверенной конфигурации.

Команды для уже подготовленной лаборатории, включая локальные исходники Strata и базовый CUDA-модуль. Первая сборка временно преобразует исходник HIP в `work`, не меняя `vendor`. Конвертация может продолжиться с последней сохранённой матрицы при повторном запуске. Для исходного BF16 требуется конкретный SHA-256, для готовой модели перезапись отключена.

```powershell
pwsh -NoProfile -File scripts/build-trellis.ps1
pwsh -NoProfile -File scripts/build-tq-runtime.ps1
.venv/Scripts/python.exe scripts/trellis.py
.venv/Scripts/python.exe -u scripts/convert_tq.py
.venv/Scripts/python.exe scripts/check_tq.py
.venv/Scripts/python.exe -X utf8 scripts/ask.py --tq "Сколько будет 37 умножить на 12? Напиши только число."
```

Команды измерения выполняются последовательно. Для проверок используется `work/ref.pt`, полученный в режиме `ref`. Сценарий проверки 12 заданий читает входы Strata из локального checkout. Сетевые вызовы и запуск внешних инструментов через эти задания отключены. Готовые отчёты sanity сохраняются для возобновления, не перезаписываются. Для новой серии сначала сохранить предыдущие JSON отдельно. Ограничение генерации в 128 токенов, режим greedy без рассуждений и шаблон Qwen3 отличаются от протокола №7379. Значения скорости относятся к тесту с фиксированным числом шагов.

```powershell
.venv/Scripts/python.exe scripts/quality.py ref
.venv/Scripts/python.exe scripts/quality.py tq tqdown tqgate tqup tqpair cr
.venv/Scripts/python.exe scripts/tq_sanity.py cr
.venv/Scripts/python.exe scripts/tq_sanity.py tq
.venv/Scripts/python.exe scripts/verify_source_answer.py
.venv/Scripts/python.exe scripts/tq_pairs.py
.venv/Scripts/python.exe scripts/verify_tq.py work
```

Для независимой сверки происхождения BF16 доступен `scripts/identify_qwen.py`. Сценарий запрашивает по 128 КиБ из каждого из трёх шардов двух официальных релизов. Локальный файл остаётся неизменным. Вариант `Instruct-2507` использует другую частоту RoPE и собственный шаблон чата. Подменять файл в существующем `work/Qwen3-4B` нельзя.

## W4A4 и сравнение контейнеров

На уже подготовленной машине с `INT8 CR` один раз установить зависимость и создать отдельный файл `W4A4`. При новой установке `setup.ps1` включает зависимость. Для `W4A4` используются упаковка по строкам и явный вызов CUTLASS Turing в `comfy-kitchen 0.2.31`. При отказе ядра тест прекращается. Стандартный режим для запросов остаётся `INT8 CR`.

```powershell
uv pip install --python .venv/Scripts/python.exe --no-deps comfy-kitchen==0.2.31
.venv/Scripts/python.exe scripts/convert_cr.py --w4a4
.venv/Scripts/python.exe scripts/check_w4.py
.venv/Scripts/python.exe -X utf8 scripts/ask.py --w4a4 "Сколько будет 37 умножить на 12? Напиши только число."
```

Команды измерения выполняются последовательно. Для повторного замера выбрать свободное имя каталога. Сравнение качества использует один и тот же `work/ref.pt` со скрытыми состояниями FP32. Режимы `w4a8`, `w8a4` и `w4check` разворачивают четырёхбитные коды для контрольного целочисленного умножения и служат только для проверки качества.

```powershell
.venv/Scripts/python.exe scripts/quality.py ref
foreach ($mode in "cr","w4","w4a8","w8a4","w4check") {
    .venv/Scripts/python.exe scripts/quality.py $mode
}
.venv/Scripts/python.exe scripts/bench.py work/paired-repeat --order w4,cr,ll,ll,cr,w4 --reps 3
.venv/Scripts/python.exe scripts/summarize.py work/paired-repeat
.venv/Scripts/python.exe scripts/container_ab.py
```

Для последней проверки нужно ещё около 4,42 ГБ на диске. Скрипт создаёт в `work` экспериментальный GGUF с архитектурой `convrot-transport` и теми же данными, что у исходного `INT8 CR`. Для чтения используется `gguf-py` из локального `llama.cpp`. Запускать этот файл через `llama-server` нельзя. Для него в проекте есть отдельная модель `Q8_0`.

## Запуск подготовленного проекта

Из корня проекта в PowerShell 7 выполнить нужную команду. Первая задаёт свой вопрос. Вторая проверяет два контрольных примера. Третья открывает локальный тестовый сервер и работает до Ctrl+C.

```powershell
.venv/Scripts/python.exe -X utf8 scripts/ask.py "Сколько будет 37 умножить на 12? Напиши только число."
.venv/Scripts/python.exe scripts/qwen_cr.py
.venv/Scripts/python.exe scripts/serve_cr.py --port 8095
```

Сервер слушает только `127.0.0.1`. Поддерживаются `GET /v1/models` и `POST /v1/chat/completions`. Один `user`, `temperature 0`, `stream false`, без режима рассуждений, суммарно до 2560 токенов. Сервер вычисляет заданное число шагов и обрезает вывод по первому токену завершения. Это режим проверки времени для фиксированной длины.

## Проверки и замеры

```powershell
.venv/Scripts/python.exe scripts/check_cr.py
.venv/Scripts/python.exe scripts/quality.py ref
.venv/Scripts/python.exe scripts/quality.py cr
.venv/Scripts/python.exe scripts/bench.py work/test-a
.venv/Scripts/python.exe scripts/bench.py work/test-b --order ll,cr,cr,ll
.venv/Scripts/python.exe scripts/collect.py work/summary work/test-a work/test-b
```

Каждому повтору нужен новый каталог. Сравнение предполагает один активный процесс модели. Рабочие файлы, журнал сборки и модели остаются вне Git. Скрипт проверки качества читает один слой исходной модели за раз. Файл `ref.pt` содержит локальные промежуточные состояния. Для проверки архивного эксперимента используется прежний коммит `167f8bc`. Новая установка RustingStrata не загружает.

## Сборка с нуля

Нужны Windows, PowerShell 7, Git, CMake, Ninja, VS 2022 Community с C++, Windows SDK, CUDA Toolkit 13.0, `uv` и Python 3.12 с `PyTorch 2.12.1+cu130`. Локальный BF16-файл берётся по пути из `scripts/prepare-model.ps1`. Скачиваются исходники, зависимости, конфигурация и токенизатор. Подготовка `llama.cpp` на ноутбуке занимает десятки минут.

```powershell
pwsh -NoProfile -File scripts/setup.ps1
work/strata/strata-gguf.exe models/Qwen3-4B-Q8_0.gguf --check
```

Для пересборки только CUDA-модуля используется `scripts/build-cr.ps1`. Конвертер `scripts/convert_cr.py` отказывается перезаписывать готовый или незавершённый файл. Источники и модель привязаны к проверенным ревизиям.

- [Qwen3 4B BF16](https://huggingface.co/Comfy-Org/Z-Image/blob/main/split_files/text_encoders/qwen_3_4b.safetensors) и [конфигурация Qwen](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c).
- [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/a8c760a84ee9d7b03c67db474e3a5a96582e0760) для контрольного GGUF `Q8_0` и сервера.
- Сведения о происхождении и SHA-256 весов хранятся в [cr-conversion.json](results/strata-cr/cr-conversion.json). Лицензия Strata находится в `vendor/Strata/LICENSE`. Архив лаборатории содержит только собственные исходники и результаты измерений.
