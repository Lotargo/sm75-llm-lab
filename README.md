# SM75 LLM Lab

Локальный проект для RTX 2070 Super 8 ГиБ. Текущий эксперимент проверяет прямую конвертацию Qwen3 4B из BF16 в INT8 ConvRot и сравнивает работу полученной модели с llama.cpp Q8_0.

[Текущие результаты](results/strata-cr/report.md) · [Сводка](results/strata-cr/combined.json) · [Точность](results/strata-cr/quality.json) · [Архив первого сравнения](results/qwen3-4b-q8_0/report.md)

## Граница интеграции

[Оригинал Strata](https://github.com/Niko1221/Strata/tree/715c2c3b1d19d4b87b1a930e20a3286d25765d11) загружен без правок. Локальная сборка утилит strata-gguf и strata-plan сконфигурирована с CUDA 75. Штатный проверяющий модуль для Flash-Next ожидает qwen4exp и отклоняет плотную qwen3. В этой ревизии нет штатного пути для Qwen3 4B с INT8 CR. Проверка архитектуры сохранена в [журнале](results/strata-cr/strata-check.txt). Утилита может завершаться с кодом 0 даже при сообщении FAIL.

Код в cuda/cr.cu собирается в отдельную DLL вместе с исходными elementwise.cu и bf16_gemv.cu из Strata. Используются RMSNorm, SiLU, преобразование FP32 в BF16, выходная проекция BF16 и макрос STRATA_DP4A. Модель и её кеш обслуживает scripts/qwen_cr.py. Поворот Адамара по 256 каналов, квантование активаций и однострочное умножение реализованы в локальном модуле. На входе torch._int_mm умножает INT8 с накоплением INT32, при генерации работает CUDA Graph с DP4A. Для RoPE, внимания и работы с тензорами используется PyTorch. Штатный сервер Strata, его маршрутизация экспертов и готовые модели MoE в эксперимент не входят.

## Запуск подготовленного проекта

Из корня проекта в PowerShell 7 выполнить нужную команду. Первая задаёт свой вопрос. Вторая проверяет два контрольных примера. Третья открывает локальный тестовый сервер и работает до Ctrl+C.

```powershell
.venv/Scripts/python.exe -X utf8 scripts/ask.py "Сколько будет 37 умножить на 12? Напиши только число."
.venv/Scripts/python.exe scripts/qwen_cr.py
.venv/Scripts/python.exe scripts/serve_cr.py --port 8095
```

Сервер слушает только 127.0.0.1. Поддерживаются GET /v1/models и POST /v1/chat/completions. Один user, temperature 0, stream false, без режима рассуждений, суммарно до 2560 токенов. Сервер вычисляет заданное число шагов и обрезает вывод по первому токену завершения. Это режим проверки времени для фиксированной длины.

## Проверки и замеры

```powershell
.venv/Scripts/python.exe scripts/check_cr.py
.venv/Scripts/python.exe scripts/quality.py ref
.venv/Scripts/python.exe scripts/quality.py cr
.venv/Scripts/python.exe scripts/bench.py work/test-a
.venv/Scripts/python.exe scripts/bench.py work/test-b --order ll,cr,cr,ll
.venv/Scripts/python.exe scripts/collect.py work/summary work/test-a work/test-b
```

Каждому повтору нужен новый каталог. Сравнение предполагает один активный процесс модели. Рабочие файлы, журнал сборки и модели остаются вне Git. Скрипт проверки качества читает один слой исходной модели за раз. Файл ref.pt содержит локальные промежуточные состояния. Для проверки архивного эксперимента используется прежний коммит 167f8bc. Новая установка RustingStrata не загружает.

## Сборка с нуля

Нужны Windows, PowerShell 7, Git, CMake, Ninja, VS 2022 Community с C++, Windows SDK, CUDA Toolkit 13.0, uv и Python 3.12 с PyTorch 2.12.1+cu130. Локальный BF16-файл берётся по пути из scripts/prepare-model.ps1. Скачиваются исходники, зависимости, конфигурация и токенизатор. Подготовка llama.cpp на ноутбуке занимает десятки минут.

```powershell
pwsh -NoProfile -File scripts/setup.ps1
work/strata/strata-gguf.exe models/Qwen3-4B-Q8_0.gguf --check
```

Для пересборки только CUDA-модуля используется scripts/build-cr.ps1. Конвертер scripts/convert_cr.py отказывается перезаписывать готовый или незавершённый файл. Источники и модель привязаны к проверенным ревизиям.

- [Qwen3 4B BF16](https://huggingface.co/Comfy-Org/Z-Image/blob/main/split_files/text_encoders/qwen_3_4b.safetensors) и [конфигурация Qwen](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c).
- [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/a8c760a84ee9d7b03c67db474e3a5a96582e0760) для контрольного GGUF Q8_0 и сервера.
- Сведения о происхождении и SHA-256 весов хранятся в [cr-conversion.json](results/strata-cr/cr-conversion.json). Лицензия Strata находится в vendor/Strata/LICENSE. Архив лаборатории содержит только собственные исходники и результаты измерений.
