# SM75 LLM Lab

[English](README.md) · **Русский** · [Лицензия Apache-2.0](LICENSE) · [Уведомления](NOTICE.md)

Монорепозиторий для исследований запуска LLM на **NVIDIA Turing (SM75, ноутбучная RTX 2070 Super Mobile 8 GiB)**: патчи движка, портативная GUI-оболочка, автономный конвертер и архив замеров.

Веса моделей в репозитории не хранятся и не распространяются.

## Карта репозитория

| Путь | Назначение |
| --- | --- |
| [`strata-studio/`](strata-studio/README.ru.md) | **Strata Studio** - портативная Windows GUI-оболочка (`en`/`ru`, тема `minimal` по умолчанию, переносимая структура `models/`, живые сниппеты OpenCode/OpenAI/Anthropic/SDK, скриншоты) |
| [`dense_converter/`](dense_converter/README.ru.md) | **Strata Forge** - портативный Windows GUI и CLI конвертер (`en`/`ru`, тема `minimal` по умолчанию): универсальный квантователь LLM / MoE со смешанной точностью в `.gguf` + нативные ComfyUI ConvRot `.safetensors` для диффузии и энкодеров |
| [`experiments/qwen4-dflash2-sm75/`](experiments/qwen4-dflash2-sm75/README.ru.md) | **Qwen4-35B-A3B** на SM75: актуальные результаты SM75 v2, патч движка ([`sm75_avx2_qwen4_v2.patch`](experiments/qwen4-dflash2-sm75/patches/sm75_avx2_qwen4_v2.patch)), полный архив тестов ([`results/report.ru.md`](experiments/qwen4-dflash2-sm75/results/report.ru.md)) и сырые данные [`summary.json`](experiments/qwen4-dflash2-sm75/results/summary.json) |
| [`experiments/qwen4-cr75/`](experiments/qwen4-cr75/README.md) | Более ранние тесты проекций Qwen4 SM75 и архив патчей |
| [`experiments/krea2-fast-sm75/`](experiments/krea2-fast-sm75/README.md) | Бенчмарки быстрого стека Krea 2 / Moody v4 |
| [`experiments/tekken8-proxy-arbiter/`](experiments/tekken8-proxy-arbiter/) · [`notes/09.tekken8-ue5-sm75-proxy-arbiter.ru.md`](notes/09.tekken8-ue5-sm75-proxy-arbiter.ru.md) | **Tekken 8 (UE5.2 / DX12):** прокси-арбитр SM75 (`dxgi.dll` v2.8), нативный менеджер профилей `nvapi64.dll` DRS ([`nv_sm75_profile.py`](experiments/tekken8-proxy-arbiter/scripts/nv_sm75_profile.py)), замеры PresentMon и универсальный справочник оптимизации UE5/DX12 (**стабильные 60 FPS в 4K Ultra + DLSS Performance** на 8 GiB SM75) |
| [`cuda/`](cuda/) · [`scripts/`](scripts/) · [`results/`](results/) | Архив экспериментов `Qwen3 4B` SM75 (`INT8 ConvRot`, `W4A4 ConvRot`, `TQK6/7`, `llama.cpp Q8_0`) и отчёты замеров |

## Граница совместимости (пропатченный движок vs стоковый Strata)

> [!IMPORTANT]
> - Цифры по **Qwen4-35B-A3B** получены на **кастомно пропатченном движке Strata** (`0.2.40-sm75-v2` / CLI `0.1.92`, базовый коммит `715c2c3`, CUDA `13.0`, `75-real`) с патчем [`sm75_avx2_qwen4_v2.patch`](experiments/qwen4-dflash2-sm75/patches/sm75_avx2_qwen4_v2.patch). Это **не** стоковый Strata `0.1.79`.
> - **Strata Studio** поставляется именно с этим пропатченным движком SM75 v2 (`75-real`, GPU Turing) и сервером Strata (`serve`). При подстановке оригинального бинарника не гарантируется поддержка всех флагов и совпадение скоростей.
> - **Режим питания Windows:** при работе в Windows обязательно включайте схему питания **«Высокая производительность»** (High Performance). В стандартном «Сбалансированном» режиме процессор сбрасывает частоты на CPU-экспертах, и средняя скорость Qwen4-35B-A3B падает с `97.7` до `83.2-83.7 tok/s`.
> - Все замеры сняты на одном ноутбуке (`RTX 2070 Super Mobile 8 GiB`, `Intel Core i7-10750H` 6C/12T AVX-2, `32 GiB` DDR4-2933, Windows 11 Home). На другом железе или headless Linux-сервере запас памяти и оптимальные флаги будут другими.
> - **Минимум свободной ОЗУ перед запуском (`Qwen4-35B-A3B`):** перед стартом движка должно быть свободно **минимум 20 GiB ОЗУ** (закройте тяжёлые браузеры/программы). Иначе Strata выпадет из CUDA-pinned `ExpertArena` (`0` чтений с SSD) в чтение с диска и скорость генерации резко просядет.

## Краткие итоги (`Qwen4-35B-A3B`, `ctx 131K`, CPU Vision `max_tokens: 512`)

Замеры на Windows 11 в режиме питания **Высокая производительность** (плюс сравнение со **Сбалансированным** режимом):

| Сборка / схема питания | Prefill ~9.5K | Принятие | Медиана | Среднее | Пик math | Vision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Пропатченный `0.2.40` v1 (Сбалансированная, `ab_v1_r1`) | 1266.0 | 76.1% | 70.2 | 73.8 | 95.3 | 14.91 s |
| Пропатченный `0.2.40` v2 (Сбалансированная, `ab_v2_r2`) | 1243.0 | **80.0%** | 80.3 | 83.7 | 103.1 | 13.60 s |
| Пропатченный `0.2.40` v1 (Высокая произв., `hp_v1_r1`) | 1375.3 | 79.5% | 83.9 | 88.3 | 110.6 | 10.37 s |
| **Пропатченный `0.2.40` v2 (Высокая произв., `hp_v2_r1`)** | **1379.7** | 78.5% | **95.4** | 97.5 | **123.5** | 10.77 s |
| **Пропатченный `0.2.40` v2 (Высокая произв., `hp_v2_r2`)** | 1361.9 | 79.1% | 93.2 | **97.7** | 122.6 | **10.03 s** |

Подробная таблица по задачам и рекомендуемый профиль лежат в [`experiments/qwen4-dflash2-sm75/README.ru.md`](experiments/qwen4-dflash2-sm75/README.ru.md), полный архив замеров: в [`experiments/qwen4-dflash2-sm75/results/report.ru.md`](experiments/qwen4-dflash2-sm75/results/report.ru.md).

## Аппаратный арбитр для UE5 / DX12 (`Tekken 8`, 4K Ultra + DLSS Performance на 8 GiB SM75)

Те же принципы управления железом (`dxgi_proxy.cpp` v2.8 + нативный скрипт `nvapi64.dll` DRS [`nv_sm75_profile.py`](experiments/tekken8-proxy-arbiter/scripts/nv_sm75_profile.py) + `nvngx_dlss.dll` `3.7.20` с драйверным Preset E + выверенные `Engine.ini` / `GameUserSettings.ini`) позволили перевести Tekken 8 от `115.2 с` стоковых макро-фризов и частот `770 MHz` к плавному бою без статтеров в **4K (`3840x2160`) Ultra + DLSS Performance (60 FPS)**: средняя частота GPU выросла до `1596-1643 MHz`, время компиляции PSO упало на `-99.2%` (`160.6 с -> 1.3 с`), а также была найдена и устранена утечка `1.26 GiB` GDDR6 в самом `NVIDIA Overlay.exe`.

Полная таблица первопричин, отдельная таблица отклонённых A/B-экспериментов и точные характеристики железа, ПО и настроек графики собраны в [`notes/09.tekken8-ue5-sm75-proxy-arbiter.ru.md`](notes/09.tekken8-ue5-sm75-proxy-arbiter.ru.md) ([English](notes/09.tekken8-ue5-sm75-proxy-arbiter.md)) как универсальное руководство для оптимизации UE5/DX12-игр на любых видеокартах.

## Связанные репозитории

- [sm75-quant-lab](https://github.com/Lotargo/sm75-quant-lab) - публичные бенчмарки и инструменты диффузии/энкодеров
- [sm75-quant-studio](https://github.com/Lotargo/sm75-quant-studio) - Windows GUI/CLI конвертер
- [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75) - точный побайтный эталон RGB
- [Оригинальный Strata](https://github.com/Niko1221/Strata/tree/715c2c3b1d19d4b87b1a930e20a3286d25765d11)
