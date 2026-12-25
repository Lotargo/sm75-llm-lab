# SM75 LLM Lab

[English](README.md) · **Русский** · [Лицензия Apache-2.0](LICENSE) · [Уведомления](NOTICE.md)

Монорепозиторий для исследований запуска LLM на **NVIDIA Turing (SM75, ноутбучная RTX 2070 Super Mobile 8 GiB)**: патчи движка, портативная GUI-оболочка, автономный конвертер и архив замеров.

Веса моделей в репозитории не хранятся и не распространяются.

## Карта репозитория

| Путь | Назначение |
| --- | --- |
| [`strata-studio/`](strata-studio/README.ru.md) | **Strata Studio** - портативная Windows GUI-оболочка (`en`/`ru`, тема `minimal` по умолчанию, переносимая структура `models/`, живые сниппеты OpenCode/OpenAI/Anthropic/SDK, скриншоты) |
| [`dense_converter/`](dense_converter/README.ru.md) | **Strata Forge** - портативный Windows GUI и CLI конвертер (`en`/`ru`, тема `minimal` по умолчанию): универсальный квантователь LLM / MoE со смешанной точностью в `.gguf` + нативные ComfyUI ConvRot `.safetensors` для диффузии и энкодеров |
| [`experiments/qwen4-dflash2-sm75/`](experiments/qwen4-dflash2-sm75/README.ru.md) | **Qwen4-35B-A3B** на SM75: финальные лучшие результаты, патч движка ([`sm75_avx2_qwen4_v1.patch`](experiments/qwen4-dflash2-sm75/patches/sm75_avx2_qwen4_v1.patch)), полный архив тестов ([`results/report.ru.md`](experiments/qwen4-dflash2-sm75/results/report.ru.md)) и сырые данные [`summary.json`](experiments/qwen4-dflash2-sm75/results/summary.json) |
| [`experiments/qwen4-cr75/`](experiments/qwen4-cr75/README.md) | Более ранние тесты проекций Qwen4 SM75 и архив патчей |
| [`experiments/krea2-fast-sm75/`](experiments/krea2-fast-sm75/README.md) | Бенчмарки быстрого стека Krea 2 / Moody v4 |
| [`cuda/`](cuda/) · [`scripts/`](scripts/) · [`results/`](results/) | Архив экспериментов `Qwen3 4B` SM75 (`INT8 ConvRot`, `W4A4 ConvRot`, `TQK6/7`, `llama.cpp Q8_0`) и отчёты замеров |

## Граница совместимости (пропатченный движок vs стоковый Strata)

> [!IMPORTANT]
> - Цифры по **Qwen4-35B-A3B** получены на **кастомно пропатченном движке Strata** (`0.2.40-sm75-custom`, базовый коммит `715c2c3`, CUDA `13.0`, `75-real`) с патчем [`sm75_avx2_qwen4_v1.patch`](experiments/qwen4-dflash2-sm75/patches/sm75_avx2_qwen4_v1.patch). Это **не** стоковый Strata `0.1.79`.
> - **Strata Studio** собрана как оболочка вокруг этого пропатченного движка и сервера Strata (`serve`). При подстановке оригинального бинарника не гарантируется поддержка всех флагов и совпадение скоростей.
> - Все замеры сняты на одном ноутбуке (`RTX 2070 Super Mobile 8 GiB`, `Intel Core i7-10750H` 6C/12T AVX-2, `32 GiB` DDR4-2933, Windows 11 Home). На другом железе или headless Linux-сервере запас памяти и оптимальные флаги будут другими.
> - **Минимум свободной ОЗУ перед запуском (`Qwen4-35B-A3B`):** перед стартом движка должно быть свободно **минимум 20 GiB ОЗУ** (закройте тяжёлые браузеры/программы). Иначе Strata выпадет из CUDA-pinned `ExpertArena` (`0` чтений с SSD) в чтение с диска и скорость генерации резко просядет.

## Краткие итоги (`Qwen4-35B-A3B`, `ctx 131K`, CPU Vision `max_tokens: 512`)

| Сборка | Prefill ~9.5K | Принятие | Медиана | Среднее | Vision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Стоковый `0.1.79` + MTP `s4` (до тюнинга) | 1275.1 | 79.8% | 68.1 | 71.9 | 11.68 s |
| Стоковый `0.1.79` + 6 SM75-фьюженов | 1335.5 | **80.8%** | 81.1 | 86.9 | 9.83 s |
| **Пропатченный `0.2.40` (`r2_custom_nokq`)** | **1365.6** | 78.7% | **85.0** | **89.1** | **9.61 s** |

Подробная таблица по задачам и рекомендуемый профиль лежат в [`experiments/qwen4-dflash2-sm75/README.ru.md`](experiments/qwen4-dflash2-sm75/README.ru.md), полный архив замеров: в [`experiments/qwen4-dflash2-sm75/results/report.ru.md`](experiments/qwen4-dflash2-sm75/results/report.ru.md).

## Связанные репозитории

- [sm75-quant-lab](https://github.com/Lotargo/sm75-quant-lab) - публичные бенчмарки и инструменты диффузии/энкодеров
- [sm75-quant-studio](https://github.com/Lotargo/sm75-quant-studio) - Windows GUI/CLI конвертер
- [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75) - точный побайтный эталон RGB
- [Оригинальный Strata](https://github.com/Niko1221/Strata/tree/715c2c3b1d19d4b87b1a930e20a3286d25765d11)
