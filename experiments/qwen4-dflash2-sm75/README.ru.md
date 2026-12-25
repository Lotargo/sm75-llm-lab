# Qwen4-35B-A3B на 8 GiB Turing (SM75)

[English](README.md) · **Русский** · [Полный архив тестов](results/report.ru.md) · [Сырые данные (`summary.json`)](results/summary.json) · [Патч](patches/sm75_avx2_qwen4_v1.patch)

Пропатченный движок **Strata** и портативная десктопная оболочка (**Strata Studio**), настроенные для запуска `Qwen4-35B-A3B-UD-IQ4_XS` (`trunk40.gguf`, 18.55 GiB + 10.73 GiB PLE шард, контекст 131K, CPU vision `mmproj-BF16.gguf`) на ноутбучной **RTX 2070 Super Mobile 8 GiB (Turing SM75)** с **Intel Core i7-10750H (6C/12T, AVX-2)** и **32 GiB RAM**.

> [!IMPORTANT]
> **Границы совместимости (пропатченный движок vs стоковый Strata):**
> - Здесь используется **кастомный пропатченный движок Strata** (`0.2.40-sm75-custom`, базовый коммит `715c2c3`, CUDA `13.0`, `75-real`, `66.9 MB`) с патчем [sm75_avx2_qwen4_v1.patch](patches/sm75_avx2_qwen4_v1.patch). Это **не** оригинальный стоковый Strata `0.1.79`.
> - **Strata Studio** это графическая оболочка вокруг **этого пропатченного** движка и встроенного сервера Strata (`serve`, веб-чат, OpenAI/Anthropic API). Не стоит рассчитывать, что накатив оболочку на оригинальный непатченный бинарник Strata, вы получите все те же флаги и те же цифры скорости.
> - Все замеры сняты на **одном конкретном ноутбуке** под Windows 11 Home (`~8 GiB` ОЗУ и `~0.7 GiB` VRAM занято ОС, потолок доступной VRAM `~7.6 GiB`). На других GPU/CPU (Zen 3+, AVX-512, Ampere/Ada/Blackwell) или headless Linux-сервере запас памяти и оптимальные параметры будут другими.
> - **Минимум свободной ОЗУ перед запуском:** перед стартом сервера должно быть свободно **минимум 20 GiB ОЗУ** (закройте тяжёлые браузеры/программы). Если свободной ОЗУ меньше, чем требует `ExpertArena` (`18.25 GiB`), Strata откатится на чтение с SSD и скорость генерации резко упадёт.

## Что изменено относительно стокового Strata

1. **Пропатченный движок ([sm75_avx2_qwen4_v1.patch](patches/sm75_avx2_qwen4_v1.patch)):**
   - Кастомный AVX-2 путь `IQ4_XS` с 32-байтными загрузками (по 2 подблока) и расширенными аккумуляторами (0-ULP битово-точно).
   - Добавлена таблица `kIlRows58_75` для Turing SM75, убирающая провал задержки на окнах `T = 5..6` (`84 -> 51 ms` на `T=5`).
   - Расширен фьюз `native_quantize_q8_1_il` с `<= 4` до `<= 8`.
   - Исправлена диспетчеризация `Q4_K` down (`f.d_type == 12`) в `kq256_rows`.
2. **Портативная оболочка (`Strata Studio`):**
   - Визуальный выбор файлов модели в ComfyUI-стиле (`checkpoints/`, `packs/`, `tokenizers/`, `dense_overlays/`, `embeddings/`, `ple/`, `mtp/`, `dflash2/`, `profiles/`, `vision/`).
   - Встроенный запуск веб-чата, живые конфиги/сниппеты для OpenCode и OpenAI/Anthropic SDK, выбор языка (`en` по умолчанию, `ru` в Настройках) и минимальная тема по умолчанию.
   - Модели хранятся отдельно и не входят в портативную сборку.

## Портативная GUI-оболочка

Десктопная оболочка для этого пропатченного движка находится в [`strata-studio/`](../../strata-studio/README.ru.md) (скрины, дефолты, сборка и структура портативной папки `models/`).

## Финальные лучшие результаты (CPU Vision `max_tokens: 512`, `ctx 131K`, `kv int8 --kv-resident 16384`)

Детерминированный (`temperature: 0`) набор из 5 задач (`ru_prose`, `py_code`, `math_reason`, `copy_edit`, `long_ru` ~9.5K контекста) плюс распознавание скриншота на CPU (`vision_cpu`). Все запуски в полном CUDA-pinned режиме `ExpertArena` с `extended251.gguf` и `MTP Q5_K s4`.

| Сборка / конфигурация | Prefill ~9.5K | Принятие | `ru` | `py` | `math` | `copy` | `long` | Медиана | Среднее | Vision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Стоковый `0.1.79` + MTP `s4` (Фаза 4, до тюнинга) | 1275.1 | 79.8% | 60.8 | 73.9 | 91.1 | 68.1 | 65.5 | 68.1 | 71.9 | 11.68 s |
| Стоковый `0.1.79` + 6 SM75-фьюженов (`r3_stock_all`) | 1335.5 | **80.8%** | 76.8 | 87.8 | 110.5 | 81.1 | 78.3 | 81.1 | 86.9 | 9.83 s |
| **Пропатченный `0.2.40` (`r2_custom_nokq`)** | **1365.6** | 78.7% | 80.9 | 89.5 | 110.0 | **85.0** | **80.1** | **85.0** | **89.1** | **9.61 s** |
| **Пропатченный `0.2.40` (`r3_custom_all`)** | 1364.2 | 79.9% | **82.9** | **90.0** | **111.6** | 84.6 | 75.0 | 84.6 | 88.8 | 9.85 s |

`custom_all` обогнал `stock_all` в **3 из 3** чередующихся парных A/B-раундов по среднему decode, медиане и префиллу. Зафиксированные пики по отдельным метрикам: **111.6 tok/s** (`math_reason`), **90.1 tok/s** (`py_code`), **1466.7 tok/s** на длинном префилле и **9.61 s** на CPU vision OCR + ответ.

Полная история экспериментов (DFlash2 vs MTP, GPU vs CPU vision, отсеянные кандидаты, профилирование, тесты потоков/HT, скрининг фьюженов SM75, warm-up задержки окон и SHA-256 паков DFlash2) вынесена в [results/report.ru.md](results/report.ru.md).

## Рекомендуемый профиль

Сохранён в портативной сборке как `Optimum-251-SM75-Custom.json` (`profiles/`):

```text
Dense оверлей:      extended251.gguf (он же --embd-gguf)
Драфтер (основной): MTP Q5_K, --spec 4 --spec-min-p 0.5 --mtp-q4 head --mtp-draft-vocab draft_vocab_cyrillic.bin --adapt-async 1 --pool-workers 5
Драфтер (запасной): DFlash2 selq4, --draft-tap block-input --draft-fallback none --draft-conf 0.35 --spec 6, STRATA_DF2_HEAD=native
Vision:             mmproj-BF16.gguf, CPU (gpu: false), max_tokens: 512
Контекст / KV:      --max-context 131072 --kv int8 --kv-resident 16384 --prefill 4096
Память:             --ram-keep-gib 0.5 --vram-reserve-mib 256 --ple-io direct --prompt-cache 5 --conversation-cache-mib 0
Env:                STRATA_SM75_PERF=1, STRATA_SELECT_SIMT=1, STRATA_BF16_TC=1, STRATA_RESIDENT_HEADROOM_GIB=2, STRATA_ARENA_RAM_WAIT_S=0, STRATA_POOL_SPIN_US=200, STRATA_EXP_MODE=8, STRATA_QFUSE=1, STRATA_LFUSE=1, STRATA_GDN_SPLIT=4, STRATA_SIDE_MIXER=2, STRATA_GU_NT512=1, STRATA_WDDM_SHARED_RESERVE_MIB=256
```

Примечания:
- `--mtp-q4 head`, `--mtp-draft-vocab` и `--adapt-async 1` не снижают качество ответов: каждый черновой токен строго проверяется основной моделью.
- На Comet Lake `i7-10750H` оставляем `STRATA_KQ256=0` (не задан); на Zen 3+ стоит проверить `STRATA_KQ256=1 STRATA_KQ256_ZEN3=1`.
- Если нужен больший запас ОЗУ/VRAM под рабочий стол, ставьте `--ram-keep-gib 1.0` и `--vram-reserve-mib 512`.
