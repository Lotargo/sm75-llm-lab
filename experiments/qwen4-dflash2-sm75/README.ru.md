# Qwen4-35B-A3B на 8 GiB Turing (SM75)

[English](README.md) · **Русский** · [Полный архив тестов](results/report.ru.md) · [Сырые данные (`summary.json`)](results/summary.json) · [Патч v2](patches/sm75_avx2_qwen4_v2.patch)

Пропатченный движок **Strata** (`SM75 v2`) и портативная десктопная оболочка (**Strata Studio**), настроенные для запуска `Qwen4-35B-A3B-UD-IQ4_XS` (`trunk40.gguf`, 18.55 GiB + 10.73 GiB PLE шард, контекст 131K, CPU vision `mmproj-BF16.gguf`) на ноутбучной **RTX 2070 Super Mobile 8 GiB (Turing SM75)** с **Intel Core i7-10750H (6C/12T, AVX-2)** и **32 GiB RAM**.

> [!IMPORTANT]
> **Границы совместимости (пропатченный движок vs стоковый Strata):**
> - Здесь используется **кастомный пропатченный движок Strata** (`0.2.40-sm75-v2` / CLI `0.1.92`, базовый коммит `715c2c3`, CUDA `13.0`, `75-real`, `59.0 MiB`) с патчем [sm75_avx2_qwen4_v2.patch](patches/sm75_avx2_qwen4_v2.patch). Это **не** оригинальный стоковый Strata `0.1.79`.
> - **Strata Studio** поставляется именно с этим **пропатченным движком SM75 v2** и встроенным сервером Strata (`serve`, веб-чат, OpenAI/Anthropic API). Не стоит рассчитывать, что накатив оболочку на оригинальный непатченный бинарник Strata, вы получите все те же флаги и те же цифры скорости.
> - **Режим питания Windows (обязательно для максимальной скорости):** при работе в Windows обязательно включайте схему питания **«Высокая производительность»** (`powercfg /setactive SCHEME_MIN` или Панель управления -> Электропитание -> Высокая производительность). В стандартном «Сбалансированном» режиме Windows сбрасывает турбо-частоты CPU при расчёте MoE-экспертов, из-за чего средняя скорость падает с **97.7 tok/s** до **83.2-83.7 tok/s**.
> - Все замеры сняты на **одном конкретном ноутбуке** под Windows 11 Home (`~8 GiB` ОЗУ и `~0.7 GiB` VRAM занято ОС, потолок доступной VRAM `~7.6 GiB`). На других GPU/CPU (Zen 3+, AVX-512, Ampere/Ada/Blackwell) или headless Linux-сервере запас памяти и оптимальные параметры будут другими.
> - **Минимум свободной ОЗУ перед запуском:** перед стартом сервера должно быть свободно **минимум 20 GiB ОЗУ** (закройте тяжёлые браузеры/программы). Если свободной ОЗУ меньше, чем требует `ExpertArena` (`18.25 GiB`), Strata откатится на чтение с SSD и скорость генерации резко упадёт.

## Что изменено относительно стокового Strata

1. **Пропатченный движок SM75 v2 ([sm75_avx2_qwen4_v2.patch](patches/sm75_avx2_qwen4_v2.patch)):**
   - **SM75 INT8 Tensor Core Hyper-Connections + 128-bit SoA (`fused_gr.cu`):** разблокированы INT8 Tensor Cores Turing (`4x mma.sync.aligned.m8n8k16`, `STRATA_HC_Q8_TC=1`) и добавлен in-place 128-битный коалесированный SoA down/up с `__ldcs` (`STRATA_HC_SOA128=1`, `gr_parity` 0 расхождений; этап HC ускорился с `5.10` до `2.66 ms`, ~1.9x, ~270 GB/s GDDR6).
   - **Оптимизация `fetch_blobs_kernel` (`verify_kernels.cu`):** убрано 64-битное деление на каждое слово и добавлены стриминговые `__ldcs`/`__stcs`.
   - **Кастомный AVX-2 путь `IQ4_XS` (`iq_avx2_rows.inl`):** 32-байтные загрузки (по 2 подблока) с расширенными аккумуляторами (0-ULP битово-точно) и очищенный горячий цикл `TY==23`.
   - **Правки верификации и диспетчеризации для Turing (`native_mmvq.cu`, `verify.cpp`, `native_expert.cpp`):** добавлена таблица `kIlRows58_75` (`84 -> 51 ms` на `T=5`), расширен фьюз `native_quantize_q8_1_il` с `<= 4` до `<= 8`, исправлена диспетчеризация `Q4_K` down (`f.d_type == 12`) в `kq256_rows`.
   - **Тюнинг рантайма под Turing:** переход с `--adapt-async 1` на `STRATA_ADAPT_FETCH=2` + `--kv-resident 8192` (`1790` слотов VRAM-кэша экспертов, hit rate `78.8-80.0%`) + проверенные фьюжн-флаги для SM75 (`STRATA_PCIE_FETCH_OVERLAP=1`, `STRATA_SH_Q8_REUSE=1`, `STRATA_SH_STREAM=1`, `STRATA_L2_PF=1`, `STRATA_SMALL_UNR=3`, `STRATA_Q80_ROWS1=1`, `STRATA_PLE_COMPACT=1`, `STRATA_PLE_COPY_STREAM=1`, `STRATA_HC_UPMIX=1`, `STRATA_PF_FUSED_KQ=1`).
2. **Портативная оболочка (`Strata Studio`):**
   - Визуальный выбор файлов модели в ComfyUI-стиле (`checkpoints/`, `packs/`, `tokenizers/`, `dense_overlays/`, `embeddings/`, `ple/`, `mtp/`, `dflash2/`, `profiles/`, `vision/`).
   - Встроенный запуск веб-чата, живые конфиги/сниппеты для OpenCode и OpenAI/Anthropic SDK, выбор языка (`en` по умолчанию, `ru` в Настройках) и минимальная тема по умолчанию.
   - Модели хранятся отдельно и не входят в портативную сборку.

## Портативная GUI-оболочка

Десктопная оболочка для этого пропатченного движка находится в [`strata-studio/`](../../strata-studio/README.ru.md) (скрины, дефолты, сборка и структура портативной папки `models/`).

## Актуальные результаты SM75 v2 (CPU Vision `max_tokens: 512`, `ctx 131K`, `kv int8 --kv-resident 8192`)

Детерминированный (`temperature: 0`) набор из 5 задач (`ru_prose`, `py_code`, `math_reason`, `copy_edit`, `long_ru` ~9.5K контекста) плюс распознавание скриншота на CPU (`vision_cpu`). Все запуски в полном CUDA-pinned режиме `ExpertArena` с `extended251.gguf` и `MTP Q5_K s4`.

| Сборка / схема питания Windows | Слоты | Hit % | Prefill ~9.5K | Принятие | `ru` | `py` | `math` | `copy` | `long` | Медиана | Среднее | Vision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Пропатченный `0.2.40` v1 (Сбаланс., `ab_v1_r1`) | 1712 | 75.7% | 1266.0 | 76.1% | 67.0 | 74.6 | 95.3 | 70.2 | 61.9 | 70.2 | 73.8 | 14.91 s |
| Пропатченный `0.2.40` v2 (Сбаланс., `ab_v2_r1`) | 1766 | **81.1%** | 1257.9 | 79.3% | 77.4 | 84.6 | 105.1 | 78.5 | 70.6 | 78.5 | 83.2 | 13.23 s |
| Пропатченный `0.2.40` v2 (Сбаланс., `ab_v2_r2`) | 1711 | 79.8% | 1243.0 | **80.0%** | 75.9 | 83.4 | 103.1 | 80.3 | 75.7 | 80.3 | 83.7 | 13.60 s |
| Пропатченный `0.2.40` v1 (Высокая, `hp_v1_r1`) | 1740 | 75.8% | 1375.3 | 79.5% | 82.1 | 87.3 | 110.6 | 83.9 | 77.6 | 83.9 | 88.3 | 10.37 s |
| **Пропатченный `0.2.40` v2 (Высокая, `hp_v2_r1`)** | **1790** | 78.8% | **1379.7** | 78.5% | **87.8** | 98.3 | **123.5** | **95.4** | 82.6 | **95.4** | 97.5 | 10.77 s |
| **Пропатченный `0.2.40` v2 (Высокая, `hp_v2_r2`)** | **1790** | 80.0% | 1361.9 | 79.1% | **87.8** | **99.9** | 122.6 | 93.2 | **84.8** | 93.2 | **97.7** | **10.03 s** |

Ключевой прирост от SM75 v2 и схемы питания Windows **Высокая производительность**:
- **+10.6% по среднему / +11-13.7% по медиане относительно v1** в режиме Высокой производительности (`88.3 -> 97.5-97.7 tok/s` среднее, `83.9 -> 93.2-95.4 tok/s` медиана), и **+13% по среднему** в Сбалансированном режиме (`73.8 -> 83.2-83.7 tok/s`).
- **+17% прироста даёт само переключение схемы питания Windows со Сбалансированной на Высокую производительность** (`83.2-83.7 -> 97.5-97.7 tok/s` среднее, CPU Vision `13.23-13.60 s -> 10.03-10.77 s`).
- Зафиксированные пики по отдельным задачам: **123.5 tok/s** (`math_reason`), **99.9 tok/s** (`py_code`), **95.4 tok/s** (`copy_edit`), **87.8 tok/s** (`ru_prose`), **84.8 tok/s** (`long_ru` ~9.5K контекста), **1379.7 tok/s** на длинном префилле и **10.03 s** на CPU vision OCR + ответ.

Полная история экспериментов (DFlash2 vs MTP, GPU vs CPU vision, отсеянные кандидаты, профилирование, тесты потоков/HT, скрининг фьюженов SM75 и SHA-256 паков DFlash2) вынесена в [results/report.ru.md](results/report.ru.md).

## Рекомендуемый профиль

Сохранён в портативной сборке как `Optimum-251-SM75-Custom.json` (`profiles/`):

```text
Питание Windows:    Высокая производительность (обязательно для пиковой скорости CPU-экспертов)
Dense оверлей:      extended251.gguf (он же --embd-gguf)
Драфтер (основной): MTP Q5_K, --spec 4 --spec-min-p 0.5 --mtp-q4 head --mtp-draft-vocab draft_vocab_cyrillic.bin --pool-workers 5
Драфтер (запасной): DFlash2 selq4, --draft-tap block-input --draft-fallback none --draft-conf 0.35 --spec 6, STRATA_DF2_HEAD=native
Vision:             mmproj-BF16.gguf, CPU (gpu: false), max_tokens: 512
Контекст / KV:      --max-context 131072 --kv int8 --kv-resident 8192 --prefill 4096
Память:             --ram-keep-gib 1.0 --vram-reserve-mib 256 --ple-io direct --prompt-cache 5 --conversation-cache-mib 0
Env:                STRATA_SM75_PERF=1, STRATA_SELECT_SIMT=1, STRATA_BF16_TC=1, STRATA_RESIDENT_HEADROOM_GIB=2, STRATA_ARENA_RAM_WAIT_S=0, STRATA_POOL_SPIN_US=200, STRATA_EXP_MODE=8, STRATA_QFUSE=1, STRATA_LFUSE=1, STRATA_GDN_SPLIT=4, STRATA_SIDE_MIXER=2, STRATA_GU_NT512=1, STRATA_HC_Q8_TC=1, STRATA_HC_SOA128=1, STRATA_HC_WIDE=0, STRATA_ADAPT_FETCH=2, STRATA_PCIE_FETCH_OVERLAP=1, STRATA_SH_Q8_REUSE=1, STRATA_SH_STREAM=1, STRATA_L2_PF=1, STRATA_SMALL_UNR=3, STRATA_Q80_ROWS1=1, STRATA_PLE_COMPACT=1, STRATA_PLE_COPY_STREAM=1, STRATA_HC_UPMIX=1, STRATA_PF_FUSED_KQ=1, STRATA_WDDM_SHARED_RESERVE_MIB=256
```

Примечания:
- `--mtp-q4 head` и `--mtp-draft-vocab` не снижают качество ответов: каждый черновой токен строго проверяется основной моделью.
- `STRATA_ADAPT_FETCH=2` заменяет `--adapt-async 1` в SM75 v2 и поднимает попадание в VRAM-кэш экспертов с `~75.7%` до `78.8-80.0%`.
- На Comet Lake `i7-10750H` оставляем `STRATA_KQ256=0` (не задан); на Zen 3+ стоит проверить `STRATA_KQ256=1 STRATA_KQ256_ZEN3=1`.
- Отсеяно на SM75 (не включать): `STRATA_HC_Q8_TC=2`, `STRATA_DENSE_I8_TC_MIN_T=3`, `STRATA_Q8_INPLACE=1`, `STRATA_IQ_MT_MIN=1`.
- Если нужен больший запас VRAM под рабочий стол, поставьте `--vram-reserve-mib 512`.
