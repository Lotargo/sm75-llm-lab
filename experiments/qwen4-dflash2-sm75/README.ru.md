# Отчёт: DFlash2 vs MTP и оптимизация Qwen4-35B-A3B на 8 GiB SM75

Дата: 2026-12-25

## Оборудование и движок

- GPU: RTX 2070 Super Mobile 8 GiB (Turing SM75, PCIe Gen3 x16, 115 W TDP)
- CPU: Intel Core i7-10750H (6C/12T, AVX-2)
- RAM: 32 GiB
- OS: Microsoft Windows 11 Home Single Language `10.0.26300` (Build `26300`), драйвер NVIDIA `621.47`
- Протестированные движки:
  - Стоковый Strata `0.1.79` (коммит `bda530469671`, CUDA `13.0`, archs `75/86/89/120`, 236.9 MB)
  - Пропатченный Strata `0.2.40` (базовый коммит `715c2c3`, CUDA `13.0`, `75-real`, 66.9 MB, патч: [sm75_avx2_qwen4_v1.patch](patches/sm75_avx2_qwen4_v1.patch))
- Модель: `Qwen4-35B-A3B-UD-IQ4_XS` (`trunk40.gguf`, 18.55 GiB + PLE шард Unsloth 10.73 GiB)
- Vision проектор: `mmproj-BF16.gguf` (861 MiB, BF16 обязателен для `strata-vision`)
- Сводные данные: [summary.json](results/summary.json)

> [!NOTE]
> **Ограничения десктопной ОС и оговорка про серверную среду:** Все замеры выполнялись внутри рабочей десктопной ОС (`Windows 11 Home 10.0.26300`, Build `26300`). В системе уже было занято **~8 GiB ОЗУ** (`24.27 GiB` свободно в чистом простое из `31.84 GiB`), **~0.7 GiB (`675 MiB`) VRAM** постоянно удерживалось ОС/рабочим столом, и сама ОС не позволяла превысить **~7.6 GiB доступной VRAM** (`7229 MiB` свободно в простое из `8192 MiB`). В серверной среде (например, на Linux server без графической оболочки) был бы ощутимый дополнительный запас по ОЗУ и VRAM под кэш экспертов. Однако **такие тесты не проводились**, поэтому утверждать, что на Linux server результат гарантированно и значительно вырастет, нельзя: это лишь догадка, хотя она и не противоречит здравому смыслу.

> [!IMPORTANT]
> **Привязка к конкретному железу:** Все патчи, таблицы warp-row, число потоков и флаги окружения подбирались и проверялись конкретно под эту конфигурацию (`RTX 2070 Super Mobile 8 GiB` Turing SM75, `Intel Core i7-10750H` 6C/12T AVX-2, двухканальная DDR4-2933). При использовании процессора или видеокарты другой архитектуры (Zen 3/4/5, AVX-512, Ampere, Ada, Blackwell, AMD/Intel GPU) может потребоваться дополнительная оптимизация и переподбор параметров.

## Набор тестов

Пять детерминированных (`temperature: 0`) задач плюс проверка зрения на CPU:

- `ru_prose`: русское техническое объяснение (260 токенов, без размышлений)
- `py_code`: `LRUCache` на Python через `OrderedDict` с тестами (320-650 токенов, без размышлений)
- `math_reason`: задача о встрече двух поездов (420-900 токенов, `reasoning_effort: high`, проверка `16:33:53` и `166.67 км`)
- `copy_edit`: точечная правка класса Python (добавление `peek(self)` и типов, 320 токенов, без размышлений)
- `long_ru`: длинный промпт ~8K-9.5K токенов (TypeScript + разбор на русском, 260 токенов)
- `vision_cpu`: OCR, интерфейс и цвета на скриншоте на русском (`max_tokens: 512`, `gpu: false`)

## Паки DFlash2

Собраны из `RadixArk/Qwen4-35B-A3B-Dflash2` (ревизия `e2d573467f835d61d460885e34eb2b0fdd52f187`, Apache-2.0) через `dflash2_pack.py`:

| Пак | Байт | SHA-256 | Совпадает с пином |
| --- | ---: | --- | --- |
| `qwen4-35b-a3b-dflash2.q4_0.pack` | `405,419,008` | `b7db0283da0ac68ee28a338876ca71216af285f958b65a2e5af6d4352d6d0476` | Да |
| `qwen4-35b-a3b-dflash2.q4_0-selq4.pack` | `222,655,488` | `af02d7e35c0f6f48124096cd695a823e15ae10e3c3770e63493dc8475ab946c3` | Да |

### Обязательные флаги DFlash2 в Strata 0.1.79

- `--draft-tap block-input` обязателен на `0.1.79` (по умолчанию там `output`).
- `STRATA_DF2_HEAD=native` обязателен для русского языка на 8 GiB VRAM: переиспользует полную голову `248,320` токенов вместо урезанного `draft_vocab.bin` (`106,299`).
- Без `--mtp` и без `STRATA_DF2_HEAD=native` требуется явный `--mtp-draft-vocab`, иначе движок завершается с кодом `2`.

## Ключевые выводы

### DFlash2 против MTP (Фаза 1, `dense-mixed-v1`, `--ram-keep-gib 4`, без vision)

| Конфиг | Слотов VRAM | Своб. VRAM | Prefill ~8K | Принятие | `ru` / `py` / `math` / `copy` / `long` | Медиана | Среднее |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `mtp_mixed_s4` | 1379 | 798 MiB | 1244.2 | **80.1%** | **69 / 83 / 86 / 85 / 70** | **59.5** | **61.0** |
| `mtp_mixed_s5_cost` | 1396 | 818 MiB | 1242.8 | 78.3% | 62 / 86 / 86 / 94 / 58 | 58.6 | 58.5 |
| `df2_selq4_mixed_dv_s6` | 1409 | 901 MiB | 1223.1 | 58.9% | 18 / 74 / 81 / 79 / 29 | 55.0 | 52.0 |
| `df2_selq4_mixed_nat_s6` | **1515** | 940 MiB | **1246.1** | 66.4% | 38 / 77 / 83 / 89 / 37 | 55.8 | 54.4 |
| `df2_bf16_mixed_dv_s6` | 1302 | 909 MiB | 1224.8 | 60.8% | 25 / 66 / 85 / 84 / 34 | 53.8 | 52.1 |
| `df2_bf16_mixed_nat_s6` | 1408 | **973 MiB** | 1231.2 | 67.8% | 41 / 79 / 82 / 87 / 38 | 57.0 | 54.3 |

Переход с `draft_vocab.bin` на `STRATA_DF2_HEAD=native` дал `+106` слотов VRAM (`1409 -> 1515`), `+7.5 п.п.` принятия (`58.9% -> 66.4%`) и `+24.5%` на русском тексте (`33.4 -> 41.6 tok/s`). Тем не менее родной `Q5_K` MTP всё равно обгоняет RadixArk DFlash2 на русском (`69-70%` против `38-41%`).

По тюнингу DFlash2 (Фаза 2) оптимум остался `--spec 6 --draft-conf 0.35`:
- `--spec 8 --draft-conf 0.25`: провал на русском (`24.2 tok/s`, медиана `41.9`).
- `--spec 6 --draft-conf 0.55`: принятие выросло до `76.8%`, но короткое окно срезало медиану до `51.8`.

### Vision: GPU против CPU на 8 GiB VRAM

- GPU vision (`"gpu": true`) включает `--vram-elastic` в resident-режиме и резервирует `2048 MiB VRAM` (игнорируя `--vram-reserve-mib 640`). Кэш падает с `1381` до `667` слотов, начинаются `11,913` чтений с SSD, префилл падает до `439 tok/s`, decode до `38-43 tok/s`.
- CPU vision (`"gpu": false`, `"max_tokens": 512`) забирает `0 MiB VRAM`, сохраняет все `1,450-1,727` слотов и распознаёт скриншот (OCR + цвета + элементы UI) за `11.7-13.6 s`.

### Включение полного CUDA-pinned `ExpertArena` (`--ram-keep-gib 2`)

На 32 GiB RAM в Windows 11 перед запуском свободно около `20.5-21.3 GiB`, а `ExpertArena` требует `18.25 GiB`.
- При `--ram-keep-gib 4` (и на границе `3`) движок откатывается в `FileExpertSource` resident-режим (`~62-63 tok/s`).
- При `--ram-keep-gib 2` (`STRATA_RESIDENT_HEADROOM_GIB=2`, `STRATA_ARENA_RAM_WAIT_S=0`) стабильно включается полный `ExpertArena` (`12 GiB` CUDA-pinned + `4.1 GiB` VirtualLock + PCIe compute share + `#4870` адаптивный тир): **`+14%` к средней скорости (`63.0 -> 71.9 tok/s`) и `0` чтений с SSD**.

### Финальное сравнение (всё с CPU Vision `max_tokens: 512`, `ctx 131K`, `kv int8 --kv-resident 16384`, `prefill 4096`)

| Конфигурация | Режим | Слоты | Своб. VRAM | Hit rate | Prefill ~9K | Принятие | `ru` | `py` | `math` | `copy` | `long` | Медиана | Среднее | Vision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `extended251` + `MTP s4` (Фаза 4) | Arena | 1564 | 672 MiB | 74.2% | 1275.1 | 79.8% | **60.8** | **73.9** | **91.1** | **68.1** | **65.5** | **68.1** | **71.9** | **11.68 s** |
| `extended251` + `MTP s4` (Фаза 5 verify) | Arena | 1555 | 720 MiB | 74.5% | 1273.9 | 79.6% | 58.3 | 71.6 | 84.6 | 65.4 | 62.7 | 65.4 | 68.5 | 13.07 s |
| `dense-mixed-v1` + `MTP s4` | Arena | 1450 | 701 MiB | 71.6% | 1271.5 | **80.8%** | 58.3 | 69.3 | 80.3 | 60.9 | 59.6 | 60.9 | 65.7 | 12.74 s |
| `extended251` + `DFlash2 selq4 native` | Arena | **1727** | **745 MiB** | **77.3%** | **1278.4** | 69.8% | 49.2 | 70.5 | 83.0 | 62.6 | 50.1 | 62.6 | 63.1 | 13.61 s |
| `dense-hq-q8` + `MTP s4` | Fallback | 1171 | 788 MiB | 65.2% | 1225.0 | 81.1% | 51.2 | 61.5 | 72.3 | 56.0 | 50.9 | 56.0 | 58.4 | 13.58 s |
| `GSQ-RCO IQ3_XXS-abliterated` (удалён) | Arena | 1975 | 800 MiB | 86.8% | 1023.0 | 69.0% | 40.5 | 58.9 | 73.2 | 57.0 | 41.8 | 57.0 | 54.3 | 16.26 s |

### Отсеянные варианты

- **SC117 `GSQ-RCO IQ3_XXS-abliterated` (`14.02 GiB` trunk40):** несмотря на 1,975-2,227 слотов в VRAM, смешанные lookup-ядра `IQ1/IQ2/IQ3` медленнее на Turing SM75 (`53.0-54.3 tok/s` среднее, `980-1023 tok/s` префилл), принятие MTP ниже (`69.0%` против `79.6%`), на русском OCR встретилась опечатка. Временные файлы удалены.
- **`dense-hq-q8.gguf`:** теряет ~390 слотов VRAM относительно `extended251` на 8 GiB VRAM, заметно медленнее без явного выигрыша качества в этом наборе.
- **Исходник `dflash2-src`:** удалён после упаковки и проверки SHA-256.

## Профилирование и снятие узких мест (`STRATA_DECODE_TIMING=1`, `STRATA_MTP_PROFILE=1`)

Профилировщик на связке `extended251` + `MTP s4` + CPU Vision (`512`) выявил два программно устранимых тормоза:

1. **`MTP head gemv` занимал `73.8%` времени черновика:** `1.235-1.294 ms` из `1.679-1.714 ms` на шаг уходило на полную `248,320`-токенную `Q8_0`-голову черновика. Сужение словаря через `--mtp-draft-vocab draft_vocab_cyrillic.bin` (`58,963` токена с кириллицей) и квант головы `--mtp-q4 head` (`64.8 MiB` вместо `94.5 MiB` на шаг) ускорили `head gemv` в **`6.7x`** (`1.294 -> 0.193-0.214 ms`), а весь шаг MTP в **`2.7x`** (`1.714 -> 0.613-0.629 ms`).
2. **Ожидание адаптивных свопов (`adapt wait + join`):** `6.56 ms/окно` (`16.9%`) в fallback-режиме и `1.62 ms/окно` (`4.9%`) в `ExpertArena`. Флаг `--adapt-async 1` свёл его к **`0.07-0.09 ms/окно`** (`join: 0.00 ms`).

Значение `--ram-keep-gib 1.5` обеспечило стабильный вход в полный `ExpertArena` на 32 GiB RAM.

### Серия замеров по узким местам (всё `FULL_ARENA=True`, `extended251`, CPU Vision `512`)

| Конфиг | `ru` | `py` | `math` | `copy` | `long` | Медиана | Среднее | Принятие | Vision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bn_base_arena_clean` | 58.0 | 73.9 | 90.4 | 67.6 | 67.3 | 67.6 | 71.4 | 79.8% | 11.85 s |
| `bn_adapt_every4_s96` | 59.4 | 74.9 | 87.1 | 63.8 | 61.1 | 63.8 | 69.3 | 79.9% | 11.86 s |
| `bn_mtp_q4all_dv_cyr` | 58.5 | 72.8 | 88.4 | 68.6 | 62.4 | 68.6 | 70.1 | 77.4% | 11.85 s |
| `bn_adapt_async1` | 60.2 | 74.1 | 87.7 | **71.0** | 68.6 | 71.0 | 72.3 | **80.6%** | 11.99 s |
| `bn_mtp_dv_cyr` | 58.5 | 74.9 | 92.8 | 67.7 | 71.0 | 71.0 | 73.0 | 76.4% | **11.56 s** |
| `bn_mtp_q4head_dv_cyr` | 59.3 | 75.4 | **94.9** | 67.8 | 70.6 | 70.6 | 73.6 | 77.5% | 11.75 s |
| `bn_combo_q4head_adapt_async` | **65.6** | **77.5** | 92.8 | 67.1 | 71.6 | 71.6 | 74.9 | 80.2% | 11.74 s |
| `profile_combo_champion` | **65.6** | 74.4 | 94.4 | 69.6 | **72.9** | **72.9** | **75.4** | 77.5% | 11.65 s |

### Оставшиеся аппаратные ограничения (`profile_combo_champion`)

- **Декод (`ru_prose`, `32.24 ms/окно`):** `CPU experts` `14.50 ms` (45%), `GPU-reach wait` `13.34 ms` (41%), `MTP draft` `2.10 ms` (6.5%), `adapt wait+join` `0.08 ms` (0.2%), `commit/emit` `0.15 ms` (0.5%).
- **Декод (`copy_edit`, `54.71 ms/окно`):** `CPU experts` `34.15 ms` (62%), `GPU-reach wait` `15.02 ms` (27%), `MTP draft` `2.55 ms` (4.7%), `adapt wait+join` `0.09 ms` (0.2%).
- **Короткий префилл (`76 tok`, `755 ms`, `Full ExpertArena`):** `gather` упал в `23x` относительно fallback (`496 -> 21 ms`); оставшиеся `518 ms` (69%) - `wait copy` по `PCIe Gen3 x16`.
- **Длинный префилл (`9,480 tok`, `7,288 ms`):** `gemm gate/up` 48.3%, `qsa attn` 11.2%, `hc read/write` 10.4%, `gdn` 7.2%, `wait copy` 2.6%, `PLE` 0.7%, `KV` 0.1%.

## Потоки CPU, фьюжены `sm_75` и кастомные патчи AVX-2 / CUDA

### Число потоков CPU и ожидание (`hw_pool_probe.json`, с Q4 head + Cyrillic vocab + `--adapt-async 1`)

| Вариант | Потоки | `STRATA_POOL_SPIN_US` | Медиана | Среднее | Prefill ~9K | Vision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hw_w5_base` | 5 | по умолч. | 71.4 | 72.9 | **1282.5** | 12.68 s |
| `hw_w6` | 6 | по умолч. | 67.3 | 71.1 | 1271.9 | 12.47 s |
| `hw_w8_ht` (SMT) | 8 | по умолч. | 46.6 | 49.2 | 1268.1 | 12.29 s |
| `hw_w10_ht` (SMT) | 10 | по умолч. | 44.7 | 47.7 | 1263.3 | **11.68 s** |
| `hw_w11_ht` (SMT) | 11 | по умолч. | 34.3 | 35.8 | 1245.2 | 12.45 s |
| `hw_w5_spin200` | 5 | `200` | 69.6 | **73.9** | 1270.6 | 11.86 s |

Hyper-Threading резко снижает пропускную способность AVX-2 пула экспертов (`49.2 -> 35.8 tok/s`) из-за вытеснения L1/L2-кэша и задержек барьеров. Оптимум: `--pool-workers 5` (+1 поток хоста = 6 физических ядер) и `STRATA_POOL_SPIN_US=200`.

### Скрининг фьюженов Turing `sm_75` (`sm75_fusions.json`, один тепловой батч)

| Вариант | Флаг env | `ru` | `py` | `math` | `copy` | `long` | Медиана | Среднее | К базе |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f_base_spin200` | база | 49.3 | 67.9 | 88.2 | 59.8 | 63.1 | 63.1 | 65.7 | - |
| `f_exp_mode8` | `STRATA_EXP_MODE=8` | 61.0 | **71.2** | **88.5** | 60.0 | 64.6 | 64.6 | **69.1** | **+3.4** |
| `f_qfuse1` | `STRATA_QFUSE=1` | 62.7 | 68.0 | 87.3 | 61.2 | 63.0 | 63.0 | 68.4 | +2.7 |
| `f_gdn_split4` | `STRATA_GDN_SPLIT=4` | **63.6** | 66.8 | 86.6 | 61.6 | 63.5 | 63.6 | 68.4 | +2.7 |
| `f_side_mixer2` | `STRATA_SIDE_MIXER=2` | 62.9 | 69.6 | 86.6 | 61.5 | 61.3 | 62.9 | 68.4 | +2.7 |
| `f_gu_nt512` | `STRATA_GU_NT512=1` | 59.8 | 67.6 | 87.1 | **63.0** | 63.4 | 63.4 | 68.2 | +2.5 |
| `f_lfuse1` | `STRATA_LFUSE=1` | 61.6 | 67.2 | 84.9 | 60.2 | **65.7** | **65.7** | 67.9 | +2.2 |
| `f_i8tc_t5` | `STRATA_DENSE_I8_TC_MIN_T=5` | 61.0 | 66.6 | 83.4 | 59.9 | 62.3 | 62.3 | 66.6 | +0.9 |
| `f_i8tc_t4` | `STRATA_DENSE_I8_TC_MIN_T=4` | 59.8 | 64.9 | 81.3 | 60.2 | 60.5 | 60.5 | 65.3 | -0.4 |

### Кастомный битово-точный патч ([sm75_avx2_qwen4_v1.patch](patches/sm75_avx2_qwen4_v1.patch))

Наложен на Strata `0.2.40` (коммит `715c2c3`), сборка `CUDA 13.0`, `MSVC 14.43`, `CMAKE_CUDA_ARCHITECTURES=75-real`, `Release`:

1. `engine/src/kernels/cpu/native_expert.cpp`: добавлен пропущенный `f.d_type == 12` (`Q4_K` down) в диспетчеризацию `kq256_rows` (разблокирует `STRATA_KQ256=1` и `STRATA_KQ256_ZEN3=1`).
2. `engine/src/kernels/cpu/iq_avx2_rows.inl`: кастомный AVX-2 путь для `IQ4_XS` (`TY == 23 && !STRATA_ROWS_VNNI`) с 32-байтными загрузками (2 подблока сразу) через `_mm256_broadcastsi128_si256` + `_mm256_permute2x128_si256` (вдвое меньше loads/masks/shifts/shuffles) и расширением аккумуляторов `A = 2` для `NT = 3..4` (0-ULP битово-точно).
3. `engine/src/kernels/cuda/native_mmvq.cu`: добавлена таблица `kIlRows58_75` в `kIl58Arch` (убирает провал Turing на окнах `T = 5..6`), а также расширена проверка `native_quantize_q8_1_il` с `ncols <= 4` до `ncols <= 8`.
4. `engine/src/core/verify.cpp`: расширен фьюз `native_quantize_q8_1_il` с `n <= 4` до `n <= 8`.

### Задержки warm-up окон верификации (`ms` на ширину окна `T`)

| Сборка | `T=1` | `T=2` | `T=3` | `T=4` | `T=5` | `T=6` | `T=8` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Стоковый `0.1.79` (`hw_w5_verify_prof`) | 29 | 39 | 50 | 52 | **84** | 73 | - |
| Стоковый `0.1.79` + 6 фьюженов (`r3_stock_all`) | 26 | 36 | 44 | 49 | 63 | 67 | 84 |
| Кастомный `0.2.40` + патч (`r2_custom_all`) | 27 | 34 | 42 | 45 | **51** | **56** | **69** |

### Чередующийся 3-раундовый парный A/B (`paired_ab_final.json`, всё `FULL_ARENA=True`, `extended251`, CPU Vision `512`)

| Вариант | Слоты | Своб. VRAM | Prefill ~9.5K | Принятие | `ru` | `py` | `math` | `copy` | `long` | Медиана | Среднее | Vision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r1_stock_all` | 1605 | 695 MiB | 1305.1 | 79.1% | 75.3 | 86.0 | 106.7 | 75.7 | 70.6 | 75.7 | 82.9 | 11.32 s |
| `r1_custom_all` | 1577 | 701 MiB | 1363.8 | 80.2% | 75.0 | 86.2 | 104.4 | 80.2 | 76.4 | 80.2 | 84.4 | 9.66 s |
| `r2_custom_nokq` | 1684 | 614 MiB | **1365.6** | 78.7% | 80.9 | 89.5 | 110.0 | **85.0** | 80.1 | **85.0** | **89.1** | **9.61 s** |
| `r2_stock_all` | 1692 | 616 MiB | 1337.0 | 77.6% | 77.0 | 86.1 | 108.4 | 81.8 | **80.2** | 81.8 | 86.7 | 9.79 s |
| `r2_custom_all` | 1684 | 614 MiB | 1361.4 | 77.4% | 79.4 | **90.1** | 110.6 | 82.6 | 72.3 | 82.6 | 87.0 | 10.08 s |
| `r3_custom_all` | 1684 | 614 MiB | 1364.2 | 79.9% | **82.9** | 90.0 | **111.6** | 84.6 | 75.0 | 84.6 | 88.8 | 9.85 s |
| `r3_stock_all` | 1692 | 616 MiB | 1335.5 | 80.8% | 76.8 | 87.8 | 110.5 | 81.1 | 78.3 | 81.1 | 86.9 | 9.83 s |

- `custom_all` победил `stock_all` в **3 из 3 парных раундов** по среднему (`84.4 vs 82.9`, `87.0 vs 86.7`, `88.8 vs 86.9`), медиане (`82.6 vs 81.1`) и префиллу (`1363.8 vs 1335.5 tok/s`).
- `custom_nokq` (`STRATA_KQ256=0`, сохраняя кастомный `IQ4_XS` AVX-2 + `kIlRows58_75` + `qil n<=8` + 6 `sm_75`-фьюженов) показал лучшее среднее (`89.1 tok/s`) и медиану (`85.0 tok/s`), так как `q4k_dot_zen3_t` немного просаживал `long_ru` на Comet Lake AVX-2 (`n=1`, для `i7-10750H` оставляем `STRATA_KQ256` выключенным).

### Зафиксированные пики (по всем прогонам)

| Метрика | Пиковое значение | Вариант |
| --- | ---: | --- |
| Средний decode (5 задач) | **89.1 tok/s** | `r2_custom_nokq` |
| Медиана decode (5 задач) | **85.0 tok/s** | `r2_custom_nokq` |
| `math_reason` decode | **111.6 tok/s** | `r3_custom_all` |
| `py_code` decode | **90.1 tok/s** | `r2_custom_all` |
| `copy_edit` decode | **85.0 tok/s** | `r2_custom_nokq` |
| `ru_prose` decode | **82.9 tok/s** | `r3_custom_all` |
| `long_ru` (~9.5K контекст) decode | **80.2 tok/s** | `r2_stock_all` |
| Длинный префилл (~9.5K промпт) | **1466.7 tok/s** | `custom_all_win_prof` |
| CPU Vision OCR + ответ (`max_tokens: 512`) | **9.61 s** | `r2_custom_nokq` |

### Разбивка по этапам (`custom_all_win_prof`, `ru_prose`: `27.08 ms/окно`, `76.2 tok/s`)

- `CPU experts`: `10.74 ms` (`~70 us` на пропущенный эксперт вместо `78-87 us`)
- `GPU-reach wait`: `11.90 ms`
- `MTP draft`: `1.93 ms` (`3.1x` быстрее исходных `6.01 ms`; `head gemv` `0.193 ms`)
- `adapt wait + join`: `0.30 ms` (`join: 0.00 ms`)
- `commit / emit`: `0.06 ms`

## Рекомендуемые настройки (финальная портативная сборка)

Установленный движок: `dist/Strata Studio/engine/strata.exe` (`0.2.40-sm75-custom`, `75-real`, `66.9 MB`; размер портативной папки снизился с `921.7 MiB` до `751.8 MiB`).
Готовый профиль: `dist/Strata Studio/profiles/Optimum-251-SM75-Custom.json`.
Бэкапы стокового `0.1.79` движка и `opencode.json` вынесены отдельно за пределы `dist/`.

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
- `--mtp-q4 head`, `--mtp-draft-vocab` и `--adapt-async 1` не снижают качество итоговых ответов: каждый черновой токен строго проверяется основной моделью.
- `STRATA_KQ256=0` (не задан) предпочтителен на Comet Lake `i7-10750H`; на Zen 3+ стоит отдельно проверить `STRATA_KQ256=1 STRATA_KQ256_ZEN3=1`.
- `--ram-keep-gib 0.5`, `--vram-reserve-mib 256` и `STRATA_WDDM_SHARED_RESERVE_MIB=256` соответствуют рабочему профилю с `ExpertArena`; `--ram-keep-gib 1.0` и `--vram-reserve-mib 512` остаются более консервативным вариантом при большом расходе памяти системой.
- Уберите `--native-head-gguf` для `dense-mixed-v1` и `extended251` (нужен только для `Q8_0`-головы `dense-hq-q8`).
- Уберите `STRATA_ADAPT_OVERLAP_RESIDENT=1` (без `STRATA_ADAPT_OVERLAP=1` не активен, а сам overlap на Windows-ноутбуках замедляет генерацию).
