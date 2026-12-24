# Отчёт: DFlash2 vs MTP и оптимизация Qwen4-35B-A3B на 8 GiB SM75

Дата: 2026-12-25

## Оборудование и движок

- GPU: RTX 2070 Super Mobile 8 GiB (Turing SM75, PCIe Gen3 x16, 115 W TDP)
- CPU: Intel Core i7-10750H (6C/12T, AVX-2)
- RAM: 32 GiB
- OS: Windows 11
- Движок: Strata `0.1.79` (коммит `bda530469671`, CUDA `13.0`, archs `75/86/89/120`)
- Модель: `Qwen4-35B-A3B-UD-IQ4_XS` (`trunk40.gguf`, 18.55 GiB + PLE шард Unsloth 10.73 GiB)
- Vision проектор: `mmproj-BF16.gguf` (861 MiB, BF16 обязателен для `strata-vision`)
- Сводные данные: [summary.json](results/summary.json)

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

## Рекомендуемые настройки

```text
Dense оверлей:      extended251.gguf (он же --embd-gguf)
Драфтер (основной): MTP Q5_K, --spec 4 --spec-min-p 0.5 --mtp-q4 head --mtp-draft-vocab draft_vocab_cyrillic.bin --adapt-async 1
Драфтер (запасной): DFlash2 selq4, --draft-tap block-input --draft-fallback none --draft-conf 0.35 --spec 6, STRATA_DF2_HEAD=native
Vision:             mmproj-BF16.gguf, CPU (gpu: false), max_tokens: 512
Контекст / KV:      --max-context 131072 --kv int8 --kv-resident 16384 --prefill 4096
Память:             --ram-keep-gib 1.5 --vram-reserve-mib 512 --ple-io direct --prompt-cache 5 --conversation-cache-mib 0
Env:                STRATA_SM75_PERF=1, STRATA_SELECT_SIMT=1, STRATA_BF16_TC=1, STRATA_RESIDENT_HEADROOM_GIB=2, STRATA_ARENA_RAM_WAIT_S=0
```

Примечания:
- `--mtp-q4 head`, `--mtp-draft-vocab` и `--adapt-async 1` не снижают качество итоговых ответов: каждый черновой токен строго проверяется основной моделью.

Примечания:
- Уберите `--native-head-gguf` для `dense-mixed-v1` и `extended251` (нужен только для `Q8_0`-головы `dense-hq-q8`).
- Уберите `STRATA_ADAPT_OVERLAP_RESIDENT=1` (без `STRATA_ADAPT_OVERLAP=1` не активен, а сам overlap на Windows-ноутбуках замедляет генерацию).
