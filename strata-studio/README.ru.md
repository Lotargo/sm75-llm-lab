# Strata Studio (Portable GUI)

[English](README.md) · **Русский** · [Корень монорепы](../README.ru.md) · [Эксперимент Qwen4 SM75](../experiments/qwen4-dflash2-sm75/README.ru.md)

Портативная Windows GUI-оболочка для движка [Strata](https://github.com/Niko1221/Strata) в стиле SM75 Quant Studio: выбор моделей из каталога `models/` в стиле ComfyUI (обычные Strata pack, одиночные/составные GGUF, dense/embedding/PLE/MTP/DFlash2 оверлеи, профили экспертов и CPU/GPU vision mmproj с лимитом `max_tokens`), визуальная настройка флагов, встроенный веб-чат и готовые конфиги/сниппеты для OpenCode, OpenAI/Anthropic-клиентов, Python, TypeScript и Rust.

Модели хранятся отдельно от репозитория и не входят в сборку.

> [!IMPORTANT]
> **Граница совместимости (пропатченный движок vs стоковый Strata):** Портативная сборка поставляется с **кастомно пропатченным движком Strata SM75 v2** (`0.2.40-sm75-v2` / CLI `0.1.92`, базовый коммит `715c2c3`, CUDA `13.0`, `75-real` для GPU NVIDIA Turing + [sm75_avx2_qwen4_v2.patch](../experiments/qwen4-dflash2-sm75/patches/sm75_avx2_qwen4_v2.patch)), а **не** со стоковым `0.1.79`. Не стоит ожидать, что при подстановке оригинального бинарника заработают все те же флаги или повторятся те же скорости.
>
> **Режим питания Windows:** при работе в Windows обязательно включайте схему питания **«Высокая производительность»** (High Performance). В стандартном «Сбалансированном» режиме процессор сбрасывает частоты на CPU-экспертах, и средняя скорость Qwen4-35B-A3B падает с `97.7` до `83.2-83.7 tok/s`.
>
> **Минимум свободной ОЗУ (`Qwen4-35B-A3B`):** перед запуском сервера должно быть свободно **минимум 20 GiB ОЗУ** (закройте тяжёлые браузеры/программы). Иначе движок откатится из CUDA-pinned `ExpertArena` в чтение с SSD и скорость генерации резко просядет.

## Скриншоты (тема `minimal` по умолчанию, English)

![Strata Studio, вкладка Console](assets/strata-studio-console.png)

![Strata Studio, вкладка Model](assets/strata-studio-model.png)

![Strata Studio, вкладка Connect and Code](assets/strata-studio-connect.png)

## Дефолты и портативность

- **Тема по умолчанию:** `minimal` (плоская матовая консоль, экономия VRAM, без PNG-текстур и анимаций). Остальные темы выбираются в **Settings / Настройках**.
- **Язык по умолчанию:** английский (`en`), переключается на русский (`ru`) на лету в **Settings / Настройках**.
- **Профиль по умолчанию:** пустой (`models_dir: ""`). Когда путь не задан, студия автоматически использует папку `./models/` рядом с `.exe` (или исходниками) на **любом диске и в любой директории**. Если перенести `models/` отдельно, достаточно указать новый путь в **Models folder** или **Settings**.
- **Портативные пресеты:** все профили в `profiles/` используют только относительные пути без хардкода дисков и локальных папок.

## Структура папки `models/`

Файлы, брошенные прямо в корень `models/` без подпапок, **игнорируются**: внутри ожидаются категории:

- `checkpoints/` - основные GGUF / `trunk*.gguf` (`--native`)
- `packs/` - подпапки Strata pack (`index.txt`, `native_experts.txt` или `dense.bin`)
- `tokenizers/` - подпапки токенизаторов (`tokenizer.json` или `vocab.json`)
- `dense_overlays/` - оверлеи плотных весов (`--native-dense-gguf`)
- `embeddings/` - отдельные GGUF эмбеддингов (`--embd-gguf`)
- `ple/` - вторые шарды с таблицей PLE (`--ple-gguf`)
- `mtp/` - подпапки драфтеров MTP (`--mtp`)
- `dflash2/` - пакеты драфтера DFlash2 (`*.pack`, `--draft-model`)
- `profiles/` - профили маршрутизации экспертов (`*.bin`, `--expert-profile`)
- `vision/` - файлы `mmproj*.gguf` (`--vision`)

## Запуск из исходников

```powershell
.venv\Scripts\python.exe studio.py
```

## Сборка портативной версии

```powershell
pwsh -NoProfile -File package.ps1
```

Готовая сборка появляется в `dist/Strata Studio/` с пустой структурой `models/<категория>/` и скопированными `profiles/*.json`. По умолчанию `package.ps1` берёт относительные пути из корня монорепы (`../vendor/Strata/terminal`, `../work/q4study/q4-lite`, `../vendor/Strata/LICENSE`); их можно переопределить переменными `STRATA_TERMINAL_DIR`, `STRATA_ENGINE_DIR` и `STRATA_LICENSE_FILE`.

## Тесты

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```
