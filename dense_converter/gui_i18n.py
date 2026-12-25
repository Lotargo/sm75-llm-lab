"""Bilingual localization (Russian / English) for Dense Converter Studio UI."""

from __future__ import annotations

VALID_UI_LANGUAGES = ("ru", "en")
DEFAULT_LANGUAGE = "ru"

LANGUAGE_LABELS: dict[str, str] = {
    "ru": "Русский",
    "en": "English",
}

_current_lang: str = DEFAULT_LANGUAGE


def get_lang() -> str:
    return _current_lang


def set_lang(lang: str) -> str:
    global _current_lang
    _current_lang = lang if lang in VALID_UI_LANGUAGES else DEFAULT_LANGUAGE
    return _current_lang


STRINGS: dict[str, dict[str, str]] = {
    # Header & Brand
    "app.title": {"ru": "Dense Converter", "en": "Dense Converter"},
    "header.settings": {"ru": "Настройки", "en": "Settings"},
    "header.settings_tip": {
        "ru": "Путь к ggml-base.dll, язык интерфейса и параметры по умолчанию",
        "en": "ggml-base.dll path, interface language and default settings",
    },
    "status.idle": {"ru": "Готово", "en": "Idle"},
    "status.planning": {"ru": "Проверка", "en": "Planning"},
    "status.converting": {"ru": "Конвертация", "en": "Converting"},
    "status.verifying": {"ru": "Верификация", "en": "Verifying"},
    "status.done": {"ru": "Завершено", "en": "Done"},
    "status.error": {"ru": "Ошибка", "en": "Error"},
    "engine.ready": {"ru": "ggml-base найден", "en": "ggml-base ready"},
    "engine.missing": {"ru": "ggml-base не найден", "en": "ggml-base missing"},
    "engine.tip": {
        "ru": "Нажмите, чтобы указать путь к ggml-base.dll / libggml-base.so",
        "en": "Click to configure ggml-base.dll / libggml-base.so path",
    },
    # Themes
    "theme.dark.short": {"ru": "Тёмная", "en": "Dark"},
    "theme.light.short": {"ru": "Светлая", "en": "Light"},
    "theme.magi.short": {"ru": "MAGI", "en": "MAGI"},
    "theme.eva01.short": {"ru": "EVA-01", "en": "EVA-01"},
    "theme.eva02.short": {"ru": "EVA-02", "en": "EVA-02"},
    "theme.minimal.short": {"ru": "Минимум", "en": "Minimal"},
    "theme.dark.label": {"ru": "Тёмная (Slate / Cobalt)", "en": "Dark (Slate / Cobalt)"},
    "theme.light.label": {"ru": "Светлая (Daylight)", "en": "Light (Daylight)"},
    "theme.magi.label": {"ru": "MAGI (Evangelion 3D)", "en": "MAGI (Evangelion 3D)"},
    "theme.eva01.label": {"ru": "EVA-01 (Unit-01 3D + Glow)", "en": "EVA-01 (Unit-01 3D + Glow)"},
    "theme.eva02.label": {"ru": "EVA-02 (Unit-02 3D + Glow)", "en": "EVA-02 (Unit-02 3D + Glow)"},
    "theme.minimal.label": {"ru": "Минимум (Экономия VRAM)", "en": "Minimal (Low VRAM)"},
    "theme.tip": {
        "ru": "Переключить тему: Тёмная -> Светлая -> MAGI -> EVA-01 -> EVA-02 -> Минимум",
        "en": "Switch theme: Dark -> Light -> MAGI -> EVA-01 -> EVA-02 -> Minimal",
    },
    # Source tray
    "tray.empty_title": {
        "ru": "Выберите или перетащите модель",
        "en": "Select or drop a model",
    },
    "tray.empty_sub": {
        "ru": "Папка Hugging Face, шард .safetensors или исходный GGUF v3 Qwen3",
        "en": "Hugging Face folder, .safetensors shard, or source Qwen3 GGUF v3",
    },
    "tray.folder_kind": {"ru": "Папка HF", "en": "HF folder"},
    "tray.file_kind_gguf": {"ru": "GGUF файл", "en": "GGUF file"},
    "tray.file_kind_st": {"ru": "Safetensors", "en": "Safetensors"},
    "tray.btn_folder": {"ru": "Папка модели", "en": "Model folder"},
    "tray.btn_folder_tip": {
        "ru": "Выбрать папку модели Hugging Face",
        "en": "Choose a Hugging Face model directory",
    },
    "tray.btn_file": {"ru": "Файл", "en": "File"},
    "tray.btn_file_tip": {
        "ru": "Выбрать исходный .gguf или .safetensors",
        "en": "Choose a source .gguf or .safetensors file",
    },
    "tray.btn_open": {"ru": "Открыть", "en": "Open"},
    "tray.btn_open_tip": {
        "ru": "Открыть папку источника или результата в проводнике",
        "en": "Open source or output directory in Explorer",
    },
    "tray.drop_hint": {
        "ru": "Перетащите папку модели, safetensors или GGUF прямо в окно.",
        "en": "Drag and drop a model folder, safetensors shard, or GGUF directly onto this window.",
    },
    # Tabs
    "tab.convert": {"ru": "Конвертация", "en": "Convert"},
    "tab.convert_tip": {
        "ru": "Настройка выходного файла, профиля квантования и запуск конвертации",
        "en": "Configure output path, quantization profile and run conversion",
    },
    "tab.verify": {"ru": "Проверка", "en": "Verify"},
    "tab.verify_tip": {
        "ru": "Проверка готового GGUF по профилю и контрольному SHA-256",
        "en": "Validate a converted GGUF against the profile and expected SHA-256",
    },
    "tab.log": {"ru": "Журнал", "en": "Log"},
    "tab.log_tip": {
        "ru": "Подробный вывод конвертера и прогресс обработки тензоров",
        "en": "Detailed converter output and tensor processing log",
    },
    # Convert tab
    "conv.io_card": {"ru": "Пути и параметры", "en": "Paths & parameters"},
    "conv.output_label": {"ru": "Итоговый файл (.gguf)", "en": "Output file (.gguf)"},
    "conv.output_ph": {
        "ru": "Авто: <источник>-dense.gguf рядом с моделью",
        "en": "Auto: <source>-dense.gguf next to model",
    },
    "conv.browse": {"ru": "Обзор", "en": "Browse"},
    "conv.manifest_label": {"ru": "Манифест (.json)", "en": "Manifest (.json)"},
    "conv.manifest_auto": {
        "ru": "Будет создан рядом с итоговым .gguf",
        "en": "Created next to the output .gguf",
    },
    "conv.profile_label": {"ru": "Профиль квантования", "en": "Quantization profile"},
    "conv.profile_btn": {"ru": "JSON", "en": "JSON"},
    "conv.threads_label": {"ru": "Потоки CPU", "en": "CPU threads"},
    "conv.threads_tip": {
        "ru": "Количество рабочих потоков CPU для квантования (от 1 до 32)",
        "en": "CPU worker threads for quantization (1 to 32)",
    },
    "conv.sha_label": {"ru": "Ожидаемый SHA-256 (необязательно)", "en": "Expected SHA-256 (optional)"},
    "conv.sha_ph": {
        "ru": "64 hex-символа для проверки после сборки",
        "en": "64 hex chars for post-build verification",
    },
    "conv.profile_card": {"ru": "Карта точности профиля", "en": "Profile precision map"},
    "conv.role_embd": {"ru": "Эмбеддинги / выход", "en": "Embeddings / output"},
    "conv.role_attn": {"ru": "Attention (Q, K, V, O)", "en": "Attention (Q, K, V, O)"},
    "conv.role_ffn_gu": {"ru": "FFN gate / up", "en": "FFN gate / up"},
    "conv.role_ffn_down": {"ru": "FFN down", "en": "FFN down"},
    "conv.role_norms": {"ru": "Нормализации", "en": "Normalizations"},
    "conv.plan_card": {"ru": "Предпросмотр плана", "en": "Plan preview"},
    "conv.plan_empty": {
        "ru": "Нажмите «План», чтобы проверить структуру модели и оценить итоговый размер без записи на диск.",
        "en": "Click \"Plan\" to inspect model structure and estimate output size without writing to disk.",
    },
    "conv.plan_size": {"ru": "Размер: {gib} ГиБ ({bytes} байт)", "en": "Size: {gib} GiB ({bytes} bytes)"},
    "conv.plan_tensors": {"ru": "Тензоры: {count} ({dist})", "en": "Tensors: {count} ({dist})"},
    "conv.plan_disk": {"ru": "Свободно на диске: {free} ГиБ", "en": "Free disk space: {free} GiB"},
    "conv.plan_disk_low": {
        "ru": "Мало места: свободно {free} ГиБ, нужно {need} ГиБ",
        "en": "Low disk space: {free} GiB free, {need} GiB required",
    },
    "conv.cmd_label": {"ru": "Команда CLI", "en": "CLI command"},
    "common.copy": {"ru": "Копировать", "en": "Copy"},
    "common.copied": {"ru": "Скопировано", "en": "Copied"},
    "common.clear": {"ru": "Очистить", "en": "Clear"},
    "conv.exists_warn": {
        "ru": "Файл {name} уже существует. Выберите другое имя результата.",
        "en": "File {name} already exists. Choose a different output filename.",
    },
    "conv.source_missing": {
        "ru": "Сначала укажите папку или файл исходной модели.",
        "en": "Select a source model folder or file first.",
    },
    # Verify tab
    "ver.card": {"ru": "Проверка готового GGUF", "en": "Verify converted GGUF"},
    "ver.file_label": {"ru": "Проверяемый файл (.gguf)", "en": "File to verify (.gguf)"},
    "ver.file_ph": {
        "ru": "Путь к готовому -dense.gguf файлу",
        "en": "Path to a converted -dense.gguf file",
    },
    "ver.sha_label": {"ru": "Контрольный SHA-256 (необязательно)", "en": "Reference SHA-256 (optional)"},
    "ver.sha_ph": {
        "ru": "Оставьте пустым, чтобы только проверить профиль и посчитать хеш",
        "en": "Leave blank to validate profile and compute hash only",
    },
    "ver.use_ref": {"ru": "Эталон 4B-2507", "en": "4B-2507 ref"},
    "ver.use_ref_tip": {
        "ru": "Подставить эталонный SHA-256 из verification.json",
        "en": "Fill reference SHA-256 from verification.json",
    },
    "ver.run": {"ru": "Проверить файл", "en": "Verify file"},
    "ver.result_card": {"ru": "Результат проверки", "en": "Verification result"},
    "ver.result_empty": {
        "ru": "Проверяются заголовок, типы тензоров, смещения, размер файла и SHA-256.",
        "en": "Checks header, tensor types, offsets, file size and SHA-256.",
    },
    "ver.result_ok": {"ru": "Проверка пройдена (OK)", "en": "Verification passed (OK)"},
    "ver.result_fail": {"ru": "Проверка не пройдена", "en": "Verification failed"},
    "ver.sha_out": {"ru": "SHA-256: {sha}", "en": "SHA-256: {sha}"},
    # Log tab
    "log.empty": {
        "ru": "Журнал пуст. Запустите «План», «Конвертировать» или «Проверить».",
        "en": "Log is empty. Run Plan, Convert, or Verify.",
    },
    "log.lines": {"ru": "Строк: {count}", "en": "{count} lines"},
    "visor.eva01_tip": {
        "ru": "Телеметрия UNIT-01 (переходит в боевой режим при конвертации)",
        "en": "UNIT-01 telemetry (switches to combat mode during conversion)",
    },
    "visor.eva02_tip": {
        "ru": "Индикатор UNIT-02 (переходит в режим BEAST при конвертации)",
        "en": "UNIT-02 gauge (switches to BEAST mode during conversion)",
    },
    # Footer
    "foot.ready": {
        "ru": "Готово к проверке или конвертации",
        "en": "Ready to plan or convert",
    },
    "foot.plan": {"ru": "План", "en": "Plan"},
    "foot.plan_tip": {
        "ru": "Проверить входную модель и посчитать размер без записи",
        "en": "Validate input model and compute size without writing",
    },
    "foot.convert": {"ru": "Конвертировать", "en": "Convert"},
    "foot.stop": {"ru": "Остановить", "en": "Stop"},
    "foot.open_out": {"ru": "Папка результата", "en": "Output folder"},
    "foot.planning": {"ru": "Проверка структуры модели...", "en": "Validating model structure..."},
    "foot.converting": {"ru": "Конвертация: {cur}/{total} · {name}", "en": "Converting: {cur}/{total} · {name}"},
    "foot.converting_init": {"ru": "Подготовка к конвертации...", "en": "Preparing conversion..."},
    "foot.verifying": {"ru": "Проверка GGUF и расчёт SHA-256...", "en": "Validating GGUF and hashing SHA-256..."},
    "foot.done_plan": {"ru": "План готов: {gib} ГиБ", "en": "Plan ready: {gib} GiB"},
    "foot.done_convert": {"ru": "Готово за {sec} с", "en": "Completed in {sec} s"},
    "foot.done_verify": {"ru": "Верификация OK", "en": "Verification OK"},
    "foot.cancelled": {"ru": "Остановлено пользователем", "en": "Cancelled by user"},
    "foot.failed": {"ru": "Ошибка выполнения (код {code})", "en": "Failed (exit code {code})"},
    # Settings dialog
    "dlg.title": {"ru": "Настройки Dense Converter", "en": "Dense Converter Settings"},
    "dlg.lib_label": {"ru": "Библиотека llama.cpp (ggml-base.dll)", "en": "llama.cpp library (ggml-base.dll)"},
    "dlg.lang_label": {"ru": "Язык интерфейса", "en": "Interface language"},
    "dlg.theme_label": {"ru": "Тема оформления", "en": "Visual theme"},
    "dlg.threads_label": {"ru": "Потоки CPU по умолчанию", "en": "Default CPU threads"},
    "dlg.reset": {"ru": "Сброс", "en": "Reset"},
    "dlg.save": {"ru": "Сохранить", "en": "Save"},
    "dlg.cancel": {"ru": "Отмена", "en": "Cancel"},
    "dlg.info": {
        "ru": "Настройки сохраняются локально рядом с конвертером (converter_settings.json).",
        "en": "Settings are saved locally next to the converter (converter_settings.json).",
    },
}


def tr(key: str, lang: str | None = None, **kwargs) -> str:
    use_lang = lang if lang in VALID_UI_LANGUAGES else _current_lang
    entry = STRINGS.get(key)
    if entry is None:
        return key
    text = entry.get(use_lang) or entry.get(DEFAULT_LANGUAGE) or key
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:
            return text
    return text


def theme_short(theme: str, lang: str | None = None) -> str:
    return tr(f"theme.{theme}.short", lang)


def theme_label(theme: str, lang: str | None = None) -> str:
    return tr(f"theme.{theme}.label", lang)
