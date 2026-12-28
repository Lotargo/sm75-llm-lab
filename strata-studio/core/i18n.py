"""Bilingual localization (English / Russian) for Strata Studio."""

from __future__ import annotations

VALID_UI_LANGUAGES = ("en", "ru")
DEFAULT_LANGUAGE = "en"

LANGUAGE_LABELS: dict[str, str] = {
    "en": "English",
    "ru": "Русский",
}

_current_lang: str = DEFAULT_LANGUAGE


def get_lang() -> str:
    return _current_lang


def set_lang(lang: str) -> str:
    global _current_lang
    _current_lang = lang if lang in VALID_UI_LANGUAGES else DEFAULT_LANGUAGE
    return _current_lang


STRINGS: dict[str, dict[str, str]] = {
    # Theme labels
    "theme.dark.label": {"en": "Dark (Slate / Cobalt)", "ru": "Тёмная (Slate / Cobalt)"},
    "theme.light.label": {"en": "Light (Daylight)", "ru": "Светлая (Daylight)"},
    "theme.magi.label": {"en": "MAGI (Evangelion 3D)", "ru": "MAGI (Evangelion 3D)"},
    "theme.eva01.label": {"en": "EVA-01 (Unit-01 3D + Glow)", "ru": "EVA-01 (Unit-01 3D + Glow)"},
    "theme.eva02.label": {"en": "EVA-02 (Unit-02 3D + Glow)", "ru": "EVA-02 (Unit-02 3D + Glow)"},
    "theme.minimal.label": {"en": "Minimal (Low VRAM)", "ru": "Минимум (Экономия VRAM)"},
    "theme.dark.short": {"en": "Dark", "ru": "Тёмная"},
    "theme.light.short": {"en": "Light", "ru": "Светлая"},
    "theme.magi.short": {"en": "MAGI", "ru": "MAGI"},
    "theme.eva01.short": {"en": "EVA-01", "ru": "EVA-01"},
    "theme.eva02.short": {"en": "EVA-02", "ru": "EVA-02"},
    "theme.minimal.short": {"en": "Minimal", "ru": "Минимум"},
    "theme.dark.tip": {
        "en": "Switch theme: Dark -> Light -> MAGI -> EVA-01 -> EVA-02 -> Minimal",
        "ru": "Переключить тему: Тёмная -> Светлая -> MAGI -> EVA-01 -> EVA-02 -> Минимум",
    },
    "theme.light.tip": {
        "en": "Switch theme: Light -> MAGI -> EVA-01 -> EVA-02 -> Minimal -> Dark",
        "ru": "Переключить тему: Светлая -> MAGI -> EVA-01 -> EVA-02 -> Минимум -> Тёмная",
    },
    "theme.magi.tip": {
        "en": "Switch theme: MAGI -> EVA-01 -> EVA-02 -> Minimal -> Dark -> Light",
        "ru": "Переключить тему: MAGI -> EVA-01 -> EVA-02 -> Минимум -> Тёмная -> Светлая",
    },
    "theme.eva01.tip": {
        "en": "Switch theme: EVA-01 -> EVA-02 -> Minimal -> Dark -> Light -> MAGI",
        "ru": "Переключить тему: EVA-01 -> EVA-02 -> Минимум -> Тёмная -> Светлая -> MAGI",
    },
    "theme.eva02.tip": {
        "en": "Switch theme: EVA-02 -> Minimal -> Dark -> Light -> MAGI -> EVA-01",
        "ru": "Переключить тему: EVA-02 -> Минимум -> Тёмная -> Светлая -> MAGI -> EVA-01",
    },
    "theme.minimal.tip": {
        "en": "Minimal mode (low VRAM): no PNG textures, 3D plates, effects or animations. Click -> Dark",
        "ru": "Минимальный режим (экономия VRAM): без PNG-текстур, 3D-панелей, эффектов и анимаций. Клик -> Тёмная",
    },
    # Category descriptions
    "cat.checkpoints": {
        "en": "Main GGUF / trunk models (--native)",
        "ru": "Основные GGUF / trunk модели (--native)",
    },
    "cat.packs": {
        "en": "Strata pack folders (index.txt / dense.bin)",
        "ru": "Подпапки Strata pack (index.txt / dense.bin)",
    },
    "cat.tokenizers": {
        "en": "Tokenizer folders (tokenizer.json / vocab.json)",
        "ru": "Подпапки токенизаторов (tokenizer.json / vocab.json)",
    },
    "cat.dense_overlays": {
        "en": "Dense weight overlays (--native-dense-gguf)",
        "ru": "Оверлеи плотных весов (--native-dense-gguf)",
    },
    "cat.embeddings": {
        "en": "Separate embedding GGUFs (--embd-gguf)",
        "ru": "Отдельные GGUF эмбеддингов (--embd-gguf)",
    },
    "cat.ple": {
        "en": "Second shards with PLE table (--ple-gguf)",
        "ru": "Вторые шарды с таблицей PLE (--ple-gguf)",
    },
    "cat.mtp": {
        "en": "MTP drafter folders (--mtp)",
        "ru": "Подпапки драфтеров MTP (--mtp)",
    },
    "cat.dflash2": {
        "en": "DFlash2 drafter packs (*.pack)",
        "ru": "Паки драфтера DFlash2 (*.pack)",
    },
    "cat.profiles": {
        "en": "Expert routing profiles (*.bin)",
        "ru": "Профили маршрутизации экспертов (*.bin)",
    },
    "cat.vision": {
        "en": "Vision mmproj*.gguf files (--vision)",
        "ru": "Файлы vision mmproj*.gguf (--vision)",
    },
    "lib.empty_summary": {
        "en": "Subfolders are empty (place models into category folders)",
        "ru": "Подпапки пока пусты (разложите модели по категориям)",
    },
    # Options dialog
    "options.title": {"en": "Settings", "ru": "Настройки"},
    "options.header": {"en": "Strata Studio Settings", "ru": "Настройки Strata Studio"},
    "options.portable_badge": {"en": "Portable mode", "ru": "Портативный режим"},
    "options.language_title": {"en": "Interface language", "ru": "Язык интерфейса"},
    "options.language_hint": {
        "en": "Changes preview immediately; Cancel restores the previous language.",
        "ru": "Предпросмотр применяется сразу; при нажатии «Отмена» вернётся прежний язык.",
    },
    "options.theme_title": {"en": "Appearance theme", "ru": "Тема оформления"},
    "options.theme_hint": {
        "en": "Changes preview immediately; Cancel restores the previous theme.",
        "ru": "Предпросмотр применяется сразу; при нажатии «Отмена» вернётся прежняя тема.",
    },
    "options.models_title": {
        "en": "Models folder (category root)",
        "ru": "Папка моделей (корень с категориями)",
    },
    "options.models_placeholder": {
        "en": "Default: {path} (leave empty for portable folder)",
        "ru": "По умолчанию: {path} (пусто = портативная папка)",
    },
    "options.models_pick_tip": {"en": "Select models folder", "ru": "Выбрать папку models"},
    "options.models_hint": {
        "en": "Loose files in the root folder are ignored. Expected subfolders: {cats}.",
        "ru": "Файлы в корне этой папки игнорируются. Внутри ожидаются подпапки: {cats}.",
    },
    "options.engine_title": {"en": "Path to strata.exe", "ru": "Путь к strata.exe"},
    "options.engine_placeholder": {"en": "Default: {path}", "ru": "По умолчанию: {path}"},
    "options.engine_pick_tip": {"en": "Select strata.exe", "ru": "Выбрать strata.exe"},
    "options.not_found": {"en": "not found", "ru": "не найден"},
    "options.serve_info": {
        "en": "Bundled Strata serve: {path}",
        "ru": "Встроенный Strata serve: {path}",
    },
    "options.profiles_info": {
        "en": "Profiles folder: {path}",
        "ru": "Папка профилей: {path}",
    },
    "options.reset_engine": {"en": "Reset engine", "ru": "Сбросить движок"},
    "options.cancel": {"en": "Cancel", "ru": "Отмена"},
    "options.save": {"en": "Save", "ru": "Сохранить"},
    "options.pick_models_dialog": {
        "en": "Select shared models folder",
        "ru": "Выберите общую папку models",
    },
    "options.pick_engine_dialog": {"en": "Select strata.exe", "ru": "Выберите strata.exe"},
    "options.exe_filter": {
        "en": "Executable (*.exe);;All files (*)",
        "ru": "Executable (*.exe);;Все файлы (*)",
    },
    "options.warn_models_missing": {
        "en": "Models folder not found: {path}",
        "ru": "Папка models не найдена: {path}",
    },
    "options.warn_engine_missing": {
        "en": "File not found: {path}",
        "ru": "Файл не найден: {path}",
    },
    # Header bar
    "status.stopped": {"en": "●  Stopped", "ru": "●  Остановлен"},
    "status.loading": {"en": "●  Loading…", "ru": "●  Загрузка…"},
    "status.running": {"en": "●  Ready · :{port}", "ru": "●  Готов · :{port}"},
    "status.error": {"en": "●  Error", "ru": "●  Ошибка"},
    "engine.checking": {"en": "Checking engine…", "ru": "Проверка движка…"},
    "engine.ready_tip": {
        "en": "Engine ready: {exe}\nClick to open Settings",
        "ru": "Движок готов: {exe}\nНажмите, чтобы открыть Настройки",
    },
    "engine.missing": {"en": " Engine not found", "ru": " Движок не найден"},
    "engine.missing_tip": {
        "en": "Not found: {exe}.\nClick to specify path to strata.exe in Settings.",
        "ru": "Не найден {exe}.\nНажмите, чтобы указать путь к strata.exe в Настройках.",
    },
    "engine.no_serve": {"en": " No Strata serve", "ru": " Нет Strata serve"},
    "engine.no_serve_tip": {
        "en": "Not found: vendor/strata-terminal/serve/server.py",
        "ru": "Не найден каталог vendor/strata-terminal/serve/server.py",
    },
    "header.settings": {"en": "Settings", "ru": "Настройки"},
    "header.settings_tip": {
        "en": "Paths to models folder, engine, theme, and language",
        "ru": "Пути к папке моделей, движку, теме и языку",
    },
    # Library tray
    "tray.empty_title": {
        "en": "Select shared models folder",
        "ru": "Выберите общую папку models",
    },
    "tray.categories_hint": {
        "en": "Categories: {cats}",
        "ru": "Категории: {cats}",
    },
    "tray.btn_models": {"en": "Models folder", "ru": "Папка models"},
    "tray.btn_models_tip": {
        "en": "Select root model library folder",
        "ru": "Выбрать корневую папку библиотеки моделей",
    },
    "tray.btn_refresh": {"en": "Refresh", "ru": "Обновить"},
    "tray.btn_refresh_tip": {
        "en": "Rescan model categories (F5)",
        "ru": "Пересканировать категории моделей (F5)",
    },
    "tray.btn_open": {"en": "Open", "ru": "Открыть"},
    "tray.btn_open_tip": {
        "en": "Open models folder in Explorer",
        "ru": "Открыть папку models в Проводнике",
    },
    "tray.notice_no_dir": {
        "en": "Specify a root models folder (any name is supported). Loose root files without subfolders are ignored.",
        "ru": "Укажите корневую папку моделей (поддерживается любое имя). Файлы в корне без подпапок не подхватываются.",
    },
    "tray.notice_missing_dirs": {
        "en": "Missing subfolders: {dirs}",
        "ru": "Отсутствуют подпапки: {dirs}",
    },
    "tray.notice_ignored_files": {
        "en": "Ignoring loose root files ({count}): {sample}{more} - move them into category subfolders.",
        "ru": "Игнорируются файлы прямо в корне ({count}): {sample}{more} - переложите их в нужные подпапки.",
    },
    "tray.btn_create_dirs": {"en": "Create subfolders", "ru": "Создать подпапки"},
    "tray.open_missing_title": {"en": "Models folder", "ru": "Папка models"},
    "tray.open_missing_msg": {
        "en": "Select an existing models folder first.",
        "ru": "Сначала выберите существующую папку models.",
    },
    "tray.created_dirs_status": {
        "en": "Created subfolders: {count}",
        "ru": "Создано подпапок: {count}",
    },
    "tray.create_dirs_error": {
        "en": "Failed to create subfolders: {err}",
        "ru": "Не удалось создать подпапки: {err}",
    },
    # Profile bar
    "profile.label": {"en": "Profile", "ru": "Профиль"},
    "profile.current_session": {"en": "(empty / unsaved)", "ru": "(пустой / не сохранён)"},
    "profile.save": {"en": "Save", "ru": "Сохранить"},
    "profile.save_tip": {
        "en": "Save changes to current profile (Ctrl+S)",
        "ru": "Сохранить изменения в текущий профиль (Ctrl+S)",
    },
    "profile.new": {"en": "New…", "ru": "Новый…"},
    "profile.new_tip": {
        "en": "Save current settings under a new profile name",
        "ru": "Сохранить текущие настройки под новым именем профиля",
    },
    "profile.delete_tip": {"en": "Delete selected profile", "ru": "Удалить выбранный профиль"},
    "profile.load_error_title": {"en": "Profile", "ru": "Профиль"},
    "profile.load_error_msg": {
        "en": "Failed to load profile: {err}",
        "ru": "Не удалось загрузить профиль: {err}",
    },
    "profile.saved_status": {"en": "Profile saved: {name}", "ru": "Профиль сохранён: {name}"},
    "profile.save_dialog_title": {"en": "Save profile", "ru": "Сохранить профиль"},
    "profile.save_dialog_prompt": {"en": "Profile name:", "ru": "Имя профиля:"},
    "profile.delete_dialog_title": {"en": "Delete profile", "ru": "Удалить профиль"},
    "profile.delete_dialog_msg": {
        "en": 'Delete profile "{name}"?',
        "ru": "Удалить профиль «{name}»?",
    },
    "profile.deleted_status": {"en": "Profile deleted: {name}", "ru": "Профиль удалён: {name}"},
    # Tabs
    "tab.model": {"en": "Model", "ru": "Модель"},
    "tab.model_tip": {
        "en": "Model files, overlays, speculation, and vision (Ctrl+1)",
        "ru": "Выбор файлов модели, оверлеев, ускорения и зрения (Ctrl+1)",
    },
    "tab.params": {"en": "Parameters", "ru": "Параметры"},
    "tab.params_tip": {
        "en": "Context, memory, API server, speculation, and launch command (Ctrl+2)",
        "ru": "Контекст, память, сервер API, спекуляция и команда запуска (Ctrl+2)",
    },
    "tab.connect": {"en": "Connect && Code", "ru": "Подключение и код"},
    "tab.connect_tip": {
        "en": "Endpoints and ready-to-use snippets for OpenCode and SDKs (Ctrl+3)",
        "ru": "Эндпоинты и готовые сниппеты для OpenCode и SDK (Ctrl+3)",
    },
    "tab.log": {"en": "Log", "ru": "Журнал"},
    "tab.log_tip": {
        "en": "Real-time Strata engine and API server output (Ctrl+4)",
        "ru": "Вывод движка Strata и сервера в реальном времени (Ctrl+4)",
    },
    # Footer
    "foot.ready": {"en": "Ready to configure and launch", "ru": "Готов к настройке и запуску"},
    "foot.open_chat": {"en": "Open Web Chat", "ru": "Открыть веб-чат"},
    "foot.open_chat_tip": {
        "en": "Open the built-in Strata web chat in your browser",
        "ru": "Открыть встроенный веб-чат Strata в браузере",
    },
    "foot.start": {"en": "Start", "ru": "Запустить"},
    "foot.stop": {"en": "Stop", "ru": "Остановить"},
    # Model tab
    "model.core_section": {"en": "Core model", "ru": "Основная модель"},
    "model.packs": {"en": "Pack folder *", "ru": "Папка pack *"},
    "model.checkpoints": {"en": "Main GGUF (--native)", "ru": "Основной GGUF (--native)"},
    "model.tokenizers": {"en": "Tokenizer", "ru": "Токенизатор"},
    "model.draft_section": {"en": "Drafting (accelerator)", "ru": "Ускорение (драфтер)"},
    "model.draft_off": {"en": "Off", "ru": "Выкл."},
    "model.draft_off_tip": {
        "en": "Standard generation without a drafter",
        "ru": "Обычная генерация без драфтера",
    },
    "model.draft_mtp_tip": {
        "en": "Enable Multi-Token Prediction (--mtp)",
        "ru": "Включить Multi-Token Prediction (--mtp)",
    },
    "model.draft_df2_tip": {
        "en": "Enable DFlash2 (--draft dflash2)",
        "ru": "Включить DFlash2 (--draft dflash2)",
    },
    "model.mtp": {"en": "MTP folder (--mtp)", "ru": "Папка MTP (--mtp)"},
    "model.dflash2": {"en": "DFlash2 pack", "ru": "Пак DFlash2"},
    "model.ovl_section": {
        "en": "Weights, embeddings & experts",
        "ru": "Веса, эмбеддинги и эксперты",
    },
    "model.dense_overlays": {"en": "Dense overlay", "ru": "Dense оверлей"},
    "model.embeddings": {"en": "Embeddings (--embd-gguf)", "ru": "Эмбеддинги (--embd-gguf)"},
    "model.embd_same": {
        "en": "Use embeddings from selected Dense overlay",
        "ru": "Брать эмбеддинги из выбранного Dense оверлея",
    },
    "model.embd_same_tip": {
        "en": "Passes the same file to --embd-gguf without copying into embeddings/",
        "ru": "Передаёт тот же файл в --embd-gguf без копирования в папку embeddings/",
    },
    "model.ple": {"en": "PLE shard (--ple-gguf)", "ru": "PLE шард (--ple-gguf)"},
    "model.profiles": {"en": "Expert profile", "ru": "Профиль экспертов"},
    "model.vision_section": {"en": "Vision", "ru": "Зрение (Vision)"},
    "model.vision": {"en": "Vision mmproj", "ru": "Vision mmproj"},
    "model.vision_gpu": {
        "en": "GPU (>=2048 MiB VRAM; off = CPU)",
        "ru": "GPU (>=2048 MiB VRAM; выкл. = CPU)",
    },
    "model.vision_gpu_tip": {
        "en": "On 8 GiB cards in resident RAM mode, GPU vision uses 2048 MiB VRAM and halves the expert cache. CPU mode leaves full VRAM for the model.",
        "ru": "На картах 8 GiB в resident RAM режиме GPU-vision забирает 2048 MiB VRAM и режет кэш экспертов вдвое. Режим CPU оставляет всю VRAM модели и полную скорость на тексте/коде.",
    },
    "model.vision_tokens": {"en": "Tokens:", "ru": "Токенов:"},
    "model.vision_tokens_auto": {"en": "Auto", "ru": "Авто"},
    "model.vision_tokens_tip": {
        "en": "Maximum tokens per image (0 / Auto = CPU: 300, GPU: 1024).",
        "ru": "Максимум токенов на одно изображение (0 / Авто = CPU: 300, GPU: 1024).",
    },
    "combo.auto_tok": {"en": "(auto: <pack>/tokenizer)", "ru": "(авто: <pack>/tokenizer)"},
    "combo.none": {"en": "(not selected)", "ru": "(не выбрано)"},
    # Params tab
    "params.ctx_section": {"en": "Context & memory", "ru": "Контекст и память"},
    "params.max_context": {"en": "Max context", "ru": "Макс. контекст"},
    "params.kv_format": {"en": "KV format", "ru": "Формат KV"},
    "params.kv_resident": {"en": "KV in VRAM", "ru": "KV в VRAM"},
    "params.kv_resident_zero": {"en": "0 (all KV in VRAM)", "ru": "0 (весь KV в VRAM)"},
    "params.kv_grow": {"en": "Dynamic KV growth (--kv-grow)", "ru": "Динамический рост KV (--kv-grow)"},
    "params.prefill": {"en": "Prefill chunk", "ru": "Prefill chunk"},
    "params.prefill_zero": {"en": "0 (default)", "ru": "0 (по умолчанию)"},
    "params.ram_budget": {"en": "RAM budget", "ru": "Бюджет ОЗУ"},
    "params.expert_slots": {"en": "Expert slots", "ru": "Слоты экспертов"},
    "params.ram_keep": {"en": "RAM reserve", "ru": "Резерв ОЗУ"},
    "params.vram_reserve": {"en": "VRAM reserve", "ru": "Резерв VRAM"},
    "params.ple_io": {"en": "PLE read mode", "ru": "Чтение PLE"},
    "params.auto": {"en": "Auto", "ru": "Авто"},
    "params.unit_gib": {"en": " GiB", "ru": " ГиБ"},
    "params.unit_mib": {"en": " MiB", "ru": " МиБ"},
    "params.unit_sec": {"en": " s", "ru": " с"},
    "params.off": {"en": "Off", "ru": "Выкл."},
    "params.server_section": {
        "en": "Server, API & speculation",
        "ru": "Сервер, API и ускорение",
    },
    "params.model_id": {"en": "Model ID (API)", "ru": "Model ID (API)"},
    "params.model_name": {"en": "Display name", "ru": "Имя в UI"},
    "params.model_name_ph": {
        "en": "Display name (optional)",
        "ru": "Отображаемое имя (необязательно)",
    },
    "params.host": {"en": "Host", "ru": "Host"},
    "params.port": {"en": "Port", "ru": "Port"},
    "params.api_key": {"en": "API Key", "ru": "API Key"},
    "params.api_key_ph": {
        "en": "Optional for 127.0.0.1",
        "ru": "Необязательно для 127.0.0.1",
    },
    "params.spec_window": {"en": "Window --spec", "ru": "Окно --spec"},
    "params.spec_min_p": {"en": "Threshold --spec-min-p", "ru": "Порог --spec-min-p"},
    "params.df2_conf": {"en": "DFlash2 --draft-conf", "ru": "DFlash2 --draft-conf"},
    "params.df2_conf_tip": {
        "en": "DFlash2 --draft-conf (recommended for Qwen4: 0.35).",
        "ru": "DFlash2 --draft-conf (оптимум Qwen4: 0.35).",
    },
    "params.df2_native": {
        "en": "STRATA_DF2_HEAD=native (full vocab)",
        "ru": "STRATA_DF2_HEAD=native (полный словарь)",
    },
    "params.df2_native_tip": {
        "en": "Uses the full target model head (248K tokens): saves ~170 MiB VRAM and boosts multilingual acceptance.",
        "ru": "Использует полную голову целевой модели (248K токенов): экономит ~170 MiB VRAM и резко поднимает принятие на русском языке.",
    },
    "params.cpu_threads": {"en": "CPU threads", "ru": "Потоки CPU"},
    "params.idle_unload": {"en": "Idle unload", "ru": "Выгрузка простоя"},
    "params.any_model": {
        "en": "Serve any model ID (--any-model)",
        "ru": "Отвечать на любой model ID (--any-model)",
    },
    "params.open_browser": {
        "en": "Open web chat after start",
        "ru": "Открыть веб-чат после старта",
    },
    "params.api_monitor": {
        "en": "API monitor (/api-monitor)",
        "ru": "API монитор (/api-monitor)",
    },
    "params.prompt_cache": {"en": "Prompt cache", "ru": "Prompt cache"},
    "params.conv_cache": {"en": "Conv cache", "ru": "Conv cache"},
    "params.extra_args": {"en": "Extra flags", "ru": "Доп. флаги"},
    "params.extra_args_ph": {
        "en": "Extra strata.exe flags (optional)",
        "ru": "Доп. флаги strata.exe (необязательно)",
    },
    "params.extra_env": {"en": "Env vars", "ru": "Переменные env"},
    "params.extra_env_ph": {
        "en": "KEY=VALUE one per line (optional)",
        "ru": "KEY=VALUE по одной строке (необязательно)",
    },
    "params.cmd_section": {
        "en": "strata.exe launch command preview",
        "ru": "Предпросмотр команды запуска strata.exe",
    },
    "params.copy_cmd": {"en": "Copy command", "ru": "Копировать команду"},
    "params.copy_cmd_tip": {
        "en": "Copy full launch command to clipboard",
        "ru": "Скопировать полную команду запуска в буфер обмена",
    },
    "params.cmd_error": {"en": "Argument error: {err}", "ru": "Ошибка в аргументах: {err}"},
    # Connect tab
    "connect.ep_tip": {
        "en": "Click to copy {caption} URL",
        "ru": "Нажмите, чтобы скопировать адрес {caption}",
    },
    "connect.write_opencode": {
        "en": "Write to opencode.json",
        "ru": "Записать в opencode.json",
    },
    "connect.copy": {"en": "Copy", "ru": "Копировать"},
    "connect.copied": {"en": "Copied", "ru": "Скопировано"},
    "connect.hint": {
        "en": "Config updates live when Model ID, Host, Port, API Key, or context change. Strata serves one resident slot (FIFO queue).",
        "ru": "Конфиг обновляется на лету при изменении Model ID, Host, Port, API Key или контекста. Strata обслуживает один резидентный слот (очередь FIFO).",
    },
    "connect.oc_title": {"en": "Update OpenCode", "ru": "Обновить OpenCode"},
    "connect.oc_confirm": {
        "en": "Add/update the strata provider in:\n{target}\n\nIf the file already exists, a backup (.bak) will be created next to it.",
        "ru": "Добавить/обновить провайдер strata в:\n{target}\n\nЕсли файл уже существует, рядом создастся резервная копия (.bak).",
    },
    "connect.oc_updated": {"en": "Updated {dest}", "ru": "Обновлён {dest}"},
    "connect.oc_backup": {"en": "\nBackup: {name}", "ru": "\nРезервная копия: {name}"},
    "connect.oc_error": {
        "en": "Failed to write config: {err}",
        "ru": "Не удалось записать конфиг: {err}",
    },
    # Log tab
    "log.autoscroll": {"en": "Auto-scroll", "ru": "Автопрокрутка"},
    "log.lines": {"en": "{n} lines", "ru": "{n} строк"},
    "log.copy": {"en": "Copy log", "ru": "Копировать лог"},
    "log.clear": {"en": "Clear", "ru": "Очистить"},
    "log.placeholder": {
        "en": "Log is empty. Click Start to see Strata engine and API server output.",
        "ru": "Журнал пока пуст. Нажмите «Запустить», чтобы увидеть вывод движка Strata и сервера API.",
    },
    "log.starting": {"en": "[Strata Studio] Starting: {url}", "ru": "[Strata Studio] Запуск: {url}"},
    "log.config": {"en": "[Strata Studio] Config: {path}", "ru": "[Strata Studio] Конфиг: {path}"},
    "log.stopping": {
        "en": "[Strata Studio] Stopping process {pid}…",
        "ru": "[Strata Studio] Остановка процесса {pid}…",
    },
    # Server lifecycle messages
    "srv.check_settings": {"en": "Check settings", "ru": "Проверьте настройки"},
    "srv.no_serve_title": {"en": "No Strata serve", "ru": "Нет Strata serve"},
    "srv.no_serve_msg": {
        "en": "Directory vendor/strata-terminal/serve/server.py was not found inside this build.",
        "ru": "Внутри сборки не найден каталог vendor/strata-terminal/serve/server.py.",
    },
    "srv.spawn_error": {
        "en": "Failed to start server process.",
        "ru": "Не удалось запустить процесс сервера.",
    },
    "srv.loading": {"en": "Loading model… ({url})", "ru": "Загрузка модели… ({url})"},
    "srv.stopped": {"en": "Server stopped.", "ru": "Сервер остановлен."},
    "srv.exited": {
        "en": "Server exited (code {code}). Check log.",
        "ru": "Сервер завершился (код {code}). Смотрите журнал.",
    },
    "srv.running": {"en": "Server running: {url}", "ru": "Сервер запущен: {url}"},
    # Config validation errors
    "err.env_format": {
        "en": "Environment line must be KEY=VALUE: {raw}",
        "ru": "Строка окружения должна иметь вид KEY=VALUE: {raw}",
    },
    "err.env_empty_key": {
        "en": "Empty environment variable name: {raw}",
        "ru": "Пустое имя переменной окружения: {raw}",
    },
    "err.engine_missing": {
        "en": "Strata engine not found: {exe}",
        "ru": "Не найден движок Strata: {exe}",
    },
    "err.models_missing": {
        "en": "Models folder not found: {path}",
        "ru": "Папка models не найдена: {path}",
    },
    "err.pack_empty": {
        "en": "Select a pack folder (--pack) from packs/.",
        "ru": "Выберите папку pack (--pack) из каталога packs/.",
    },
    "err.pack_missing": {
        "en": "Pack folder not found: {path}",
        "ru": "Папка pack не найдена: {path}",
    },
    "err.tokenizer_missing": {
        "en": "Tokenizer folder not found (select from tokenizers/ or keep <pack>/tokenizer).",
        "ru": "Не найдена папка токенизатора (выберите из tokenizers/ или оставьте <pack>/tokenizer).",
    },
    "err.native_missing": {
        "en": "Model file (--native) not found: {path}",
        "ru": "Файл модели (--native) не найден: {path}",
    },
    "err.dense_missing": {
        "en": "--native-dense-gguf file not found: {path}",
        "ru": "Файл --native-dense-gguf не найден: {path}",
    },
    "err.embd_missing": {
        "en": "--embd-gguf file not found: {path}",
        "ru": "Файл --embd-gguf не найден: {path}",
    },
    "err.ple_missing": {
        "en": "--ple-gguf file not found: {path}",
        "ru": "Файл --ple-gguf не найден: {path}",
    },
    "err.mtp_missing": {
        "en": "MTP is enabled, but no folder from mtp/ is selected or found.",
        "ru": "Включён MTP, но папка из mtp/ не выбрана или не найдена.",
    },
    "err.df2_missing": {
        "en": "DFlash2 is enabled, but no *.pack file from dflash2/ is selected or found.",
        "ru": "Включён DFlash2, но файл *.pack из dflash2/ не выбран или не найден.",
    },
    "err.df2_vocab_missing": {
        "en": "DFlash2 without STRATA_DF2_HEAD=native requires draft_vocab.bin next to .pack or in mtp/.",
        "ru": "Для DFlash2 без STRATA_DF2_HEAD=native нужен draft_vocab.bin рядом с .pack или в mtp/.",
    },
    "err.profile_missing": {
        "en": "Expert profile not found: {path}",
        "ru": "Профиль экспертов не найден: {path}",
    },
    "err.vision_missing": {
        "en": "Vision mmproj file not found: {path}",
        "ru": "Файл vision mmproj не найден: {path}",
    },
    "err.vision_exe_missing": {
        "en": "Vision encoder not found: {path}",
        "ru": "Не найден кодировщик зрения: {path}",
    },
    "err.vision_needs_native": {
        "en": "Vision mmproj requires a main GGUF (--native).",
        "ru": "Для vision mmproj требуется указать основной GGUF (--native).",
    },
    "err.port_range": {
        "en": "Port must be in range 1..65535.",
        "ru": "Порт должен быть в диапазоне 1..65535.",
    },
    "err.public_no_key": {
        "en": "Set an API key when listening on 0.0.0.0 (127.0.0.1 is safer).",
        "ru": "Для прослушивания на 0.0.0.0 задайте API key (безопаснее оставить 127.0.0.1).",
    },
    "err.extra_args": {
        "en": "Error in extra flags: {err}",
        "ru": "Ошибка в доп. флагах: {err}",
    },
    # Code snippets
    "snip.custom_hdr1": {
        "en": "# Settings for Msty, Cline, Cursor, Roo, Open WebUI and any OpenAI-compatible client",
        "ru": "# Параметры для Msty, Cline, Cursor, Roo, Open WebUI и любых OpenAI-совместимых клиентов",
    },
    "snip.custom_hdr2": {
        "en": "# Strata web chat: {root}",
        "ru": "# Веб-чат Strata: {root}",
    },
    "snip.custom_hdr3": {
        "en": "# For Anthropic clients (Claude Code), use the root URL WITHOUT /v1.",
        "ru": "# Для Anthropic-клиентов (Claude Code) указывайте root БЕЗ /v1.",
    },
    "snip.c_basic": {"en": "Basic request", "ru": "Обычный запрос"},
    "snip.c_stream": {"en": "Streaming", "ru": "Стриминг"},
    "snip.sys_prompt": {
        "en": "Answer concisely and directly.",
        "ru": "Отвечай кратко и по делу.",
    },
    "snip.user_ping": {"en": "Hi! Check connection.", "ru": "Привет! Проверь связь."},
    "snip.user_py": {
        "en": "Write a short Python example.",
        "ru": "Напиши короткий пример на Python.",
    },
    "visor.eva01_tip": {
        "en": "EVA-01 // Decorative visor and sync indicator",
        "ru": "EVA-01 // Декоративный визор и индикатор синхронизации",
    },
    "visor.eva02_tip": {
        "en": "EVA-02 // Quad-visor and combat power indicator",
        "ru": "EVA-02 // Квадро-визор и боевой индикатор мощности",
    },
    "snip.user_ts": {
        "en": "Write a short TypeScript example.",
        "ru": "Напиши короткий пример на TypeScript.",
    },
    # Basalt-style Console & Live Telemetry
    "nav.console": {"en": "Console", "ru": "Консоль"},
    "nav.console_tip": {
        "en": "Live decode/prefill throughput, expert map, active slot, hardware and logs (Ctrl+1)",
        "ru": "Живая телеметрия декода/префилла, карта экспертов, слот, железо и логи (Ctrl+1)",
    },
    "nav.connect": {"en": "API", "ru": "API"},
    "nav.chat": {"en": "Chat", "ru": "Чат"},
    "nav.chat_tip": {
        "en": "Open built-in Strata Web Chat in browser",
        "ru": "Открыть встроенный веб-чат Strata в браузере",
    },
    "hero.decode": {"en": "DECODE", "ru": "ДЕКОД"},
    "hero.decode_meta": {"en": "all slots · last 60 s", "ru": "все слоты · последние 60 с"},
    "hero.decode_sub_idle": {"en": "{total} slot · {busy} busy", "ru": "{total} слот. · занято {busy}"},
    "hero.decode_sub_stopped": {
        "en": "server stopped · pick a profile and press Start",
        "ru": "сервер остановлен · выберите профиль и нажмите Старт",
    },
    "hero.prefill": {"en": "PREFILL", "ru": "ПРЕФИЛЛ"},
    "hero.prefill_meta": {"en": "last read", "ru": "последнее чтение"},
    "hero.prefill_sub": {
        "en": "last prompt {prompt} tok in {sec} s · {hit}% cached",
        "ru": "последний промпт {prompt} ток за {sec} с · {hit}% из кеша",
    },
    "hero.prefill_sub_empty": {
        "en": "waiting for first prompt read",
        "ru": "ожидание первого чтения промпта",
    },
    "hero.experts": {"en": "EXPERTS", "ru": "ЭКСПЕРТЫ"},
    "hero.experts_meta": {"en": "cache / residency", "ru": "кеш / резидентность"},
    "hero.experts_leg_vram": {"en": "VRAM {pct}%", "ru": "VRAM {pct}%"},
    "hero.experts_leg_cpu": {"en": "CPU/RAM {pct}%", "ru": "CPU/ОЗУ {pct}%"},
    "hero.experts_cap": {
        "en": "{n} experts per cell · Glow: hotter",
        "ru": "{n} экспертов в ячейке · Свечение: активнее",
    },
    "ctab.requests": {"en": "Requests", "ru": "Запросы"},
    "ctab.stats": {"en": "Stats", "ru": "Статистика"},
    "ctab.slots": {"en": "Slots", "ru": "Слоты"},
    "ctab.hardware": {"en": "Hardware", "ru": "Железо"},
    "ctab.logs": {"en": "Logs", "ru": "Логи"},
    "slot.named": {"en": "Slot {n}", "ru": "Слот {n}"},
    "slot.sec_req": {"en": "CURRENT REQUEST", "ru": "ТЕКУЩИЙ ЗАПРОС"},
    "slot.sec_ctx": {"en": "CONTEXT", "ru": "КОНТЕКСТ"},
    "slot.sec_draft": {"en": "DRAFTS", "ru": "ЧЕРНОВИКИ"},
    "slot.sec_exp": {"en": "EXPERT ACCESS", "ru": "ОБРАЩЕНИЯ К ЭКСПЕРТАМ"},
    "slot.kv_out": {"en": "Output", "ru": "Вывод"},
    "slot.kv_prompt": {"en": "Prompt", "ru": "Промпт"},
    "slot.kv_ttft": {"en": "TTFT", "ru": "TTFT"},
    "slot.kv_elapsed": {"en": "Elapsed", "ru": "Прошло"},
    "slot.kv_hit": {"en": "Cache hit", "ru": "Кеш-хит"},
    "slot.kv_prefix": {"en": "Prefix cache", "ru": "Кеш префикса"},
    "slot.kv_read": {"en": "Prompt read", "ru": "Прочитано"},
    "slot.kv_read_t": {"en": "Read time", "ru": "Время чтения"},
    "slot.kv_avg_win": {"en": "Avg window", "ru": "Ср. окно"},
    "slot.kv_drafts": {"en": "Drafts", "ru": "Черновики"},
    "slot.kv_tok_step": {"en": "Tok / step", "ru": "Токенов / шаг"},
    "slot.kv_rej": {"en": "Rejected", "ru": "Отклонено"},
    "slot.kv_vram": {"en": "GPU VRAM", "ru": "VRAM GPU"},
    "slot.kv_ram": {"en": "System RAM", "ru": "ОЗУ"},
    "slot.kv_ranked": {"en": "Ranked pairs", "ru": "Ранжировано"},
    "slot.kv_layers": {"en": "Layers / Exp", "ru": "Слои / Эксп."},
    "slot.strip_hdr": {
        "en": "Decode · last 60 s · max {max}",
        "ru": "Декод · последние 60 с · макс {max}",
    },
    "slot.strip_right": {"en": "{n} tok / step", "ru": "{n} ток / шаг"},
    "slot.accepted_pct": {"en": "{pct}% accepted", "ru": "{pct}% принято"},
    "slot.in_vram_pct": {"en": "{pct}% in VRAM", "ru": "{pct}% в VRAM"},
    "req.col_time": {"en": "Time", "ru": "Время"},
    "req.col_ep": {"en": "Endpoint", "ru": "Маршрут"},
    "req.col_prompt": {"en": "Prompt", "ru": "Промпт"},
    "req.col_cached": {"en": "Cached", "ru": "Кеш"},
    "req.col_out": {"en": "Output", "ru": "Вывод"},
    "req.col_rate": {"en": "Decode", "ru": "Декод"},
    "req.col_dur": {"en": "Time", "ru": "Длит."},
    "req.empty": {
        "en": "No requests recorded yet. Start the server and send a prompt.",
        "ru": "Запросов пока нет. Запустите сервер и отправьте первый запрос.",
    },
    "stats.session": {"en": "SESSION TOTALS", "ru": "ИТОГИ СЕССИИ"},
    "stats.perf": {"en": "THROUGHPUT & CACHE", "ru": "СКОРОСТЬ И КЕШ"},
    "stats.kv_reqs": {"en": "Requests", "ru": "Запросы"},
    "stats.kv_in": {"en": "Prompt tokens", "ru": "Ввод (ток)"},
    "stats.kv_out": {"en": "Output tokens", "ru": "Вывод (ток)"},
    "stats.kv_reused": {"en": "Reused prefix", "ru": "Из кеша"},
    "stats.kv_avg_dec": {"en": "Mean decode", "ru": "Средний декод"},
    "stats.kv_peak_dec": {"en": "Peak decode", "ru": "Пик декода"},
    "stats.kv_draft_acc": {"en": "Draft accept", "ru": "Принятие черновиков"},
    "stats.kv_parked": {"en": "Parked convs", "ru": "Припарковано чатов"},
    "hw.gpu_sec": {"en": "GPU ACCELERATOR", "ru": "ВИДЕОКАРТА (GPU)"},
    "hw.sys_sec": {"en": "HOST SYSTEM", "ru": "СИСТЕМА (CPU / ОЗУ)"},
    "hw.no_gpu": {"en": "No NVIDIA GPU detected", "ru": "Видеокарта NVIDIA не обнаружена"},
    "hw.kv_vram": {"en": "VRAM", "ru": "VRAM"},
    "hw.kv_util": {"en": "GPU Util", "ru": "Загрузка GPU"},
    "hw.kv_temp": {"en": "Temp", "ru": "Температура"},
    "hw.kv_power": {"en": "Power", "ru": "Мощность"},
    "hw.kv_cpu": {"en": "CPU Load", "ru": "Загрузка CPU"},
    "hw.kv_ram": {"en": "RAM Used", "ru": "Занято ОЗУ"},
    "hw.kv_cores": {"en": "Cores / Threads", "ru": "Ядра / Потоки"},
    "hw.kv_state": {"en": "Engine", "ru": "Движок"},
    "footer.totals": {
        "en": "{reqs} req · {inp} in · {out} out",
        "ru": "{reqs} запросов · {inp} ввод · {out} вывод",
    },
}


def tr(key: str, lang: str | None = None, **kwargs) -> str:
    active = lang if lang in VALID_UI_LANGUAGES else _current_lang
    entry = STRINGS.get(key)
    if entry is None:
        return key.format(**kwargs) if kwargs else key
    text = entry.get(active) or entry.get("en") or key
    return text.format(**kwargs) if kwargs else text


def theme_label(theme_name: str, lang: str | None = None) -> str:
    return tr(f"theme.{theme_name}.label", lang=lang)


def theme_short(theme_name: str, lang: str | None = None) -> str:
    return tr(f"theme.{theme_name}.short", lang=lang)


def theme_tip(theme_name: str, lang: str | None = None) -> str:
    return tr(f"theme.{theme_name}.tip", lang=lang)


def category_description(cat: str, lang: str | None = None) -> str:
    return tr(f"cat.{cat}", lang=lang)
