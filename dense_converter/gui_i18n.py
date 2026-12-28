"""Bilingual localization (Russian / English) for Strata Forge UI."""

from __future__ import annotations

import re

VALID_UI_LANGUAGES = ("ru", "en")
DEFAULT_LANGUAGE = "en"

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
    "app.title": {"ru": "Strata Forge", "en": "Strata Forge"},
    "header.settings": {"ru": "Настройки", "en": "Settings"},
    "header.settings_tip": {
        "ru": "Путь к ggml-base.dll, язык интерфейса и параметры по умолчанию",
        "en": "ggml-base.dll path, interface language and default settings",
    },
    "status.idle": {"ru": "Готово", "en": "Idle"},
    "status.planning": {"ru": "Анализ", "en": "Inspecting"},
    "status.converting": {"ru": "Конвертация", "en": "Converting"},
    "status.verifying": {"ru": "Проверка", "en": "Verifying"},
    "status.bridging": {"ru": "Мост HF->GGUF", "en": "HF->GGUF Bridge"},
    "status.done": {"ru": "Завершено", "en": "Done"},
    "status.error": {"ru": "Ошибка", "en": "Error"},
    "engine.ready": {"ru": "ggml-base готов", "en": "ggml-base ready"},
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
        "ru": "LLM (папка HF / GGUF: dense и MoE) или диффузия .safetensors (Krea 2, SDXL, WAN, энкодеры)",
        "en": "LLM (HF folder / GGUF: dense & MoE) or diffusion .safetensors (Krea 2, SDXL, WAN, encoders)",
    },
    "tray.folder_kind": {"ru": "Папка HF", "en": "HF folder"},
    "tray.file_kind_gguf": {"ru": "GGUF v3", "en": "GGUF v3"},
    "tray.file_kind_st": {"ru": "Safetensors", "en": "Safetensors"},
    "tray.file_kind_diff": {"ru": "Диффузия (Safetensors)", "en": "Diffusion (Safetensors)"},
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
    # Tabs
    "tab.convert": {"ru": "Конвертация", "en": "Convert"},
    "tab.convert_tip": {
        "ru": "Сведения о модели, редактор точности, живой план и запуск конвертации",
        "en": "Model info, precision editor, live size plan, and conversion",
    },
    "tab.tensors": {"ru": "Тензоры", "en": "Tensors"},
    "tab.tensors_tip": {
        "ru": "Поштучный список тензоров, целевых типов, размеров и автоматических замен",
        "en": "Per-tensor breakdown of shapes, target dtypes, sizes, and fallbacks",
    },
    "tab.verify": {"ru": "Проверка", "en": "Verify"},
    "tab.verify_tip": {
        "ru": "Проверка готового GGUF: структура, манифест, профиль и SHA-256",
        "en": "Validate any GGUF: structure, manifest, profile, and SHA-256",
    },
    "tab.log": {"ru": "Журнал", "en": "Log"},
    "tab.log_tip": {
        "ru": "Подробный журнал событий и прогресс обработки тензоров",
        "en": "Detailed event log and tensor conversion progress",
    },
    # Model card
    "model.card": {"ru": "Модель", "en": "Model"},
    "model.empty": {
        "ru": "Перетащите папку HF, файл GGUF или .safetensors в окно: архитектура, слои, размер и план определятся автоматически.",
        "en": "Drop an HF folder, GGUF, or .safetensors onto this window: architecture, layers, size, and plan are detected automatically.",
    },
    "model.arch": {"ru": "Архитектура", "en": "Architecture"},
    "model.layers": {"ru": "Слои", "en": "Layers"},
    "model.dims": {"ru": "Hidden / FFN", "en": "Hidden / FFN"},
    "model.heads": {"ru": "Heads / KV", "en": "Heads / KV"},
    "model.vocab": {"ru": "Словарь / Токенизатор", "en": "Vocab / Tokenizer"},
    "model.source": {"ru": "Исходник", "en": "Source"},
    "model.experts": {"ru": "Эксперты MoE", "en": "MoE experts"},
    "model.bridge_btn": {
        "ru": "Собрать BF16 GGUF через мост llama.cpp",
        "en": "Convert to BF16 GGUF via llama.cpp bridge",
    },
    "model.bridge_missing": {
        "ru": "Для этой HF-архитектуры сначала переведите модель в BF16 GGUF через llama.cpp (Python с torch не найден).",
        "en": "Convert this HF architecture to BF16 GGUF with llama.cpp first (no Python with torch detected).",
    },
    "model.warn_quantized": {
        "ru": "Источник уже квантован: повторное квантование не поддерживается (можно проверить на вкладке «Проверка»).",
        "en": "Source is already quantized: re-quantization is not supported (you can inspect or verify it on Verify tab).",
    },
    "model.warn_moe": {
        "ru": "MoE-модель: эксперты квантуются поэкспертно, роутер по умолчанию остаётся в F32.",
        "en": "MoE model: experts are quantized per-expert, router stays in F32 by default.",
    },
    "model.warn_rope": {
        "ru": "В config.json найден нестандартный rope_scaling: проверьте контекст после конвертации или используйте GGUF.",
        "en": "Custom rope_scaling detected in config.json: verify context behavior or import via GGUF.",
    },
    "model.warn_missing_tok": {
        "ru": "В источнике не найден токенизатор.",
        "en": "No tokenizer found in source.",
    },
    "model.warn_unverified_bpe": {
        "ru": "Нестандартный pre-tokenizer BPE: для точного совпадения лучше передать BF16 GGUF.",
        "en": "Non-standard BPE pre-tokenizer: for exact tokenization prefer a BF16 GGUF source.",
    },
    "model.warn_imatrix_req": {
        "ru": "Выбранные типы ({types}) требуют файл imatrix. Загрузите его ниже или смените тип.",
        "en": "Selected types ({types}) require an imatrix file. Load one below or pick another type.",
    },
    # Precision card
    "prec.card": {"ru": "Точность и профиль", "en": "Precision & profile"},
    "prec.preset": {"ru": "Пресет / профиль", "en": "Preset / profile"},
    "prec.custom_tag": {"ru": "Свой (изменён)", "en": "Custom (modified)"},
    "prec.save_as": {"ru": "Сохранить", "en": "Save as"},
    "prec.save_tip": {
        "ru": "Сохранить текущие настройки точности как JSON-профиль v2",
        "en": "Save current precision settings as a reusable v2 JSON profile",
    },
    "prec.import": {"ru": "Открыть JSON", "en": "Import JSON"},
    "prec.reset": {"ru": "Сброс", "en": "Reset"},
    "prec.show_all_groups": {
        "ru": "Показать все группы",
        "en": "Show all groups",
    },
    "prec.layer_rules_toggle": {
        "ru": "Правила по слоям ({count})",
        "en": "Layer rules ({count})",
    },
    "prec.rule_role": {"ru": "Роль / маска", "en": "Role / pattern"},
    "prec.rule_layers": {"ru": "Слои", "en": "Layers"},
    "prec.rule_layers_ph": {
        "ru": "напр. 0-3,last-2 или even",
        "en": "e.g. 0-3,last-2 or even",
    },
    "prec.rule_layers_tip": {
        "ru": "Диапазоны слоёв: 0-3, first-2, last-2, even, odd, every-2, * (все)",
        "en": "Layer ranges: 0-3, first-2, last-2, even, odd, every-2, * (all)",
    },
    "prec.rule_dtype": {"ru": "Тип", "en": "Type"},
    "prec.rule_add": {"ru": "Добавить", "en": "Add"},
    "prec.rule_empty": {
        "ru": "Правил по слоям нет. Здесь можно поднять точность первых, последних или отдельных слоёв.",
        "en": "No layer overrides. Use this to boost precision on first, last, or specific layers.",
    },
    "prec.imatrix_label": {"ru": "Матрица важности (imatrix, опционально)", "en": "Importance matrix (imatrix, optional)"},
    "prec.imatrix_none": {
        "ru": "Не загружена (IQ2 / IQ3 скрыты)",
        "en": "Not loaded (IQ2 / IQ3 locked)",
    },
    "prec.imatrix_loaded": {
        "ru": "{name} ({count} тенз. · IQ2/IQ3 доступны)",
        "en": "{name} ({count} tensors · IQ2/IQ3 unlocked)",
    },
    "prec.imatrix_pick": {"ru": "Загрузить", "en": "Load"},
    "prec.imatrix_clear": {"ru": "Убрать", "en": "Clear"},
    # Diffusion Safetensors precision card
    "diff.card": {"ru": "Диффузия: нативный Safetensors (ComfyUI)", "en": "Diffusion: native Safetensors (ComfyUI)"},
    "diff.fast_note": {
        "ru": "Для диффузии (Krea 2, SDXL, WAN) нативный .safetensors ConvRot стартует в ComfyUI мгновенно, без долгой распаковки GGUF.",
        "en": "For diffusion models (Krea 2, SDXL, WAN), native ConvRot .safetensors loads instantaneously in ComfyUI without GGUF startup lag.",
    },
    "diff.format_label": {"ru": "Формат квантования", "en": "Quantization format"},
    "diff.fmt_int8": {"ru": "INT8 ConvRot (Рекомендуется)", "en": "INT8 ConvRot (Recommended)"},
    "diff.fmt_w4a4": {"ru": "W4A4 ConvRot (4-bit, CUDA)", "en": "W4A4 ConvRot (4-bit, CUDA)"},
    "diff.fmt_fp16": {"ru": "FP16 (перепаковка)", "en": "FP16 (repack)"},
    "diff.fmt_bf16": {"ru": "BF16 (перепаковка)", "en": "BF16 (repack)"},
    "diff.device_label": {"ru": "Устройство расчёта", "en": "Compute device"},
    "diff.dev_auto": {"ru": "Авто (CUDA / CPU)", "en": "Auto (CUDA / CPU)"},
    "diff.keep_clip_vae": {
        "ru": "Сохранить CLIP и VAE без сжатия (SDXL / SD1.5)",
        "en": "Keep CLIP & VAE untouched (SDXL / SD1.5)",
    },
    "diff.quant_all_2d": {
        "ru": "Квантовать все 2D-слои UNet (включая emb / proj)",
        "en": "Quantize all 2D UNet layers (incl. emb / proj)",
    },
    "diff.lora_label": {"ru": "Впечь LoRA перед квантованием (опционально)", "en": "Bake LoRA before quantization (optional)"},
    "diff.lora_none": {"ru": "Не выбрана", "en": "None selected"},
    "diff.lora_strength": {"ru": "Сила", "en": "Strength"},
    "diff.torch_missing": {
        "ru": "Не найден Python с PyTorch для конвертации диффузии (.venv).",
        "en": "No Python environment with PyTorch found for diffusion conversion.",
    },
    "diff.scaled_fp8_note": {
        "ru": "Обнаружен scaled FP8 E4M3FN: веса автоматически восстановятся в FP32 перед ConvRot.",
        "en": "Scaled FP8 E4M3FN detected: weights will be dequantized to FP32 before ConvRot.",
    },
    "diff.group_diffusion": {"ru": "Диффузия", "en": "Diffusion"},
    "diff.group_clip": {"ru": "CLIP энкодер", "en": "CLIP encoder"},
    "diff.group_vae": {"ru": "VAE", "en": "VAE"},
    "diff.group_vision": {"ru": "Зрение", "en": "Vision"},
    # Role groups
    "group.embeddings": {"ru": "Эмбеддинги (token_embd)", "en": "Embeddings (token_embd)"},
    "group.output": {"ru": "Выходная голова (output)", "en": "Output head (output)"},
    "group.attention": {"ru": "Attention (Q, K, V, O)", "en": "Attention (Q, K, V, O)"},
    "group.ffn_gate_up": {"ru": "FFN gate / up", "en": "FFN gate / up"},
    "group.ffn_down": {"ru": "FFN down", "en": "FFN down"},
    "group.moe_experts": {"ru": "Эксперты MoE (*_exps)", "en": "MoE experts (*_exps)"},
    "group.moe_shared": {"ru": "Общий эксперт (*_shexp)", "en": "MoE shared (*_shexp)"},
    "group.moe_router": {"ru": "Роутер MoE (gate_inp)", "en": "MoE router (gate_inp)"},
    "group.norms": {"ru": "Нормализации и bias", "en": "Normalizations & bias"},
    "group.other": {"ru": "Прочие тензоры", "en": "Other tensors"},
    # Live plan card
    "plan.card": {"ru": "План в реальном времени", "en": "Live plan"},
    "plan.empty": {
        "ru": "Выберите модель, чтобы сразу увидеть итоговый размер, сжатие и распределение типов.",
        "en": "Select a model to instantly see predicted output size, compression, and type breakdown.",
    },
    "plan.size_main": {"ru": "{out_size}", "en": "{out_size}"},
    "plan.size_sub": {
        "ru": "{bytes} байт · {ratio} от исходника ({src_size}) · file_type {ft}",
        "en": "{bytes} bytes · {ratio} of source ({src_size}) · file_type {ft}",
    },
    "plan.tensors": {"ru": "Тензоров: {count} · {dist}", "en": "Tensors: {count} · {dist}"},
    "plan.disk_ok": {"ru": "Свободно на диске: {free} ГиБ", "en": "Free disk space: {free} GiB"},
    "plan.disk_low": {
        "ru": "Мало места: свободно {free} ГиБ, нужно {need} ГиБ",
        "en": "Low disk space: {free} GiB free, {need} GiB required",
    },
    "plan.fallbacks": {
        "ru": "Автозамены ({count}) -> открыть «Тензоры»",
        "en": "Fallbacks ({count}) -> view Tensors",
    },
    # Output card
    "out.card": {"ru": "Результат", "en": "Output"},
    "out.path_label": {"ru": "Итоговый файл (.gguf / .safetensors)", "en": "Output file (.gguf / .safetensors)"},
    "out.path_ph": {
        "ru": "Авто: рядом с исходником",
        "en": "Auto: next to source model",
    },
    "out.browse": {"ru": "Обзор", "en": "Browse"},
    "out.manifest_label": {"ru": "Манифест (.json)", "en": "Manifest (.json)"},
    "out.manifest_auto": {
        "ru": "Сохраняется рядом с итоговым файлом",
        "en": "Saved next to the output file",
    },
    "out.conflict_label": {"ru": "Если файл существует", "en": "If file exists"},
    "out.conflict_error": {"ru": "Остановить (безопасно)", "en": "Stop (safe)"},
    "out.conflict_rename": {"ru": "Добавить суффикс (-2, -3)", "en": "Auto-rename (-2, -3)"},
    "out.conflict_overwrite": {"ru": "Перезаписать", "en": "Overwrite"},
    "out.exists_warn": {
        "ru": "Файл {name} уже существует. Переключите режим выше или выберите другое имя.",
        "en": "File {name} already exists. Change conflict policy above or pick another filename.",
    },
    # Advanced collapsible
    "adv.toggle": {"ru": "Дополнительно (потоки, SHA-256, CLI)", "en": "Advanced (threads, SHA-256, CLI)"},
    "adv.threads_label": {"ru": "Потоки CPU", "en": "CPU threads"},
    "adv.threads_tip": {
        "ru": "Количество рабочих потоков CPU для квантования (1..32)",
        "en": "CPU worker threads for quantization (1..32)",
    },
    "adv.sha_label": {"ru": "Ожидаемый SHA-256 (необязательно)", "en": "Expected SHA-256 (optional)"},
    "adv.sha_ph": {
        "ru": "64 hex-символа для проверки после сборки",
        "en": "64 hex chars for post-build verification",
    },
    "adv.show_cli": {"ru": "Показать команду CLI", "en": "Show CLI command"},
    "adv.test_lib": {"ru": "Проверить ggml-base", "en": "Test ggml-base"},
    # Tensors tab
    "tens.search_ph": {"ru": "Поиск по имени тензора...", "en": "Filter by tensor name..."},
    "tens.group_all": {"ru": "Все группы", "en": "All groups"},
    "tens.dtype_all": {"ru": "Все типы", "en": "All types"},
    "tens.fb_only": {"ru": "Только автозамены", "en": "Fallbacks only"},
    "tens.col_name": {"ru": "Тензор", "en": "Tensor"},
    "tens.col_group": {"ru": "Группа", "en": "Group"},
    "tens.col_shape": {"ru": "Форма", "en": "Shape"},
    "tens.col_types": {"ru": "Вход -> Выход", "en": "In -> Out"},
    "tens.col_size": {"ru": "Размер", "en": "Size"},
    "tens.col_note": {"ru": "Примечание / правило", "en": "Note / rule"},
    "tens.summary": {"ru": "Показано {shown} из {total}", "en": "Showing {shown} of {total}"},
    # Verify tab
    "ver.card": {"ru": "Проверка готовой модели (GGUF / Safetensors)", "en": "Verify converted model (GGUF / Safetensors)"},
    "ver.file_label": {"ru": "Проверяемый файл (.gguf / .safetensors)", "en": "File to verify (.gguf / .safetensors)"},
    "ver.file_ph": {
        "ru": "Перетащите или выберите любой .gguf или .safetensors файл",
        "en": "Drop or choose any .gguf or .safetensors file",
    },
    "ver.mode_label": {"ru": "Режим проверки", "en": "Verification mode"},
    "ver.mode_auto": {
        "ru": "Авто (манифест -> структура)",
        "en": "Auto (manifest -> structure)",
    },
    "ver.mode_structure": {"ru": "Только структура и SHA-256", "en": "Structure & SHA-256 only"},
    "ver.mode_manifest": {"ru": "По манифесту (.json рядом)", "en": "By manifest (.json)"},
    "ver.mode_profile": {"ru": "По активному профилю", "en": "By active profile"},
    "ver.manifest_found": {"ru": "Найден манифест: {name}", "en": "Manifest detected: {name}"},
    "ver.manifest_none": {
        "ru": "Манифест рядом не найден: в авто-режиме проверится структура и SHA-256.",
        "en": "No sidecar manifest found: Auto mode will verify structure & SHA-256.",
    },
    "ver.sha_label": {"ru": "Контрольный SHA-256 (необязательно)", "en": "Reference SHA-256 (optional)"},
    "ver.sha_ph": {
        "ru": "Оставьте пустым, чтобы сверить с манифестом и вывести хеш",
        "en": "Leave blank to check manifest hash (if present) and compute SHA-256",
    },
    "ver.use_ref": {"ru": "Эталон 4B-2507", "en": "4B-2507 ref"},
    "ver.use_ref_tip": {
        "ru": "Подставить эталонный SHA-256 из verification.json",
        "en": "Fill reference SHA-256 from verification.json",
    },
    "ver.run": {"ru": "Проверить файл", "en": "Verify file"},
    "ver.result_card": {"ru": "Результат проверки", "en": "Verification result"},
    "ver.result_empty": {
        "ru": "Проверяются заголовок GGUF, типы тензоров, выравнивание, размер, манифест и SHA-256.",
        "en": "Checks GGUF header, tensor types, alignment, file size, manifest, and SHA-256.",
    },
    "ver.result_ok": {"ru": "Проверка пройдена (OK)", "en": "Verification passed (OK)"},
    "ver.result_fail": {"ru": "Проверка не пройдена", "en": "Verification failed"},
    "ver.sha_out": {"ru": "SHA-256: {sha}", "en": "SHA-256: {sha}"},
    "ver.meta_out": {
        "ru": "Режим: {mode} · Архитектура: {arch} · Тензоров: {count} · {dist}",
        "en": "Mode: {mode} · Architecture: {arch} · Tensors: {count} · {dist}",
    },
    # Log tab
    "log.empty": {
        "ru": "Журнал пуст. Выберите модель и запустите конвертацию или проверку.",
        "en": "Log is empty. Select a model and start conversion or verification.",
    },
    "log.lines": {"ru": "Строк: {count}", "en": "{count} lines"},
    # Common
    "common.copy": {"ru": "Копировать", "en": "Copy"},
    "common.copied": {"ru": "Скопировано", "en": "Copied"},
    "common.clear": {"ru": "Очистить", "en": "Clear"},
    "conv.source_missing": {
        "ru": "Сначала выберите папку или файл исходной модели.",
        "en": "Select a source model folder or file first.",
    },
    "conv.needs_bridge_msg": {
        "ru": "Эта HF-архитектура не поддерживается напрямую. Используйте кнопку «Мост llama.cpp» или передайте BF16 GGUF.",
        "en": "This HF architecture is not supported directly. Use the llama.cpp bridge button or provide a BF16 GGUF.",
    },
    "conv.already_quantized_msg": {
        "ru": "Модель уже квантована. Для конвертации нужны исходные веса BF16, F16 или F32.",
        "en": "This model is already quantized. Conversion requires unquantized BF16, F16, or F32 weights.",
    },
    # Visors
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
        "ru": "Готово к работе",
        "en": "Ready",
    },
    "foot.plan_ready": {
        "ru": "План рассчитан: {size} ({count} тенз.)",
        "en": "Plan ready: {size} ({count} tensors)",
    },
    "foot.convert": {"ru": "Конвертировать", "en": "Convert"},
    "foot.stop": {"ru": "Остановить", "en": "Stop"},
    "foot.open_out": {"ru": "Папка результата", "en": "Output folder"},
    "foot.converting": {
        "ru": "Конвертация: {cur}/{total} · {name} ({dtype}) · {speed}",
        "en": "Converting: {cur}/{total} · {name} ({dtype}) · {speed}",
    },
    "foot.converting_init": {"ru": "Подготовка к конвертации...", "en": "Preparing conversion..."},
    "foot.hashing": {"ru": "Расчёт SHA-256 и запись манифеста...", "en": "Computing SHA-256 & writing manifest..."},
    "foot.verifying": {"ru": "Проверка GGUF и расчёт SHA-256...", "en": "Validating GGUF and hashing SHA-256..."},
    "foot.bridging": {"ru": "Конвертация HF -> BF16 GGUF (llama.cpp)...", "en": "Converting HF -> BF16 GGUF (llama.cpp)..."},
    "foot.done_convert": {"ru": "Готово за {sec} с", "en": "Completed in {sec} s"},
    "foot.done_verify": {"ru": "Проверка пройдена (OK)", "en": "Verification OK"},
    "foot.done_bridge": {
        "ru": "Мост завершён: BF16 GGUF загружен как источник",
        "en": "Bridge finished: BF16 GGUF loaded as source",
    },
    "foot.cancelled": {"ru": "Остановлено пользователем", "en": "Cancelled by user"},
    "foot.failed": {"ru": "Ошибка: {msg}", "en": "Error: {msg}"},
    # Settings dialog
    "dlg.title": {"ru": "Настройки Strata Forge", "en": "Strata Forge Settings"},
    "dlg.lib_label": {"ru": "Библиотека llama.cpp (ggml-base.dll)", "en": "llama.cpp library (ggml-base.dll)"},
    "dlg.lib_auto": {"ru": "Автопоиск", "en": "Auto-detect"},
    "dlg.lib_test": {"ru": "Проверить", "en": "Test"},
    "dlg.lang_label": {"ru": "Язык интерфейса", "en": "Interface language"},
    "dlg.theme_label": {"ru": "Тема оформления", "en": "Visual theme"},
    "dlg.threads_label": {"ru": "Потоки CPU по умолчанию", "en": "Default CPU threads"},
    "dlg.reset": {"ru": "Сброс", "en": "Reset"},
    "dlg.save": {"ru": "Сохранить", "en": "Save"},
    "dlg.cancel": {"ru": "Отмена", "en": "Cancel"},
    "dlg.info": {
        "ru": "Настройки сохраняются локально рядом с программой (converter_settings.json).",
        "en": "Settings are saved locally next to the app (converter_settings.json).",
    },
    # Basalt-style Forge Hero Telemetry
    "hero.output": {"ru": "ВЫХОД И СЖАТИЕ", "en": "OUTPUT & RATIO"},
    "hero.output_meta": {"ru": "прогноз плана", "en": "planned size"},
    "hero.output_sub": {
        "ru": "исходник {src} · экономия {saved} ({pct}%)",
        "en": "source {src} · saves {saved} ({pct}%)",
    },
    "hero.output_empty": {
        "ru": "перетащите HF-папку, GGUF или .safetensors",
        "en": "drop an HF folder, GGUF, or .safetensors",
    },
    "hero.throughput": {"ru": "ПОТОК", "en": "THROUGHPUT"},
    "hero.throughput_meta": {"ru": "живая конвертация", "en": "live pipeline"},
    "hero.throughput_sub_idle": {
        "ru": "{count} тензоров · профиль {profile}",
        "en": "{count} tensors · profile {profile}",
    },
    "hero.throughput_sub_run": {
        "ru": "тензор {cur} / {total} · {elapsed} с · {dtype}",
        "en": "tensor {cur} / {total} · {elapsed} s · {dtype}",
    },
    "hero.throughput_empty": {
        "ru": "ожидание запуска конвертации",
        "en": "waiting for conversion run",
    },
    "hero.tensors": {"ru": "КАРТА ТЕНЗОРОВ", "en": "TENSOR MAP"},
    "hero.tensors_meta": {"ru": "битность и прогресс", "en": "precision & progress"},
    "hero.tensors_leg_q": {"ru": "Квантовано {pct}%", "en": "Quantized {pct}%"},
    "hero.tensors_leg_fp": {"ru": "F16/F32 {pct}%", "en": "F16/F32 {pct}%"},
    "hero.tensors_cap": {
        "ru": "{n} тензоров в ячейке · Цвет: битность / прогресс",
        "en": "{n} tensors per cell · Glow: quantized / progress",
    },
    "hero.footer_plan": {
        "ru": "{count} тензоров · {src} -> {dst}",
        "en": "{count} tensors · {src} -> {dst}",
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


_FB_RE = re.compile(r"width (\d+) not divisible by (\d+) for (\S+), fell back to (\S+)")


def localize_fallback(reason: str, lang: str | None = None) -> str:
    """Translate engine fallback reason into clear user-facing RU or EN text."""
    use_lang = lang if lang in VALID_UI_LANGUAGES else _current_lang
    if not reason:
        return ""
    m = _FB_RE.search(reason)
    if m:
        w, blk, req, dst = m.groups()
        if use_lang == "ru":
            return f"ширина {w} не делится на {blk} ({req}) -> переведён в {dst}"
        return f"width {w} not divisible by {blk} ({req}) -> switched to {dst}"
    if reason.startswith("1D/bias tensor kept as F32"):
        if use_lang == "ru":
            return "вектор/bias оставлен в F32"
        return "1D/bias kept as F32"
    return reason


def localize_engine_error(msg: str, lang: str | None = None) -> str:
    """Translate common engine ValueError messages into friendly RU/EN messages."""
    use_lang = lang if lang in VALID_UI_LANGUAGES else _current_lang
    if use_lang != "ru":
        return msg
    if "Insufficient free space" in msg:
        return "Недостаточно свободного места на диске для записи итогового GGUF."
    if "Already exists:" in msg:
        return "Итоговый файл или манифест уже существует: " + msg.split("Already exists:", 1)[1].strip()
    if "SHA-256 mismatch" in msg:
        return "Контрольная сумма SHA-256 не совпала."
    if "requires an importance matrix" in msg:
        return "Выбранный тип квантования требует файл imatrix. Загрузите imatrix или смените тип."
    if "Re-quantization is not supported" in msg:
        return "Повторное квантование уже сжатой модели не поддерживается. Нужны веса BF16, F16 или F32."
    if "GGML library not found" in msg:
        return "Не найдена библиотека ggml-base.dll. Укажите путь в Настройках."
    if "Split GGUF files are not supported" in msg:
        return "Разделённые (split) GGUF пока не поддерживаются. Сначала объедините части."
    return msg
