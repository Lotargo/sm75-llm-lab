# SM75 Tekken 8 Arbiter Patcher v2.8 (WinForms GUI)

Портативный однофайловый Windows-патчер (`SM75_Tekken8_Patcher.exe`, ~1,7 МБ, нативный .NET Framework 4.x x64 - без Python и без установки сторонних рантаймов) для применения и полного отката стека оптимизаций Tekken 8 (UE5 / DX12).

## Что умеет патчер

- **Строго синхронный цикл `Backup -> Verify -> Patch`:** перед изменением любых файлов и настроек драйвера патчер снимает полный снимок в `%LOCALAPPDATA%\TEKKEN 8\Saved\Config\Windows\SM75_Patcher_Backup\` и не перезаписывает исходный чистый бэкап при повторных запусках.
- **Автопоиск игры + выбор папки вручную:** автоматически ищет Tekken 8 в библиотеках Steam. Если ваш путь установки отличается, просто нажмите кнопку **«Выбрать...»** и укажите корневую папку с игрой (или напрямую `Polaris\Binaries\Win64`).
- **Автоопределение GPU и VRAM:** подбирает безопасный `r.Streaming.PoolSize` под объём видеопамяти (`3072` для <= 8 ГБ, `4096` для 10-12 ГБ, `6144` для 16+ ГБ).
- **Настройка драйвера NVIDIA через штатный `nvapi64.dll` (DRS):**
  - Глобально: `Shader Cache = ON`, `Shader Disk Cache Max Size = Unlimited`.
  - Профиль `Polaris-Win64-Shipping.exe`: `Prefer Maximum Performance`, `Threaded Optimization = ON`, `Max Pre-rendered Frames = 1`, нативный драйверный `DLSS-SR Override = Preset E`.
- **Опционально:**
  - Пресет `GameUserSettings.ini` под `4K Ultra + DLSS Performance (50%) + 60 FPS VSync`.
  - Встроенный `SM75 DXGI Proxy Arbiter` (`dxgi.dll` v2.8 - **только для локального/оффлайн-режима**, не использовать в онлайне/ранкеде!).
- **Кнопка `VRAM CHECK`:** предупреждает о запущенном `NVIDIA Overlay.exe` (известная утечка ~1,26 ГБ GDDR6) и тяжёлых фоновых процессах.
- **Кнопка `RESTORE`:** полный 1-в-1 откат `Engine.ini`, `GameUserSettings.ini`, профиля драйвера NVIDIA DRS и удаление `dxgi.dll`.

## Сборка из исходников

```powershell
powershell -ExecutionPolicy Bypass -File .\build.ps1
```

Скрипт компилирует `SM75_Tekken8_Patcher.exe` системным `csc.exe` (.NET Framework 4.x x64), вшивает ресурсы (`banner.jpg`, `keygen_music.wav`, `..\build\dxgi.dll`) и автоматически прогоняет `--self-test` (проверка чтения `nvapi64.dll` + песочница `Backup -> Patch -> Verify -> Restore`).
