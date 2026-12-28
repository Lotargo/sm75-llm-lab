$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location $PSScriptRoot

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$studioDir = Join-Path $repoRoot 'strata-studio'
$guiPy = Join-Path $studioDir '.venv\Scripts\python.exe'
$cliPy = Join-Path $repoRoot 'work\dense-build\Scripts\python.exe'

$name = 'Strata Forge'
$dest = Join-Path $PSScriptRoot "dist\$name"

if (Test-Path $dest) {
    $models = Get-ChildItem -LiteralPath $dest -Recurse -File -ErrorAction SilentlyContinue | Where-Object Extension -In '.gguf', '.safetensors'
    if ($models) {
        throw 'Keep model files outside the distribution build directory.'
    }
}

if (-not (Test-Path $guiPy)) {
    throw "GUI Python environment not found: $guiPy"
}
if (-not (Test-Path $cliPy)) {
    Push-Location $repoRoot
    uv venv --python 3.12 work/dense-build
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create CLI build environment' }
    Pop-Location
}
uv pip install --python $cliPy pyinstaller==6.22.3
if ($LASTEXITCODE -ne 0) { throw 'Failed to install PyInstaller in CLI build environment' }

$ggmlDll = Join-Path $repoRoot 'work\dense-ggml\bin\ggml-base.dll'
if (-not (Test-Path $ggmlDll)) {
    pwsh -NoProfile -File (Join-Path $PSScriptRoot 'build-lib.ps1')
    if ($LASTEXITCODE -ne 0) { throw 'GGML build failed' }
}

# Preserve local user state (converter_settings.json and custom profiles) across rebuilds
$workDir = Join-Path $repoRoot 'work\forge-pyi'
$stateBackup = Join-Path $workDir 'state-backup'
if (Test-Path $stateBackup) { Remove-Item -Recurse -Force $stateBackup }
if (Test-Path $dest) {
    $hasSettings = Test-Path (Join-Path $dest 'converter_settings.json')
    $savedProfiles = Get-ChildItem (Join-Path $dest 'profiles') -Filter '*.json' -ErrorAction SilentlyContinue
    if ($hasSettings -or $savedProfiles) {
        New-Item -ItemType Directory -Force (Join-Path $stateBackup 'profiles') | Out-Null
        if ($hasSettings) { Copy-Item -Force (Join-Path $dest 'converter_settings.json') $stateBackup }
        if ($savedProfiles) { Copy-Item -Force $savedProfiles.FullName (Join-Path $stateBackup 'profiles') }
    }
}

$icoPath = (Resolve-Path (Join-Path $PSScriptRoot 'assets\strata-forge.ico')).Path
$pngPath = (Resolve-Path (Join-Path $PSScriptRoot 'assets\strata-forge.png')).Path
$env:PYINSTALLER_CONFIG_DIR = Join-Path $repoRoot 'work\dense-pyi-cache'

# 1. Build portable GUI app (onedir, windowed): dist/Strata Forge/Strata Forge.exe
& $guiPy -m PyInstaller `
    --onedir `
    --noconfirm `
    --windowed `
    --noupx `
    --icon $icoPath `
    --name $name `
    --distpath (Join-Path $PSScriptRoot 'dist') `
    --workpath (Join-Path $workDir 'gui') `
    --specpath $workDir `
    --paths $PSScriptRoot `
    --paths $studioDir `
    --add-data "$studioDir\ui\fonts;ui/fonts" `
    --add-data "$studioDir\ui\assets;ui/assets" `
    --add-data "$icoPath;assets" `
    --add-data "$pngPath;assets" `
    --hidden-import ui.art `
    --hidden-import ui.telemetry `
    --hidden-import forge_console `
    --hidden-import gui_hud `
    --hidden-import gui_i18n `
    --hidden-import gguf_forge.vendor_gguf.constants `
    --hidden-import gguf_forge.vendor_gguf.tensor_mapping `
    (Join-Path $PSScriptRoot 'gui.py')
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller GUI build failed with exit code $LASTEXITCODE"
}

# 2. Build standalone console CLI engine inside the same portable folder: strata-forge.exe
& $cliPy -m PyInstaller `
    --onefile `
    --noconfirm `
    --console `
    --noupx `
    --icon $icoPath `
    --name strata-forge `
    --distpath $dest `
    --workpath (Join-Path $workDir 'cli') `
    --specpath $workDir `
    --paths $PSScriptRoot `
    --hidden-import gguf_forge.vendor_gguf.constants `
    --hidden-import gguf_forge.vendor_gguf.tensor_mapping `
    (Join-Path $PSScriptRoot 'forge_cli.py')
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller CLI build failed with exit code $LASTEXITCODE"
}

# 3. Copy runtime DLL, profiles, assets, pure-Python gguf_forge (for external torch diffusion delegation), licenses, docs
New-Item -ItemType Directory -Force `
    (Join-Path $dest 'profiles'), `
    (Join-Path $dest 'assets'), `
    (Join-Path $dest 'licenses') | Out-Null

Copy-Item -Force $ggmlDll $dest
Copy-Item -Force (Join-Path $PSScriptRoot 'profiles\*.json') (Join-Path $dest 'profiles')
Copy-Item -Force (Join-Path $PSScriptRoot 'qwen3-dense-v1.json') (Join-Path $dest 'profiles')
Copy-Item -Force (Join-Path $PSScriptRoot 'assets\*') (Join-Path $dest 'assets')

$forgePkgDst = Join-Path $dest 'gguf_forge'
if (Test-Path $forgePkgDst) { Remove-Item -Recurse -Force $forgePkgDst }
Copy-Item -Recurse -Force (Join-Path $PSScriptRoot 'gguf_forge') $forgePkgDst
Get-ChildItem -LiteralPath $forgePkgDst -Recurse -Directory -Filter '__pycache__' -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force

# Licenses & docs
$llamaLic = Join-Path $repoRoot 'vendor\llama.cpp\LICENSE'
if (Test-Path $llamaLic) { Copy-Item -Force $llamaLic (Join-Path $dest 'licenses\llama.cpp.txt') }
Copy-Item -Force (Join-Path $studioDir 'licenses\Inter-OFL.txt'), (Join-Path $studioDir 'licenses\JetBrainsMono-OFL.txt') (Join-Path $dest 'licenses')
$pyBase = & $guiPy -c "import sys;print(sys.base_prefix)"
Copy-Item -Force (Join-Path $pyBase 'LICENSE.txt') (Join-Path $dest 'licenses\Python.txt')
$pyiLicense = Get-ChildItem (Join-Path $studioDir '.venv\Lib\site-packages\pyinstaller-*.dist-info\licenses\COPYING.txt') -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
if ($pyiLicense) { Copy-Item -Force $pyiLicense (Join-Path $dest 'licenses\PyInstaller.txt') }

Copy-Item -Force (Join-Path $repoRoot 'LICENSE'), (Join-Path $repoRoot 'NOTICE.md') $dest
Copy-Item -Force (Join-Path $PSScriptRoot 'README.md'), (Join-Path $PSScriptRoot 'README.ru.md') $dest

# Restore preserved user state (if rebuilding an existing portable folder)
if (Test-Path (Join-Path $stateBackup 'converter_settings.json')) {
    Copy-Item -Force (Join-Path $stateBackup 'converter_settings.json') (Join-Path $dest 'converter_settings.json')
}
if (Test-Path (Join-Path $stateBackup 'profiles')) {
    Get-ChildItem (Join-Path $stateBackup 'profiles') -Filter '*.json' -ErrorAction SilentlyContinue | ForEach-Object {
        $target = Join-Path $dest "profiles\$($_.Name)"
        if (-not (Test-Path $target)) { Copy-Item -Force $_.FullName $target }
    }
}

# Smoke-check bundled CLI
& (Join-Path $dest 'strata-forge.exe') --help | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Bundled strata-forge.exe smoke check failed' }

$total = (Get-ChildItem -LiteralPath $dest -Recurse -File | Measure-Object Length -Sum).Sum
Write-Host ("Portable build ready: $dest ({0:N1} MiB)" -f ($total / 1MB))

# Build clean release ZIP archive (excluding any local converter_settings.json or __pycache__)
$zipPath = Join-Path $PSScriptRoot 'dist\Strata-Forge-win64.zip'
& $guiPy -c @"
import hashlib, zipfile
from pathlib import Path

dest = Path(r'$dest')
zip_path = Path(r'$zipPath')
if zip_path.exists():
    zip_path.unlink()
skip_names = {'converter_settings.json'}
count = 0
with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for p in sorted(dest.rglob('*')):
        if not p.is_file():
            continue
        if p.name in skip_names or '__pycache__' in p.parts:
            continue
        arc = Path(dest.name) / p.relative_to(dest)
        zf.write(p, arc.as_posix())
        count += 1
h = hashlib.sha256()
with zip_path.open('rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
        h.update(chunk)
print(f'Release ZIP ready: {zip_path} ({zip_path.stat().st_size / 1048576:.1f} MiB, {count} files)')
print(f'SHA-256: {h.hexdigest()}')
"@
if ($LASTEXITCODE -ne 0) { throw 'Release ZIP creation failed' }
