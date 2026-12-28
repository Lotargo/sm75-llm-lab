$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location $PSScriptRoot

$py = '.venv/Scripts/python.exe'
$repoRoot = Resolve-Path (Join-Path $PSScriptRoot '..')
$strataTerminal = if ($env:STRATA_TERMINAL_DIR) { $env:STRATA_TERMINAL_DIR } else { Join-Path $repoRoot 'vendor\Strata\terminal' }
$strataEngine = if ($env:STRATA_ENGINE_DIR) { $env:STRATA_ENGINE_DIR } else { Join-Path $repoRoot 'work\q4study\q4-lite' }
$strataCustomExe = if ($env:STRATA_CUSTOM_EXE) { $env:STRATA_CUSTOM_EXE } else { Join-Path $repoRoot 'work\q4study\adaptive-engine\strata.exe' }
$strataLicense = if ($env:STRATA_LICENSE_FILE) { $env:STRATA_LICENSE_FILE } else { Join-Path $repoRoot 'vendor\Strata\LICENSE' }

$name = 'Strata Studio'
$dest = "dist/$name"

if (Test-Path $dest) {
    $models = Get-ChildItem -LiteralPath $dest -Recurse -File -ErrorAction SilentlyContinue | Where-Object Extension -In '.gguf', '.safetensors'
    if ($models) {
        throw 'Keep model files outside the distribution build directory.'
    }
}

foreach ($req in @($strataTerminal, $strataEngine, $strataLicense)) {
    if (-not (Test-Path $req)) {
        throw "Required source not found: $req"
    }
}

# Preserve local user state (settings.json and profiles/*.json) across rebuilds
$stateBackup = Join-Path $PWD "work\state-backup"
if (Test-Path $stateBackup) { Remove-Item -Recurse -Force $stateBackup }
if (Test-Path $dest) {
    $hasSettings = Test-Path "$dest/settings.json"
    $savedProfiles = Get-ChildItem "$dest/profiles" -Filter "*.json" -ErrorAction SilentlyContinue
    if ($hasSettings -or $savedProfiles) {
        New-Item -ItemType Directory -Force "$stateBackup/profiles" | Out-Null
        if ($hasSettings) { Copy-Item -Force "$dest/settings.json" $stateBackup }
        if ($savedProfiles) { Copy-Item -Force $savedProfiles.FullName "$stateBackup/profiles" }
    }
}

$env:PYINSTALLER_CONFIG_DIR = "$PWD\work\cache"
& $py ui/icon.py

# Collect hidden imports that serve.server may load lazily at runtime
& $py -m PyInstaller `
    --onedir `
    --noconfirm `
    --windowed `
    --noupx `
    --icon "$PWD/work/studio.ico" `
    --name $name `
    --workpath work/pyi `
    --specpath work `
    --add-data "$PWD/ui/fonts;ui/fonts" `
    --add-data "$PWD/ui/assets;ui/assets" `
    --hidden-import jinja2 `
    --hidden-import ui.telemetry `
    --hidden-import ui.studio_console `
    --hidden-import core.telemetry_poller `
    --hidden-import markupsafe `
    --hidden-import numpy `
    --hidden-import PIL `
    --hidden-import PIL.Image `
    --hidden-import psutil `
    --hidden-import regex `
    --hidden-import yaml `
    --hidden-import tqdm `
    --hidden-import requests `
    --hidden-import zstandard `
    --hidden-import truststore `
    --hidden-import colorama `
    --hidden-import ctypes `
    --hidden-import http.server `
    --hidden-import socketserver `
    --hidden-import ssl `
    --hidden-import sqlite3 `
    --hidden-import urllib.request `
    --hidden-import urllib.parse `
    --hidden-import urllib.error `
    --hidden-import http.client `
    --hidden-import email.utils `
    --hidden-import asyncio `
    --hidden-import concurrent.futures `
    --hidden-import csv `
    --hidden-import difflib `
    --hidden-import faulthandler `
    --hidden-import getpass `
    --hidden-import glob `
    --hidden-import hmac `
    --hidden-import ipaddress `
    --hidden-import mmap `
    --hidden-import msvcrt `
    --hidden-import plistlib `
    --hidden-import queue `
    --hidden-import secrets `
    --hidden-import statistics `
    --hidden-import sysconfig `
    --hidden-import tarfile `
    --hidden-import textwrap `
    --hidden-import unicodedata `
    --hidden-import uuid `
    --hidden-import webbrowser `
    --hidden-import winreg `
    --hidden-import zipfile `
    --hidden-import zlib `
    --collect-all PIL `
    studio.py
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed with exit code $LASTEXITCODE"
}

# Copy Strata serve runtime modules (without tests or __pycache__)
$termDest = "$dest/vendor/strata-terminal"
New-Item -ItemType Directory -Force $termDest | Out-Null
foreach ($sub in 'serve', 'strata_cli', 'strata_control', 'tools') {
    $src = Join-Path $strataTerminal $sub
    if (Test-Path $src) {
        $dst = Join-Path $termDest $sub
        Copy-Item -Recurse -Force $src $dst
        Get-ChildItem -LiteralPath $dst -Recurse -Directory -Filter '__pycache__' -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
        Get-ChildItem -LiteralPath $dst -Recurse -File -Filter 'test_*' -ErrorAction SilentlyContinue | Remove-Item -Force
    }
}

# Copy bundled Strata engine binaries and CUDA 13 runtime DLLs (portable)
$engDest = "$dest/engine"
New-Item -ItemType Directory -Force "$engDest/licenses" | Out-Null
$engineFiles = @(
    'strata.exe',
    'strata-vision.exe',
    'cublas64_13.dll',
    'cublasLt64_13.dll',
    'MSVCP140.dll',
    'VCRUNTIME140.dll',
    'VCRUNTIME140_1.dll',
    'BUILD.json',
    'engine-component.json'
)
foreach ($f in $engineFiles) {
    $src = Join-Path $strataEngine $f
    if (Test-Path $src) {
        Copy-Item -Force $src $engDest
    } else {
        throw "Missing engine file: $src"
    }
}
if (Test-Path "$strataEngine/licenses") {
    Copy-Item -Force "$strataEngine/licenses/*" "$engDest/licenses"
}

# Overlay custom-patched SM75 v2 strata.exe when present and refresh engine metadata
if ($strataCustomExe -and (Test-Path $strataCustomExe)) {
    Copy-Item -Force $strataCustomExe "$engDest/strata.exe"
    $customHash = (Get-FileHash "$engDest/strata.exe" -Algorithm SHA256).Hash.ToLowerInvariant()
    $customSize = (Get-Item "$engDest/strata.exe").Length
    $buildMeta = @{
        version = '0.2.40-sm75-v2'
        cli_version = '0.1.92'
        source = 'sm75-llm-lab/experiments/qwen4-dflash2-sm75/patches/sm75_avx2_qwen4_v2.patch'
        base_commit = '715c2c3'
        archs = @(75)
        ptx = $false
        cuda = '13.0'
        vision = 'gpu-cuda13'
        portable = $true
        vision_archs = '75;86;89;120'
    }
    $buildMeta | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 "$engDest/BUILD.json"
    $buildHash = (Get-FileHash "$engDest/BUILD.json" -Algorithm SHA256).Hash.ToLowerInvariant()
    $buildSize = (Get-Item "$engDest/BUILD.json").Length
    $compPath = "$engDest/engine-component.json"
    if (Test-Path $compPath) {
        $comp = Get-Content -Raw -Encoding utf8 $compPath | ConvertFrom-Json
        $comp.version = '0.2.40-sm75-v2'
        $comp.archs = @('sm_75')
        $comp.build_id = '715c2c3+sm75-v2+cuda13.0'
        $comp.PSObject.Properties.Remove('signature')
        $comp.files = @($comp.files | Where-Object { $_.path -ne 'strata-q4-lite.exe' })
        foreach ($entry in $comp.files) {
            if ($entry.path -eq 'strata.exe') {
                $entry.sha256 = $customHash
                $entry.bytes = $customSize
            } elseif ($entry.path -eq 'BUILD.json') {
                $entry.sha256 = $buildHash
                $entry.bytes = $buildSize
            }
        }
        $comp | ConvertTo-Json -Depth 6 | Set-Content -Encoding utf8 $compPath
    }
    Write-Host ("Bundled custom SM75 v2 strata.exe ({0:N1} MiB, sha256 {1})" -f ($customSize / 1MB), $customHash.Substring(0, 16))
}

# Copy licenses, docs, clean portable profiles dir, and empty models/ category structure
New-Item -ItemType Directory -Force "$dest/profiles", "$dest/licenses" | Out-Null
$modelCats = @('checkpoints', 'packs', 'tokenizers', 'dense_overlays', 'embeddings', 'ple', 'mtp', 'dflash2', 'profiles', 'vision')
foreach ($cat in $modelCats) {
    New-Item -ItemType Directory -Force "$dest/models/$cat" | Out-Null
}
Copy-Item -Force "profiles/.gitkeep" "$dest/profiles"
Get-ChildItem "profiles" -Filter "*.json" -ErrorAction SilentlyContinue | ForEach-Object {
    Copy-Item -Force $_.FullName "$dest/profiles"
}
Copy-Item -Force $strataLicense "$dest/licenses/Strata-MIT.txt"
Copy-Item -Force "licenses/Inter-OFL.txt", "licenses/JetBrainsMono-OFL.txt" "$dest/licenses/"
Copy-Item -Force LICENSE, NOTICE.md, README.md, README.ru.md $dest
$base = & $py -c "import sys;print(sys.base_prefix)"
Copy-Item -Force "$base/LICENSE.txt" "$dest/licenses/Python.txt"
$pyiLicense = Get-ChildItem ".venv/Lib/site-packages/pyinstaller-*.dist-info/licenses/COPYING.txt" | Select-Object -First 1 -ExpandProperty FullName
if ($pyiLicense) {
    Copy-Item -Force $pyiLicense "$dest/licenses/PyInstaller.txt"
}

# Restore preserved user state
if (Test-Path "$stateBackup/settings.json") {
    Copy-Item -Force "$stateBackup/settings.json" "$dest/settings.json"
}
if (Test-Path "$stateBackup/profiles") {
    Get-ChildItem "$stateBackup/profiles" -Filter "*.json" -ErrorAction SilentlyContinue | ForEach-Object {
        $target = Join-Path "$dest/profiles" $_.Name
        if (-not (Test-Path $target)) { Copy-Item -Force $_.FullName $target }
    }
}

# Print total portable size
$total = (Get-ChildItem -LiteralPath $dest -Recurse -File | Measure-Object Length -Sum).Sum
Write-Host ("Portable build ready: $dest ({0:N1} MiB)" -f ($total / 1MB))

# Smoke-check bundled engine binary
& "$dest/engine/strata.exe" --version
if ($LASTEXITCODE -ne 0) { throw 'Bundled strata.exe smoke check failed' }

# Build clean release ZIP archive (excluding any local settings.json or __pycache__)
$zipPath = Join-Path $PSScriptRoot 'dist\Strata-Studio-sm75-win64.zip'
& $py -c @"
import hashlib, zipfile
from pathlib import Path

dest = Path(r'$dest').resolve()
zip_path = Path(r'$zipPath').resolve()
if zip_path.exists():
    zip_path.unlink()
skip_names = {'settings.json'}
count = 0
with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6, strict_timestamps=False) as zf:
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
