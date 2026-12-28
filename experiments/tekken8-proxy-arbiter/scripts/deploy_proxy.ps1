# Deploy / Manage SM75 Hardware Proxy Arbiter for Tekken 8
param(
    [string]$GameDir = $(if ($env:TEKKEN8_DIR) { Join-Path $env:TEKKEN8_DIR "Polaris\Binaries\Win64" } else { "C:\Program Files (x86)\Steam\steamapps\common\TEKKEN 8\Polaris\Binaries\Win64" }),
    [string]$Gxx = "",
    [switch]$Uninstall,
    [switch]$Rebuild
)

$projectRoot = Split-Path -Parent $PSScriptRoot
$targetDir = $GameDir
$targetDll = Join-Path $targetDir "dxgi.dll"
$srcDir = Join-Path $projectRoot "src"
$buildDir = Join-Path $projectRoot "build"
$builtDll = Join-Path $buildDir "dxgi.dll"

if (-not $Gxx) {
    $gxxCmd = Get-Command g++ -ErrorAction SilentlyContinue
    if ($gxxCmd) {
        $Gxx = $gxxCmd.Source
    } elseif (Test-Path "C:\msys64\ucrt64\bin\g++.exe") {
        $Gxx = "C:\msys64\ucrt64\bin\g++.exe"
    }
}

if ($Uninstall) {
    if (Test-Path $targetDll) {
        Remove-Item $targetDll -Force
        Write-Output "[+] Proxy Arbiter removed from $targetDll (stock dxgi restored)"
    } else {
        Write-Output "[-] No proxy dxgi.dll found in $targetDir"
    }
    exit 0
}

if ($Rebuild -or (-not (Test-Path $builtDll))) {
    if (-not $Gxx) {
        Write-Error "g++ not found in PATH. Install MSYS2 UCRT64 g++ or pass -Gxx <path-to-g++.exe>."
        exit 1
    }
    Write-Output "[*] Compiling dxgi_proxy.cpp with $Gxx..."
    if (-not (Test-Path $buildDir)) { New-Item -ItemType Directory -Path $buildDir -Force | Out-Null }
    & $Gxx -shared -O3 -std=c++20 -static -s (Join-Path $srcDir "dxgi_proxy.cpp") (Join-Path $srcDir "dxgi.def") -o $builtDll -ldxgi -ld3d12
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Compilation failed with exit code $LASTEXITCODE"
        exit $LASTEXITCODE
    }
    Write-Output "[+] Compiled successfully: $builtDll"
}

if (-not (Test-Path $targetDir)) {
    Write-Error "Game Win64 directory not found: $targetDir. Pass -GameDir or set TEKKEN8_DIR."
    exit 1
}

Write-Output "[*] Deploying proxy arbiter to: $targetDll..."
Copy-Item -Path $builtDll -Destination $targetDll -Force
Write-Output "[+] Proxy Arbiter active in Tekken 8 shipping folder!"
