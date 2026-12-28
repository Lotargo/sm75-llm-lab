$ErrorActionPreference = "Stop"

$patcherDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$arbiterDir = Split-Path -Parent $patcherDir
$csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-not (Test-Path $csc)) {
    throw "csc.exe not found at $csc"
}

$dxgiDll = Join-Path $arbiterDir "build\dxgi.dll"
$bannerJpg = Join-Path $patcherDir "banner.jpg"
$musicWav = Join-Path $patcherDir "keygen_music.wav"
$outExe = Join-Path $patcherDir "SM75_Tekken8_Patcher.exe"

foreach ($f in @($dxgiDll, $bannerJpg, $musicWav)) {
    if (-not (Test-Path $f)) { throw "Missing required asset: $f" }
}

Write-Host "[*] Compiling SM75_Tekken8_Patcher.exe (WinForms .NET 4.x x64 single-file)..."
& $csc `
    /nologo `
    /target:winexe `
    /platform:x64 `
    /optimize+ `
    /out:$outExe `
    /reference:System.dll `
    /reference:System.Core.dll `
    /reference:System.Drawing.dll `
    /reference:System.Management.dll `
    /reference:System.Windows.Forms.dll `
    /resource:"$bannerJpg,banner.jpg" `
    /resource:"$musicWav,keygen_music.wav" `
    /resource:"$dxgiDll,dxgi.dll" `
    (Join-Path $patcherDir "NvApiDrs.cs") `
    (Join-Path $patcherDir "PatchEngine.cs") `
    (Join-Path $patcherDir "MainForm.cs")

if ($LASTEXITCODE -ne 0) {
    throw "csc.exe failed with exit code $LASTEXITCODE"
}

$sizeMb = [Math]::Round((Get-Item $outExe).Length / 1MB, 2)
Write-Host "[+] Built: $outExe ($sizeMb MB)"

Write-Host "[*] Running --self-test (NVAPI inspect + sandboxed sync backup/patch/restore)..."
$proc = Start-Process -FilePath $outExe -ArgumentList "--self-test" -Wait -PassThru
$resFile = Join-Path $patcherDir "selftest_result.txt"
if (Test-Path $resFile) {
    Get-Content $resFile
    Remove-Item $resFile -Force
}
if ($proc.ExitCode -ne 0) {
    throw "Self-test failed with exit code $($proc.ExitCode)"
}
Write-Host "[+] Build and self-test PASSED!"
