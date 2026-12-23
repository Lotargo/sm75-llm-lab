# Re-run from the pinned 2507 project with prerequisites in place (see report).
$ErrorActionPreference = 'Stop'
Set-Location "$PSScriptRoot\.."
$env:PATH="$env:CUDA_PATH\bin\x64;"+$env:PATH
$python = ".venv\Scripts\python.exe"
function Invoke-ComparisonPython {
    & $python -X utf8 -u @args
    if ($LASTEXITCODE) {throw "Comparison failed with code $LASTEXITCODE"}
}
if (Get-ChildItem work/cr2507 -Filter "*-*-*.json" -ErrorAction SilentlyContinue) {
    throw 'Archive the previous work/cr2507 series before launching a new series'
}
foreach ($kind in 'INT8','W4A4') {
    if (!(Test-Path "models/Qwen3-4B-Instruct-2507-$kind-CR.safetensors")) {
        $mode = if ($kind -eq 'W4A4') {'--w4a4'}
        if ($mode) {Invoke-ComparisonPython scripts/convert_cr.py --instruct-2507 $mode}
        else {Invoke-ComparisonPython scripts/convert_cr.py --instruct-2507}
    }
}
Invoke-ComparisonPython scripts/check_cr2507.py
Invoke-ComparisonPython scripts/compare_cr2507.py dense quality --cache q8_0
$block=0
foreach ($engine in 'dense','int8','w4','w4','int8','dense') {
    Start-Sleep -Seconds 2
    $block++
    Invoke-ComparisonPython scripts/compare_cr2507.py $engine speed --block $block
}
foreach ($engine in 'int8','w4','dense') {
    Start-Sleep -Seconds 4
    Invoke-ComparisonPython scripts/compare_cr2507.py $engine quality
}
Invoke-ComparisonPython scripts/audit_cr2507.py
