# Run in PowerShell 7 from a checkout on a Windows machine with VS 2022 and CUDA 13.
$ErrorActionPreference = 'Stop'
Set-Location "$PSScriptRoot\.."
foreach ($folder in 'vendor','models','work') {
    New-Item -ItemType Directory -Force -Path $folder | Out-Null
}
function Get-PinnedProject([string]$project,[string]$revision) {
    $target = "vendor/$(Split-Path -Leaf $project)"
    if (!(Test-Path $target)) {
        git init -q $target
        if ($LASTEXITCODE) {throw "git init $target"}
        git -C $target remote add origin "https://github.com/$project.git"
        if ($LASTEXITCODE) {throw "remote $target"}
        git -C $target fetch --depth 1 origin $revision
        if ($LASTEXITCODE) {throw "fetch $project"}
        git -C $target checkout --detach $revision
        if ($LASTEXITCODE) {throw "checkout $revision"}
    }
    if ((git -C $target rev-parse HEAD) -ne $revision) {throw "Different checkout in $target"}
}
Get-PinnedProject 'Niko1221/Strata' '715c2c3b1d19d4b87b1a930e20a3286d25765d11'
Get-PinnedProject 'ggml-org/llama.cpp' 'a8c760a84ee9d7b03c67db474e3a5a96582e0760'
if (!(Test-Path '.venv/Scripts/python.exe')) {
    uv venv --system-site-packages --python (Get-Command python.exe).Source .venv
    if ($LASTEXITCODE) {throw 'venv'}
}
uv pip install --python .venv/Scripts/python.exe transformers==4.57.6 tokenizers==0.22.2 sentencepiece==0.2.3 protobuf==4.25.8 pyyaml tqdm requests packaging regex safetensors==0.8.0 numpy==2.2.6
if ($LASTEXITCODE) {throw 'converter dependencies'}
uv pip install --python .venv/Scripts/python.exe --no-deps comfy-kitchen==0.2.31
if ($LASTEXITCODE) {throw 'W4A4 dependency'}
pwsh -NoProfile -File scripts/build-strata.ps1
if ($LASTEXITCODE) {throw 'Strata tools'}
pwsh -NoProfile -File scripts/build-cr.ps1
if ($LASTEXITCODE) {throw 'CUDA bridge'}
pwsh -NoProfile -File scripts/build-llama.ps1
if ($LASTEXITCODE) {throw 'llama.cpp build'}
pwsh -NoProfile -File scripts/prepare-model.ps1
if ($LASTEXITCODE) {throw 'GGUF conversion'}
if (!(Test-Path 'models/Qwen3-4B-INT8-CR.safetensors')) {
    .venv/Scripts/python.exe scripts/convert_cr.py
    if ($LASTEXITCODE) {throw 'INT8 CR conversion'}
}
work/strata/strata-gguf.exe models/Qwen3-4B-Q8_0.gguf --check *> work/strata-check.log
if ($LASTEXITCODE) {throw 'Strata GGUF geometry check'}
Get-Content work/strata-check.log -Tail 2
