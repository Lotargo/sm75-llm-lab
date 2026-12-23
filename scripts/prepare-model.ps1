$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
$rev='1cfa9a7208912126459214e8b04321603b3df60c'
$source="$env:LOCALAPPDATA\Comfy-Desktop\ComfyUI-Shared\models\text_encoders\qwen_3_4b.safetensors"
$sha='6c671498573ac2f7a5501502ccce8d2b08ea6ca2f661c458e708f36b36edfc5a'
$dir='work/Qwen3-4B'
New-Item $dir -ItemType Directory -Force | Out-Null
foreach ($f in 'config.json','tokenizer_config.json','tokenizer.json','merges.txt','vocab.json','generation_config.json') {
    if (!(Test-Path "$dir/$f")) {
        curl.exe -fsSL --retry 3 --max-time 120 "https://huggingface.co/Qwen/Qwen3-4B/resolve/$rev/$f" -o "$dir/$f.tmp"
        if ($LASTEXITCODE) {throw "download $f"}
        Move-Item -LiteralPath "$dir/$f.tmp" -Destination "$dir/$f"
    }
}
if (!(Test-Path "$dir/model.safetensors")) { Copy-Item -LiteralPath $source -Destination "$dir/model.safetensors" }
if ((Get-FileHash "$dir/model.safetensors").Hash -ne $sha) {throw 'Unexpected BF16 checksum'}
Write-Output 'BF16 SHA256 OK'
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='4'
$out='models/Qwen3-4B-Q8_0.gguf'
if (!(Test-Path $out)) {
    & .venv/Scripts/python.exe vendor/llama.cpp/convert_hf_to_gguf.py $dir --outtype q8_0 --outfile "$out.tmp"
    if ($LASTEXITCODE) {throw 'Conversion failed'}
    Move-Item -LiteralPath "$out.tmp" -Destination $out
}
Get-FileHash $out | Format-List
