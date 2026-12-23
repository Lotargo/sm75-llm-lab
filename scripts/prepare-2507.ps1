# Run after download-2507.ps1 and build-agention.ps1. The input is always the original BF16 model.
$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='4'
$target="models/Qwen3-4B-Instruct-2507-dense.gguf"
if(Test-Path $target){throw "Existing $target"}
if(!(Test-Path work/2507-bf16.gguf)){
 .venv/Scripts/python.exe -X utf8 vendor/llama.cpp/convert_hf_to_gguf.py work/Qwen3-4B-Instruct-2507 --outtype bf16 --outfile work/2507-bf16.gguf
 if($LASTEXITCODE){throw 'BF16 export failed'}
}
if((Get-Item work/2507-bf16.gguf).Length -ne 8051283520){throw 'Unexpected size of the BF16 GGUF'}
work/agention/bin/llama-quantize.exe --token-embedding-type q6_k --output-tensor-type q6_k --tensor-type 'attn_.*weight=q5_k' --tensor-type 'ffn_(gate|up).*weight=q5_k' --tensor-type 'ffn_down.*weight=q8_0' work/2507-bf16.gguf $target Q5_K_S 6
if($LASTEXITCODE){throw 'Agention quantization failed'}
if((Get-Item $target).Length -ne 3159909440){throw 'Unexpected dense model size'}
