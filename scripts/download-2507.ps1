$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
$rev='cdbee75f17c01a7cc42f958dc650907174af0554'
$target="work/Qwen3-4B-Instruct-2507"
New-Item -ItemType Directory -Force $target | Out-Null
$api=Invoke-RestMethod "https://huggingface.co/api/models/Qwen/Qwen3-4B-Instruct-2507/tree/$rev"
$api | ConvertTo-Json -Depth 6 |Set-Content "$target/manifest.json" -Encoding utf8
$api | Where-Object {$_.path -match '^(model-[0-9]+-of-[0-9]+[.]safetensors|model[.]safetensors[.]index[.]json|config.json|tokenizer_config.json|tokenizer.json|merges.txt|vocab.json|generation_config.json|chat_template.jinja)$'} | ForEach-Object -Parallel {
 $ErrorActionPreference='Stop'
 $file=$_.path
 if([IO.Path]::GetFileName($file) -ne $file){throw "Unexpected file name"}
 $dst=Join-Path $using:target $file
 $url="https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/resolve/$using:rev/$file"
 if(Test-Path -LiteralPath $dst){
  if((Get-Item -LiteralPath $dst).Length -ne $_.size){throw "size mismatch $file"}
  if($_.lfs.oid -and (Get-FileHash -LiteralPath $dst).Hash -ne $_.lfs.oid){throw "hash mismatch $file"}
 }else{
  curl.exe -fLsS --retry 5 --retry-all-errors --connect-timeout 20 --speed-limit 2048 --speed-time 45 -C - -o "$dst.part" "$url"
  if($LASTEXITCODE -or (Get-Item "$dst.part").Length -ne $_.size){throw "download failed $file"}
  if($_.lfs.oid -and (Get-FileHash -LiteralPath "$dst.part").Hash -ne $_.lfs.oid){throw "hash mismatch $file"}
  Move-Item -LiteralPath "$dst.part" -Destination $dst
 }
 "Ready $file"
} -ThrottleLimit 5
$index=Get-Content "$target/model.safetensors.index.json" -Raw | ConvertFrom-Json -AsHashtable
$files=$index.weight_map.Values | Sort-Object -Unique
if($files.Count -ne 3 -or $index.weight_map.Count -ne 398){throw 'Unexpected index'}
foreach($f in $files){if(!(Test-Path -LiteralPath "$target/$f")){throw "Missing shard $f"}}
