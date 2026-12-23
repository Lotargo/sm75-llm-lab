$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
function Get-AgentionCheckout([string]$path,[string]$url,[string]$revision) {
 if(!(Test-Path -LiteralPath $path)){
  git init -q $path
  if($LASTEXITCODE){throw "Cannot create $path"}
  git -C $path remote add origin $url
  if($LASTEXITCODE){throw "Cannot configure $url"}
  git -C $path fetch --depth 1 origin $revision
  if($LASTEXITCODE){throw "Cannot fetch $revision"}
  git -C $path checkout --detach $revision
  if($LASTEXITCODE){throw "Cannot check out $revision"}
 }
 if((git -C $path rev-parse HEAD) -ne $revision){throw "Unexpected revision in $path"}
}
Get-AgentionCheckout vendor/agention-llama https://github.com/agentionai/llama.cpp.git dc255f2a4b6e4211b555b0c05260b2523281f314
Get-AgentionCheckout vendor/agention-gyro https://gitlab.com/agentionai-group/agention-gyro.git 587a5269848eb07996c9c1433f9ad638604eb4d8
