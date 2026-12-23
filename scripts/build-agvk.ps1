$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
& 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\Launch-VsDevShell.ps1' -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$env:VULKAN_SDK=(Resolve-Path work/vksdk/Library).Path
$env:Path="$env:VULKAN_SDK\bin;"+$env:Path
cmake -S vendor/agention-llama -B work/agvk -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
if($LASTEXITCODE){exit $LASTEXITCODE}
cmake --build work/agvk -j 5 --target llama-server
exit $LASTEXITCODE
