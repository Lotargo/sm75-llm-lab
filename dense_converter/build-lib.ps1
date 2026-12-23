$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
$rev='a8c760a84ee9d7b03c67db474e3a5a96582e0760'
if ((git -C vendor/llama.cpp rev-parse HEAD) -ne $rev){throw "Expected llama.cpp $rev"}
& 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\Launch-VsDevShell.ps1' -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
cmake -S vendor/llama.cpp -B work/dense-ggml -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CUDA=OFF -DGGML_OPENMP=OFF -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
if ($LASTEXITCODE){throw 'configure'}
cmake --build work/dense-ggml -j 4 --target ggml-base
if ($LASTEXITCODE){throw 'build'}
