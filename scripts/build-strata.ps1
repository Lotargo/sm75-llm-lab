$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
& 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\Launch-VsDevShell.ps1' -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
cmake -S vendor/Strata/engine -B work/strata -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_INKLING2=OFF -DSTRATA_BUILD_INKLING=OFF
if ($LASTEXITCODE) {exit $LASTEXITCODE}
cmake --build work/strata -j 5 --target strata-gguf strata-plan
exit $LASTEXITCODE
