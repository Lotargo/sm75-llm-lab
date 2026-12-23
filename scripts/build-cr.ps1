$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
& 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\Launch-VsDevShell.ps1' -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$engine=(Resolve-Path vendor/Strata/engine).Path
$src="$engine\src\kernels\cuda"
Push-Location work
try {
    nvcc -O3 -std=c++17 -arch=sm_75 --shared --cudart static -I "$engine\include" ..\cuda\cr.cu "$src\elementwise.cu" "$src\bf16_gemv.cu" -o strata_cr.dll
    if ($LASTEXITCODE) {throw 'nvcc build failed'}
} finally {Pop-Location}
