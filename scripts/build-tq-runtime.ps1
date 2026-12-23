$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
& 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\Launch-VsDevShell.ps1' -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
Push-Location work
try {
    nvcc -O3 -std=c++17 -arch=sm_75 --shared --cudart static ..\cuda\trellis.cu -o tq_runtime.dll
    if ($LASTEXITCODE) {throw 'trellis runtime build failed'}
} finally {Pop-Location}
