$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
$dest="work/dense-portable"
$env:PYINSTALLER_CONFIG_DIR="$PWD\work\dense-pyi-cache"
if(!(Test-Path work/dense-build/Scripts/python.exe)){
    uv venv --python 3.12 work/dense-build
    if($LASTEXITCODE){throw 'build environment'}
}
$py="work/dense-build/Scripts/python.exe"
uv pip install --python $py pyinstaller==6.22.3
if($LASTEXITCODE){throw 'PyInstaller'}
if(!(Test-Path work/dense-ggml/bin/ggml-base.dll)){
    pwsh -NoProfile -File dense_converter/build-lib.ps1
    if($LASTEXITCODE){throw 'GGML build'}
}
New-Item -ItemType Directory -Force $dest,"$dest/licenses","$dest/dense_converter" | Out-Null
& $py -m PyInstaller --noconfirm --onefile --console --noupx --name dense-gguf --distpath $dest --workpath work/dense-pyi --specpath work dense_converter/dense.py
if($LASTEXITCODE){throw 'PyInstaller build failed'}
Copy-Item work/dense-ggml/bin/ggml-base.dll,dense_converter/qwen3-dense-v1.json -Destination $dest
Copy-Item dense_converter/*.py,dense_converter/*.ps1 -Destination "$dest/dense_converter"
Copy-Item dense_converter/qwen3-dense-v1.json -Destination "$dest/dense_converter"
Copy-Item vendor/llama.cpp/LICENSE -Destination "$dest/licenses/llama.cpp.txt"
$base=& $py -c "import sys;print(sys.base_prefix)"
Copy-Item "$base/LICENSE.txt" -Destination "$dest/licenses/Python.txt"
Copy-Item work/dense-build/Lib/site-packages/pyinstaller-6.22.3.dist-info/licenses/COPYING.txt -Destination "$dest/licenses/PyInstaller.txt"
Copy-Item dense_converter/README.md,dense_converter/verification.json -Destination $dest
Copy-Item dense_converter/README.md,dense_converter/verification.json -Destination "$dest/dense_converter"
& "$dest/dense-gguf.exe" --help
if($LASTEXITCODE){throw 'Executable check failed'}
