# Dot-source this in a PowerShell session before installing or running long jobs:
#   . .\scripts\env.ps1
# Keeps every large cache and temp file on D: (C: has little free space).
$env:HF_HOME = 'D:\hf_cache'
$env:UV_CACHE_DIR = 'D:\uv_cache'
$env:UV_PYTHON_INSTALL_DIR = 'D:\uv_python'
$env:PIP_CACHE_DIR = 'D:\pip_cache'
$env:TORCH_HOME = 'D:\torch_cache'
$env:TRITON_CACHE_DIR = 'D:\triton_cache'
$env:OLLAMA_MODELS = 'D:\ollama_models'
$env:CUDA_CACHE_PATH = 'D:\cuda_cache'
$env:PYTHONIOENCODING = 'utf-8'
$env:TEMP = 'D:\tmp'
$env:TMP = 'D:\tmp'
foreach ($d in 'D:\hf_cache', 'D:\uv_cache', 'D:\uv_python', 'D:\pip_cache', 'D:\torch_cache', 'D:\triton_cache', 'D:\cuda_cache', 'D:\tmp') {
    if (-not (Test-Path $d)) { New-Item -ItemType Directory -Force $d | Out-Null }
}
$uvDir = Join-Path $env:APPDATA 'Python\Python310\Scripts'
if ((Test-Path (Join-Path $uvDir 'uv.exe')) -and ($env:PATH -notlike "*$uvDir*")) { $env:PATH = "$uvDir;$env:PATH" }
Write-Host "mmrag env: caches and TEMP on D:, uv on PATH."
