$ErrorActionPreference = "Stop"
$env:UV_CACHE_DIR = "D:\OpenBot-Cache\uv"
$env:PIP_CACHE_DIR = "D:\OpenBot-Cache\pip"
$env:HF_HOME = "D:\OpenBot-Cache\huggingface"
$env:HUGGINGFACE_HUB_CACHE = "D:\OpenBot-Cache\huggingface\hub"
$env:TORCH_HOME = "D:\OpenBot-Cache\torch"
$env:OLLAMA_MODELS = "D:\OpenBot-Cache\ollama"
$env:NPM_CONFIG_CACHE = "D:\OpenBot-Cache\npm"

$venvDir = "D:\OpenBot-Venvs\irtdss-kuningan"
if (-not (Test-Path "$venvDir\Scripts\python.exe")) {
    uv venv $venvDir --python 3.12
}

$pyExe = "$venvDir\Scripts\python.exe"
uv pip install --python $pyExe --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python $pyExe -e "C:\Users\adimhsd\OpenBot\Shared\gmaps-research-toolkit" fastapi "uvicorn[standard]" httpx pydantic psutil nvidia-ml-py faiss-cpu sentence-transformers pypdf pytest

if (Test-Path "D:\WorkSpace\irtdss-kuningan\frontend\package.json") {
    Push-Location "D:\WorkSpace\irtdss-kuningan\frontend"
    try {
        npm install --cache D:\OpenBot-Cache\npm
    } finally {
        Pop-Location
    }
}
Write-Host "Setup lingkungan IRTDSS Kuningan di Drive D selesai."
