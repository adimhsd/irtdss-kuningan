$ErrorActionPreference = "Stop"
$env:UV_CACHE_DIR = "D:\OpenBot-Cache\uv"
$env:PIP_CACHE_DIR = "D:\OpenBot-Cache\pip"
$env:HF_HOME = "D:\OpenBot-Cache\huggingface"
$env:HUGGINGFACE_HUB_CACHE = "D:\OpenBot-Cache\huggingface\hub"
$env:HF_HUB_OFFLINE = "1"
$env:TORCH_HOME = "D:\OpenBot-Cache\torch"
$env:OLLAMA_MODELS = "D:\OpenBot-Cache\ollama"
$env:NPM_CONFIG_CACHE = "D:\OpenBot-Cache\npm"
$env:GMAPS_TOOLKIT_ROOT = "C:\Users\adimhsd\OpenBot\Shared\gmaps-research-toolkit"
$env:IRTDSS_DB_PATH = "D:\WorkSpace\irtdss-kuningan\data\irtdss.db"
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
$env:PYTHONPATH = "D:\WorkSpace\irtdss-kuningan\backend"

$pyExe = "D:\OpenBot-Venvs\irtdss-kuningan\Scripts\python.exe"
$backendProc = Start-Process -FilePath $pyExe -ArgumentList @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8020") -WorkingDirectory "D:\WorkSpace\irtdss-kuningan\backend" -PassThru
Write-Host "Backend FastAPI berjalan di http://127.0.0.1:8020 (PID $($backendProc.Id))"

Push-Location "D:\WorkSpace\irtdss-kuningan\frontend"
try {
    Write-Host "Frontend Vite berjalan di http://127.0.0.1:5175 (tekan Ctrl+C untuk berhenti)"
    npm run dev -- --host 127.0.0.1 --port 5175
} finally {
    Pop-Location
    if ($backendProc -and -not $backendProc.HasExited) {
        Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
    }
}
