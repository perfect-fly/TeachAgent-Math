param([switch]$OpenBackend)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $repo '.venv\Scripts\python.exe'
$index = 'data/processed/teaching_knowledge_chroma_ascii'

if (!(Test-Path -LiteralPath $python) -or !(Test-Path -LiteralPath (Join-Path $repo $index))) {
    throw 'The local virtual environment or the existing teaching index is missing. See README.md.'
}

# Chroma's HNSW index needs an ASCII path on this Windows machine.
$drive = 'Q:', 'R:', 'S:', 'T:' | Where-Object { !(Test-Path -LiteralPath "$_\") } | Select-Object -First 1
if (!$drive) { throw 'No free drive letter (Q: through T:) for the local index.' }
subst $drive $repo
if ($LASTEXITCODE -ne 0) { throw "Could not map $drive to the project directory." }

Push-Location -LiteralPath $repo
$savedBackend = @{}
try {
    if ($OpenBackend) {
        foreach ($name in 'DEEPSEEK_API_KEY', 'DEEPSEEK_BASE_URL', 'DEEPSEEK_MODEL', 'GENERATION_TIMEOUT') {
            $savedBackend[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        }
        $env:DEEPSEEK_API_KEY = 'local-eval'
        $env:DEEPSEEK_BASE_URL = 'http://127.0.0.1:8124/v1'
        $env:DEEPSEEK_MODEL = 'qwen3-4b-instruct-2507-q4_k_m'
        $env:GENERATION_TIMEOUT = '900'
    }
    $env:CHROMA_DIR = "$drive/$index"
    $env:EMBEDDING_DEVICE = 'cuda'
    $env:EMBEDDING_PRECISION = 'bfloat16_autocast'
    $env:HF_HUB_OFFLINE = '1'
    $env:HF_HOME = Join-Path $repo '.cache\huggingface'
    $env:ANONYMIZED_TELEMETRY = 'False'
    $env:HOST = '127.0.0.1'
    $env:PORT = '8000'
    Write-Host 'After startup, open http://127.0.0.1:8000 in the browser.'
    & $python -B run.py
    if ($LASTEXITCODE -ne 0) { throw "MathRAG exited with code $LASTEXITCODE." }
} finally {
    foreach ($name in $savedBackend.Keys) {
        [Environment]::SetEnvironmentVariable($name, $savedBackend[$name], 'Process')
    }
    Pop-Location
    subst $drive /D
}
