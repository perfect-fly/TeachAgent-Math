param(
    [int]$Port = 8124,
    [int]$GpuLayers = 20
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$server = Join-Path $repo '.cache\llama-b12306\cuda\llama-server.exe'
$model = Join-Path $repo 'models\qwen3-4b-open-eval\Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
if (!(Test-Path -LiteralPath $server) -or !(Test-Path -LiteralPath $model)) {
    throw 'Local model or llama.cpp is missing. See data/eval/open_backend/README.md.'
}

& $server --model $model --alias 'qwen3-4b-instruct-2507-q4_k_m' `
    --host '127.0.0.1' --port $Port --api-key 'local-eval' `
    --ctx-size 49152 --parallel 1 --n-predict 1536 --no-context-shift `
    --flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --n-gpu-layers $GpuLayers
if ($LASTEXITCODE -ne 0) { throw "llama-server exited with code $LASTEXITCODE." }
