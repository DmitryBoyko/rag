param(
    [int]$MinFreeGpuMb = 7000,
    [string]$ModelName = "Qwen/Qwen2.5-1.5B-Instruct"
)

$ErrorActionPreference = "Stop"

function Require-Command([string]$Name) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Required command not found: $Name"
    }
}

function Get-FreeGpuMemoryMb() {
    $result = docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits
    if (-not $result) {
        throw "Could not read GPU memory via nvidia-smi in container."
    }
    return [int]($result | Select-Object -First 1).Trim()
}

function Test-Egress([string]$Url) {
    $code = docker run --rm python:3.11-slim python -c "import urllib.request; r=urllib.request.urlopen('$Url', timeout=8); print(r.status)"
    return $code -match "200"
}

function Warm-ModelCache([string]$TargetModel) {
    Write-Host "Warming model cache for $TargetModel ..."
    docker run --rm `
      -e HF_ENDPOINT=https://hf-mirror.com `
      -e HF_HUB_DISABLE_XET=1 `
      -v hbot_model_cache:/root/.cache/huggingface `
      python:3.11-slim `
      sh -lc "pip install --no-cache-dir huggingface_hub >/dev/null 2>&1 && python -c `"from huggingface_hub import snapshot_download; snapshot_download(repo_id='$TargetModel')`""
}

function Warm-EmbeddingCache([string]$EmbeddingModel) {
    Write-Host "Warming embedding cache for $EmbeddingModel ..."
    docker run --rm `
      -e HF_ENDPOINT=https://hf-mirror.com `
      -e HF_HUB_DISABLE_XET=1 `
      -v hbot_model_cache:/root/.cache/huggingface `
      python:3.11-slim `
      sh -lc "pip install --no-cache-dir huggingface_hub >/dev/null 2>&1 && python -c `"from huggingface_hub import snapshot_download; snapshot_download(repo_id='$EmbeddingModel')`""
}

Require-Command docker

Write-Host "Checking Docker daemon..."
docker info > $null

Write-Host "Checking GPU passthrough..."
$freeMb = Get-FreeGpuMemoryMb
Write-Host "Free GPU memory: $freeMb MB"
if ($freeMb -lt $MinFreeGpuMb) {
    throw "Insufficient free GPU memory ($freeMb MB). Close GPU apps and retry."
}

Write-Host "Checking model host reachability..."
if (-not (Test-Egress "https://hf-mirror.com")) {
    throw "Cannot reach hf-mirror.com from container network."
}

Warm-ModelCache -TargetModel $ModelName
Warm-EmbeddingCache -EmbeddingModel "facebook/contriever"

Write-Host "Starting gpu-local profile..."
if (Test-Path ".env.gpu-local") {
    Copy-Item ".env.gpu-local" ".env" -Force
    Write-Host "Applied .env.gpu-local to .env"
}
docker compose --profile gpu-local up -d --build

Write-Host "Waiting for vLLM endpoint readiness..."
$ready = $false
for ($i = 0; $i -lt 48; $i++) {
    $code = curl.exe -s -o NUL -w "%{http_code}" http://localhost:8101/v1/models -H "Authorization: Bearer local"
    if ($code -eq "200") {
        $ready = $true
        break
    }
    Start-Sleep -Seconds 5
}

if (-not $ready) {
    throw "vLLM endpoint is not ready within timeout."
}

Write-Host "gpu-local is ready."
curl.exe -s http://localhost:8101/v1/models -H "Authorization: Bearer local"
